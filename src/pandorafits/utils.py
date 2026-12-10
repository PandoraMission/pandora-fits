# Standard library
import hashlib
import math
import random
import string
import warnings
from datetime import timedelta
from pathlib import Path
from typing import List, Union

# Third-party
import astropy.units as u
import numpy as np
import openpyxl
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from . import logger

BITPIX_DICT = {
    8: (">u1", "Unsigned 8-bit integer, big-endian"),
    16: (">i2", "Signed 16-bit integer, big-endian"),
    32: (">i4", "Signed 32-bit integer, big-endian"),
    64: (">i8", "Signed 64-bit integer, big-endian"),
    -32: (">f4", "32-bit floating-point (float32), big-endian"),
    -64: (">f8", "64-bit floating-point (float64), big-endian"),
}

# NIRDA readout (pandora-short-term-scheduler `NirdaData`): every frame
# clocks out the window plus buffer columns and rows that are not saved, at
# a fixed time per pixel.
NIRDA_PIXEL_TIME = 10 * u.microsecond
NIRDA_BUFFER_COLUMNS = 12
NIRDA_BUFFER_ROWS = 2

# Ways to store floating-point CompImageHDUs in written files (the
# `float_compression` setting). The first is the default.
FLOAT_COMPRESSIONS = ("float32", "float64", "quantized")


def compressed_float_image(hdu, float_compression):
    """Copy of a floating-point `CompImageHDU`, stored as chosen.

    Parameters
    ----------
    hdu : astropy.io.fits.CompImageHDU
        Floating-point image to store.
    float_compression : str
        "float32": rounded to float32 (about 1 part in 10 million), then
        compressed losslessly. "float64": compressed losslessly. Both use
        GZIP_2 without quantization and one tile per 2D image.
        "quantized": astropy's default, RICE with values rounded to 1/16
        of each tile's noise (lossy).

    Returns
    -------
    astropy.io.fits.CompImageHDU
        The image with the chosen data type and compression.
    """
    if float_compression not in FLOAT_COMPRESSIONS:
        raise ValueError(
            f"`float_compression` must be one of {FLOAT_COMPRESSIONS}, "
            f"not {float_compression!r}."
        )
    data = hdu.data
    header = hdu.header.copy()
    if float_compression == "quantized":
        return fits.CompImageHDU(data, header=header, name=hdu.name)
    if float_compression == "float32":
        data = data.astype(np.float32)
    tile_shape = (1,) * max(data.ndim - 2, 0) + data.shape[-2:]
    return fits.CompImageHDU(
        data,
        header=header,
        name=hdu.name,
        compression_type="GZIP_2",
        quantize_level=0.0,
        tile_shape=tile_shape,
    )


# def strip_obs_count(targ_id):
#     """The SOC want to include a zeropadded integer at the end of all target names.
#     In case they don't do it for actually all target names, we have this strip function."""
#     if (targ_id[-4] == ".") & (targ_id[-3:].isnumeric()):
#         count = int(targ_id.split(".")[-1])
#     else:
#         count = 0
#     return targ_id, count

T0 = Time("2000-01-01 00:00:00", scale="tai")


def convert_time(corstime, finetime):
    time = (
        T0
        + timedelta(
            seconds=corstime,
            milliseconds=finetime / 1e6,
        )
    ).utc
    return time


def wrap_deg(angle):
    """Wrap angles [deg] to [-180, 180)."""
    return (np.asarray(angle) + 180) % 360 - 180


def circular_mean_deg(angle):
    """Mean of angles [deg] on the circle, in [0, 360).

    RA and roll wrap at 360 deg, where an arithmetic mean of e.g. 359 and 1
    deg gives 180. NaNs are ignored; returns NaN if no angle is finite.
    """
    angle = np.radians(np.asarray(angle, dtype=float))
    angle = angle[np.isfinite(angle)]
    if angle.size == 0:
        return np.nan
    mean = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())
    return float(np.degrees(mean) % 360)


def circular_median_deg(angle):
    """Median of angles [deg] on the circle, in [0, 360).

    The median of the offsets from the circular mean, wrapped to
    [-180, 180), added back to the mean. Like a median, it is robust to a
    few outlying samples. NaNs are ignored; returns NaN if none is finite.
    """
    angle = np.asarray(angle, dtype=float)
    angle = angle[np.isfinite(angle)]
    if angle.size == 0:
        return np.nan
    center = circular_mean_deg(angle)
    return float((center + np.median(wrap_deg(angle - center))) % 360)


def attitude_glitches(ra, dec, roll, window=5, max_offset=60.0, max_roll=1.0):
    """Single attitude samples that jump away from their neighbors.

    Each sample is compared with the running median of ``window`` samples
    centered on it. Slews and drifts move the median with them, so only
    short glitches (e.g. a roll of -147 deg in a file at 33 deg) are
    flagged. Roll is noisier than RA and Dec, hence its own limit.

    Parameters
    ----------
    ra, dec, roll : np.ndarray
        Attitude samples [deg] in time order.
    window : int
        Number of samples in the running median (odd).
    max_offset : float
        Largest accepted on-sky offset [arcsecond] in RA (times cos Dec)
        and in Dec.
    max_roll : float
        Largest accepted roll offset [deg].

    Returns
    -------
    np.ndarray of bool
        True for the glitches.
    """
    glitch = np.zeros(len(ra), bool)
    if len(ra) < window:
        return glitch
    half = window // 2

    def offsets(angle):
        angle = np.asarray(angle, float)
        offset = wrap_deg(angle - circular_median_deg(angle))
        padded = np.pad(offset, half, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, window)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.abs(offset - np.nanmedian(windows, axis=1))

    cos_dec = np.cos(np.radians(np.nanmedian(dec)))
    with np.errstate(invalid="ignore"):
        glitch |= offsets(ra) * cos_dec * 3600 > max_offset
        glitch |= offsets(dec) * 3600 > max_offset
        glitch |= offsets(roll) > max_roll
    return glitch


class CircularMeanAggregate:
    """SQLite aggregate for `circular_mean_deg`.

    Register with ``connection.create_aggregate("CIRCULAR_AVG", 1,
    CircularMeanAggregate)``. NULLs are ignored, as by ``AVG``.
    """

    def __init__(self):
        self.sin_sum, self.cos_sum, self.count = 0.0, 0.0, 0

    def step(self, angle):
        if angle is None or not math.isfinite(angle):
            return
        self.sin_sum += math.sin(math.radians(angle))
        self.cos_sum += math.cos(math.radians(angle))
        self.count += 1

    def finalize(self):
        if self.count == 0:
            return None
        return math.degrees(math.atan2(self.sin_sum, self.cos_sum)) % 360


def grow_mask(mask, iterations=1, diagonal=False):
    """`mask` grown by ``iterations`` pixels: each pass adds the four
    neighbors of every masked pixel, or all eight with ``diagonal``."""
    grown = np.asarray(mask, bool)
    for _ in range(iterations):
        padded = np.pad(grown, 1)
        if diagonal:
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
            grown = windows.any(axis=(2, 3))
        else:
            grown = (
                padded[1:-1, 1:-1]
                | padded[:-2, 1:-1]
                | padded[2:, 1:-1]
                | padded[1:-1, :-2]
                | padded[1:-1, 2:]
            )
    return grown


def split_path(path):
    """File name and directory of a path, the directory with "/" separators.

    Uses the platform's separators, so Windows paths split correctly too.
    """
    path = Path(path)
    return path.name, path.parent.as_posix()


def unique_by_name(paths):
    """Sorted paths with one path per file name.

    The same file can be downloaded to several folders; for each file name
    the path that sorts last is kept.
    """
    paths = np.sort(np.asarray(paths, dtype=str))[::-1]
    names = [Path(path).name for path in paths]
    return np.sort(paths[np.unique(names, return_index=True)[1]])


def get_dpc_hashkey(targ_id, ra, dec):
    key = (
        targ_id.lower(),
        np.round(np.nan_to_num(ra) if ra is not None else 0.0, 1),
        np.round(np.nan_to_num(dec) if dec is not None else 0.0, 1),
    )
    return hashlib.sha1(repr(key).encode()).hexdigest()[:8]


def generate_random_table_values(format_code: str, nvalues: int) -> List:
    if format_code.startswith("A"):
        # Character string
        width = int(format_code[1:])
        return [
            "".join(
                random.choices(string.ascii_letters + string.digits, k=width)
            )
            for n in range(nvalues)
        ]

    elif format_code.startswith("I"):
        # Integer
        width = np.min([int(format_code[1:]), 10])
        return [
            str(random.randint(10 ** (width - 1), 10**width - 1)).rjust(width)
            for n in range(nvalues)
        ]

    elif format_code.startswith("F"):
        # Fixed floating point
        parts = format_code[1:].split(".")
        width = int(parts[0]) - 1
        decimal_places = int(parts[1])
        value = [
            round(
                random.uniform(
                    10 ** (width - decimal_places - 1),
                    10 ** (width - decimal_places) - 1,
                ),
                decimal_places,
            )
            for n in range(nvalues)
        ]
        return [
            f"{value[n]:>{width}.{decimal_places}f}" for n in range(nvalues)
        ]

    elif format_code.startswith("E") or format_code.startswith("D"):
        # Exponential floating point
        parts = format_code[1:].split(".")
        width = int(parts[0])
        decimal_places = int(parts[1])
        value = random.uniform(
            1e-10, 1e10
        )  # Generating a random number with a large range
        if format_code.startswith("D"):
            return [
                f"{value:>{width}.{decimal_places}E}" for n in range(nvalues)
            ]  # Use 'E' to match exponential format with width
        else:
            return [
                f"{value:>{width}.{decimal_places}e}" for n in range(nvalues)
            ]  # 'e' is used for lowercase exponent notation

    else:
        raise ValueError("Unsupported format code")


def generate_random_bintable_values(
    format_code: str, nrows: int
) -> Union[np.ndarray, list[str]]:
    """
    Generate random values suitable for astropy.io.fits BinTableHDU columns.

    Supported TFORM-style format codes:
      - 'D', 'nD'  : float64 scalar or fixed-length vector per row
      - 'K', 'nK'  : int64 scalar or fixed-length vector per row
      - 'E', 'J', 'I' : float32, int32 and int16, likewise
      - 'L', 'nL'  : bool, likewise
      - 'wA'       : fixed-length ASCII string width w (e.g. '19A')

    Returns:
      - np.ndarray for numeric columns
      - list[str]  for 'A' columns (each exactly width characters)
    """
    fmt = format_code.strip().upper()

    # String: e.g. "19A"
    if fmt.endswith("A"):
        width_str = fmt[:-1]
        if not width_str.isdigit():
            raise ValueError(
                f"Unsupported string format: {format_code!r} (expected like '19A')"
            )
        width = int(width_str)

        alphabet = string.ascii_letters + string.digits + " _-"
        return [
            "".join(random.choices(alphabet, k=width)) for _ in range(nrows)
        ]

    # Numeric: allow optional repeat count like "3D" or "10K"
    # If no leading digits, repeat=1.
    i = 0
    while i < len(fmt) and fmt[i].isdigit():
        i += 1
    repeat = int(fmt[:i]) if i > 0 else 1
    code = fmt[i:]

    if code == "D":
        # float64
        arr = np.random.uniform(-1e10, 1e10, size=(nrows, repeat)).astype(
            np.float64
        )
        return arr[:, 0] if repeat == 1 else arr

    if code == "K":
        # int64 (use a safer subset of full range to avoid edge-case overflows elsewhere)
        lo = np.iinfo(np.int64).min // 1000
        hi = np.iinfo(np.int64).max // 1000
        arr = np.random.randint(lo, hi, size=(nrows, repeat), dtype=np.int64)
        return arr[:, 0] if repeat == 1 else arr

    if code == "E":
        arr = np.random.uniform(-1e10, 1e10, size=(nrows, repeat)).astype(
            np.float32
        )
        return arr[:, 0] if repeat == 1 else arr

    if code in ("J", "I"):
        dtype = np.int32 if code == "J" else np.int16
        info = np.iinfo(dtype)
        arr = np.random.randint(
            info.min, info.max, size=(nrows, repeat), dtype=dtype
        )
        return arr[:, 0] if repeat == 1 else arr

    if code == "L":
        arr = np.random.random(size=(nrows, repeat)) > 0.5
        return arr[:, 0] if repeat == 1 else arr

    raise ValueError(f"Unsupported BinTableHDU format code: {format_code!r}")


def get_excel_sheet(fname, extno=0):
    wb = openpyxl.load_workbook(fname, data_only=False)
    ws = wb.worksheets[extno]

    rows = []
    for row in ws.iter_rows(values_only=False):
        rows.append(
            [
                (
                    cell.value
                    if cell.data_type != "n"
                    else cell.number_format and cell._value
                )
                for cell in row
                if row[0] not in ["", None, np.nan]
            ]
        )

    df = pd.DataFrame(rows)
    df.columns = df.loc[0]
    df = df[1:].reset_index(drop=True)
    df = df[~df.apply(lambda row: row.isnull().all(), axis=1)].reset_index(
        drop=True
    )
    return df


def get_header(file, index=0):
    if isinstance(file, str):
        with fits.open(file) as hdulist:
            hdr = hdulist[index].header
    elif isinstance(file, fits.Header):
        hdr = file
    elif isinstance(file, fits.HDUList):
        hdr = file[index].header
    elif "FITSHDR" in type(file).__name__:
        hdr = file
    elif hasattr(file, "header"):
        hdr = file.header
    elif hasattr(file, "read_header"):
        hdr = file.read_header()
    elif "FITS" in type(file).__name__:
        if hasattr(file[index], "read_header"):
            hdr = file[index].read_header()
    return hdr


def get_nirda_frame_time(hdr0):
    """Duration of one NIRDA frame.

    ``FRMTIME`` is the frame time truncated to whole milliseconds: the
    80 x 256 science window takes 237.36 ms per frame, not 237 ms, so
    times summed from ``FRMTIME`` fall 3 s behind over a 33 min file. Each
    frame clocks out the window plus `NIRDA_BUFFER_COLUMNS` columns per
    row and `NIRDA_BUFFER_ROWS` rows at `NIRDA_PIXEL_TIME` per pixel (as in
    pandora-short-term-scheduler), so the frame time is computed from
    ``ROISIZEX`` and ``ROISIZEY``. ``FRMTIME`` is used when they are
    missing or their frame time does not truncate to ``FRMTIME`` (another
    readout).

    Parameters
    ----------
    hdr0 : astropy.io.fits.Header
        NIRDA primary header.

    Returns
    -------
    astropy.units.Quantity
        Frame time [s].
    """
    header_time = (hdr0["FRMTIME"] * u.millisecond).to(u.second)
    if ("ROISIZEX" not in hdr0) or ("ROISIZEY" not in hdr0):
        return header_time
    pixels = (hdr0["ROISIZEX"] + NIRDA_BUFFER_COLUMNS) * (
        hdr0["ROISIZEY"] + NIRDA_BUFFER_ROWS
    )
    frame_time = (pixels * NIRDA_PIXEL_TIME).to(u.second)
    excess = (frame_time - header_time).to_value(u.millisecond)
    if not 0 <= excess < 1:
        logger.warning(
            f"NIRDA frame time of the {hdr0['ROISIZEX']} x "
            f"{hdr0['ROISIZEY']} window ({frame_time.to(u.millisecond)}) "
            f"does not truncate to FRMTIME = {hdr0['FRMTIME']} ms; "
            "using FRMTIME."
        )
        return header_time
    return frame_time


def get_read_time(hdr0):
    if not isinstance(hdr0, fits.Header):
        hdr0 = get_header(hdr0, 0)
    # InfImg
    if "FRMTIME" in hdr0:
        return get_nirda_frame_time(hdr0)
    else:
        return (u.microsecond * hdr0["EXPTIME"]).to(u.second)


def get_exposure_time(hdr0):
    read_time = get_read_time(hdr0)
    if hdr0["INSTRMNT"] == "VISDA":
        if "FRMPCOAD" in hdr0:
            frmpcoad = hdr0["FRMPCOAD"]
        else:
            frmpcoad = 1
        if "NUMPCOAD" in hdr0:
            numpcoad = hdr0["NUMPCOAD"]
        else:
            numpcoad = 1
        return read_time * frmpcoad * numpcoad
    else:
        return hdr0["FRMSTOT"] * read_time
