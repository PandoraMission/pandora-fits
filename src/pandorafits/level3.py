"""Level 3: one file per observation, with both detectors when available."""

# Standard library
import os

# Third-party
import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.time import Time
from pandorapsf import __version__ as ppversion
from pandoraref import __version__ as prversion

from . import FORMATSDIR, __version__, logger
from .fits import PandoraHDUList
from .io import register_hdulist
from .nirda import GUARD_BAND, TRACE_BAND
from .utils import attitude_glitches, circular_mean_deg, wrap_deg
from .visda import APERTURE_GROW, CORE_RADII, MASK_BAD_BEYOND

__all__ = ["Level3HDUList"]

# Primary cards copied from the Level 2 files: the target, its catalog
# values and the executed pointing.
TARGET_CARDS = [
    "TARG_ID",
    "TARG_RA",
    "TARG_DEC",
    "RA",
    "DEC",
    "ROLL",
    "GAIADR3",
    "GAIARA",
    "GAIADEC",
    "PARALLAX",
    "PMRA",
    "PMDEC",
    "2MASSID",
    "J_M",
    "H_M",
    "K_M",
    "G_M",
    "BP_M",
    "RP_M",
    "TEFF",
    "LOGG",
]

INSTRUMENTS = ["NIRDA", "VISDA"]

# Pointing jitter per frame (`pointing_jitter`): the 5 Hz attitude samples
# are smoothed with a running mean over 1 / JITTER_SPLIT seconds (first
# null at JITTER_SPLIT Hz). JITLO is the rms of the smoothed offsets
# about their frame mean, JITHI the rms of the samples about the smoothed
# offsets. Frames with fewer than MIN_JITTER_SAMPLES samples get NaN.
JITTER_SPLIT = 1.0
MIN_JITTER_SAMPLES = 5


# Per-frame star measurements of `visda.circle_photometry`: key, column
# name and unit.
SHAPE_COLUMNS = [
    ("centroid_row", "ROW", "pix"),
    ("centroid_column", "COLUMN", "pix"),
    ("width", "WIDTH", "pix"),
    ("elongation", "ELONG", None),
    ("skew", "SKEW", None),
    *[(f"core{radius}", f"CORE{radius}", None) for radius in CORE_RADII],
    ("captured", "CAPTURED", None),
    ("edge", "EDGE", None),
]

# Frame QUALITY bits: the pipeline's frame cuts that need no knowledge of
# the transit. NIRDA uses SETTLING, BACKGROUND, POINTING and FILLED; VISDA
# uses BACKGROUND, POINTING and ROI_EDGE.
SETTLING = 1
HIGH_BACKGROUND = 2
POINTING = 4
ROI_EDGE = 8
FILLED = 16
# SETTLING: frames within this time [min] of the file's first frame.
SETTLING_MINUTES = 2.0
# BACKGROUND: the excess is measured from the observation's quiet level
# (its BACKGROUND_PERCENTILE percentile), which changes with the detector
# temperature and the sky (VISDA 22 to 32 ct/s/pixel on HD 209458).
BACKGROUND_PERCENTILE = 10
# BACKGROUND: a frame is flagged when BACKGROUND_ERROR times its excess
# over the quiet level, summed over the aperture, is more than its
# expected noise (photons of the target and of the quiet sky in the
# aperture). BACKGROUND_ERROR is the fraction of the excess left as error
# in the aperture sum. The growth of the residual scatter with the excess
# gives 0.002 to 0.006 on both detectors (HD 189733, HD 209458, WASP-80,
# K2-141). The old fixed limit (40 ct/s/pixel) cut 30% of the VISDA
# frames of HD 189733, whose scatter was 5% above that of quiet frames.
BACKGROUND_ERROR = 0.003
# VISDA aperture of the flag: the 12-pixel circle (FLUX_U12).
FLAG_RADIUS = 12
# POINTING: NIRDA trace column more than this [pix] from its median, or
# spectrum shifted more than this along the rows; VISDA centroid more than
# this from its median.
MAX_OFFSET = {"NIRDA": 0.5, "VISDA": 1.0}
# POINTING (VISDA): CAPTURED below this fraction of its median over the
# frames within MAX_OFFSET.
MIN_CAPTURED = 0.97
# ROI_EDGE (VISDA): EDGE above this.
MAX_EDGE = 0.01
# FILLED (NIRDA, every frame of the file): FILLFRAC, the mean NIRDA_TRACE
# FILLED of the rows between the TRACE_BAND wavelengths, above this. Over
# 1530 NIRDA Level 3 files of 2026-12-10 (telegraph mask over all frames)
# the median is 0.017 and 98.6% are below 0.05; files with a mask spoiled
# by a pointing excursion reached 0.13 to 0.20.
MAX_FILL = 0.05
# NIRDA primary cards copied to NIRDA_FRAMES: the cold tip temperatures
# [K] that the Level 0 header records at the start of the file. They are
# header values of the science file, not telemetry; pandora-analysis cuts
# files with a warm cold tip 2.
COLDTIP_CARDS = {
    "TCLDTIP1": "[K] CCE cold tip 1 at the start of the file",
    "TCLDTIP2": "[K] CCE cold tip 2 at the start of the file",
}
# NIRDA primary cards copied to NIRDA_FRAMES: the read pattern of the
# integrations. Level 2 makes one frame per pair of consecutive groups
# (`NIRDALevel1HDUList.difference_sample`), GRPS - 1 frames per
# integration, numbered by GROUPDIFF. The first difference of an
# integration reads higher than the later ones: by 16 to 20% in GJ 367 b
# (3 groups, 2026-03-07 and 08) and 3 to 5% in HD 260655 (2026-11-24 to
# 29); WASP-17 b and HD 73583 b (6 groups) decline by 62 and 72% from the
# first difference to the last.
READOUT_CARDS = {
    "GRPS": "groups per integration",
    "READS": "reads per group",
    "GRPSAVGD": "1: reads of each group averaged onboard",
    "RESETS1": "resets before the first integration",
    "RESETS2": "resets before each later integration",
    "DROPS1": "frames dropped after the resets",
    "DROPS2": "frames dropped between groups",
    "DROPS3": "frames dropped after the last group",
}


def mid_times(hdulist):
    """Mid-exposure times of a Level 2 file's frames, and its first exposure
    start and last exposure end."""
    start, end = hdulist.exposure_windows
    return start + (end - start) / 2, start.min(), end.max()


def frames_hdu(hdulist, columns=(), cards=()):
    """Per-frame table of a Level 2 file: mid-exposure time, exposure time,
    the frame's index in the file, and ``columns``; ``cards`` go in its
    header."""
    instrument = hdulist[0].header["INSTRMNT"]
    middle, begin, end = mid_times(hdulist)
    exptime = u.Quantity(hdulist.exptime).to(u.s).value
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", unit="d", array=middle.jd),
            fits.Column(name="EXPTIME", format="D", unit="s", array=exptime),
            fits.Column(
                name="FRAME", format="K", array=np.arange(len(middle))
            ),
            *columns,
        ],
        name=f"{instrument}_FRAMES",
    )
    # PandoraHDUList.filename is the format file, so ask HDUList for the
    # path the file was opened from.
    path = fits.HDUList.filename(hdulist)
    hdu.header["INSTRMNT"] = instrument
    hdu.header["L2FILE"] = os.path.basename(path) if path else ""
    hdu.header["TIMESYS"] = "UTC"
    hdu.header["TIMEPIXR"] = 0.5
    for key, value, comment in cards:
        hdu.header[key] = (value, comment)
    return hdu, begin, end


def quality_column(quality):
    return fits.Column(name="QUALITY", format="J", array=quality)


def high_background(background, area, flux, exptime):
    """Frames whose background error would exceed their noise.

    The excess of each frame over the quiet level (the
    BACKGROUND_PERCENTILE percentile) leaves an error of about
    ``BACKGROUND_ERROR * excess * area`` in the aperture sum. A frame is
    flagged when this is more than the photon noise of the target and the
    quiet sky in the aperture.

    Parameters
    ----------
    background : numpy.ndarray
        Sky level per frame [ct/s/pix].
    area : float
        Aperture area [pix].
    flux : numpy.ndarray
        Target flux in the aperture per frame [ct/s].
    exptime : numpy.ndarray or float
        Exposure time per frame [s].

    Returns
    -------
    high : numpy.ndarray of bool
        Flagged frames.
    quiet : float
        Quiet level [ct/s/pix].
    limit : float
        Median largest allowed excess [ct/s/pix].
    """
    background = np.asarray(background, float)
    exptime = np.asarray(exptime, float)
    quiet = float(np.nanpercentile(background, BACKGROUND_PERCENTILE))
    typical = max(float(np.nanmedian(flux)), 0.0)
    noise = np.sqrt((typical + area * max(quiet, 0.0)) / exptime)
    limit = noise / (BACKGROUND_ERROR * area)
    high = ~(background - quiet < limit)
    return high, quiet, float(np.nanmedian(limit))


def filled_fraction(spectra):
    """FILLFRAC: the mean filled fraction (``filled`` of
    `NIRDALevel2HDUList.extract_spectra`) of the rows between the
    TRACE_BAND wavelengths, or of all rows without wavelengths; 1 when no
    row has a profile."""
    wavelength = np.asarray(spectra["wavelength"], float)
    band = (wavelength > TRACE_BAND[0]) & (wavelength < TRACE_BAND[1])
    if not band.any():
        band[:] = True
    filled = np.asarray(spectra["filled"], float)[band]
    filled = filled[np.isfinite(filled)]
    return float(filled.mean()) if len(filled) else 1.0


def nirda_quality(hdulist, spectra, background):
    """Frame QUALITY of a NIRDA file (SETTLING, HIGH_BACKGROUND, POINTING,
    FILLED) and the header cards that define it."""
    middle = mid_times(hdulist)[0]
    quality = np.zeros(len(background), np.int32)
    minutes = (middle - middle.min()).to(u.min).value
    quality[minutes < SETTLING_MINUTES] |= SETTLING
    valid = np.isfinite(spectra["aperture_flux"]).all(axis=0)
    area = float(np.sum(spectra["aperture_width"][valid]))
    flux = np.nansum(spectra["aperture_flux"][:, valid], axis=1)
    exptime = u.Quantity(hdulist.exptime).to(u.s).value
    high, quiet, limit = high_background(background, area, flux, exptime)
    quality[high] |= HIGH_BACKGROUND
    column = spectra["centroid_column"]
    steady = (np.abs(column - np.nanmedian(column)) < MAX_OFFSET["NIRDA"]) & (
        np.abs(spectra["row_shift"]) < MAX_OFFSET["NIRDA"]
    )
    quality[~steady] |= POINTING
    fill = filled_fraction(spectra)
    if fill > MAX_FILL:
        quality |= FILLED
    cards = [
        ("QBIT1", "SETTLING", "within SETTLMIN of the first frame"),
        ("QBIT2", "BACKGROUND", "BKGERR x excess x BKGAREA > frame noise"),
        ("QBIT4", "POINTING", "COLUMN off its median or ROWSHIFT > MAXOFF"),
        ("SETTLMIN", SETTLING_MINUTES, "[min] settling time"),
        ("BKGQUIET", quiet, "[ct/s/pix] 10th percentile of BACKGROUND"),
        ("BKGERR", BACKGROUND_ERROR, "background error per unit excess"),
        ("BKGAREA", area, "[pix] aperture area of the flag"),
        ("MAXBKG", limit, "[ct/s/pix] median largest excess"),
        ("MAXOFF", MAX_OFFSET["NIRDA"], "[pix] largest trace offset"),
        ("QBIT16", "FILLED", "FILLFRAC above MAXFILL (all frames)"),
        ("FILLFRAC", fill, "mean FILLED of the 0.9-1.6 um rows"),
        ("MAXFILL", MAX_FILL, "largest FILLFRAC"),
    ]
    return quality, cards


def visda_quality(photometry, background, exptime):
    """Frame QUALITY of a VISDA file (HIGH_BACKGROUND, POINTING, ROI_EDGE)
    and the header cards that define it."""
    quality = np.zeros(len(background), np.int32)
    area = np.pi * FLAG_RADIUS**2
    high, quiet, limit = high_background(
        background, area, photometry[f"flux_u{FLAG_RADIUS}"], exptime
    )
    quality[high] |= HIGH_BACKGROUND
    offset = np.hypot(
        photometry["centroid_row"] - photometry["row"],
        photometry["centroid_column"] - photometry["column"],
    )
    settled = offset < MAX_OFFSET["VISDA"]
    captured = photometry["captured"]
    reference = np.median(captured[settled]) if settled.any() else np.nan
    steady = settled & (captured > MIN_CAPTURED * reference)
    quality[~steady] |= POINTING
    quality[~(photometry["edge"] < MAX_EDGE)] |= ROI_EDGE
    cards = [
        ("QBIT2", "BACKGROUND", "BKGERR x excess x BKGAREA > frame noise"),
        ("QBIT4", "POINTING", "offset > MAXOFF or CAPTURED low"),
        ("QBIT8", "ROI_EDGE", "EDGE above MAXEDGE"),
        ("BKGQUIET", quiet, "[ct/s/pix] 10th percentile of BACKGROUND"),
        ("BKGERR", BACKGROUND_ERROR, "background error per unit excess"),
        ("BKGAREA", area, "[pix] aperture area of the flag"),
        ("MAXBKG", limit, "[ct/s/pix] median largest excess"),
        ("MAXOFF", MAX_OFFSET["VISDA"], "[pix] largest centroid offset"),
        ("MINCAPT", MIN_CAPTURED, "smallest CAPTURED / settled median"),
        ("MAXEDGE", MAX_EDGE, "largest EDGE"),
    ]
    return quality, cards


def pointing_jitter(seconds, ra, dec, roll, starts, ends):
    """Rms pointing offsets in each exposure window below and above
    JITTER_SPLIT Hz.

    Samples that are not finite, are exactly 0 or are single-sample
    glitches (`utils.attitude_glitches`) are left out, as in the pointing
    averages of VECTORS.

    Parameters
    ----------
    seconds : np.ndarray
        Attitude sample times [s].
    ra, dec, roll : np.ndarray
        Attitude samples [deg].
    starts, ends : np.ndarray
        Exposure windows [s], on the clock of `seconds`.

    Returns
    -------
    low, high : np.ndarray
        JITLO and JITHI [arcsec] per window: the rms of the running mean
        over 1 / JITTER_SPLIT s about its window mean, and the rms of the
        samples about the running mean (RA times cos Dec and Dec offsets
        added in quadrature). NaN for windows with fewer than
        MIN_JITTER_SAMPLES samples.
    """
    seconds, ra, dec, roll = (
        np.asarray(a, float) for a in (seconds, ra, dec, roll)
    )
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    low, high = np.full(len(starts), np.nan), np.full(len(starts), np.nan)
    valid = np.isfinite(seconds) & np.isfinite(ra) & np.isfinite(dec)
    valid &= np.isfinite(roll) & (ra != 0) & (dec != 0) & (roll != 0)
    if valid.sum() < MIN_JITTER_SAMPLES:
        return low, high
    order = np.argsort(seconds[valid])
    t, ra, dec, roll = (a[valid][order] for a in (seconds, ra, dec, roll))
    keep = ~attitude_glitches(ra, dec, roll)
    t, ra, dec = t[keep], ra[keep], dec[keep]
    dec0 = float(np.mean(dec))
    x = wrap_deg(ra - circular_mean_deg(ra)) * np.cos(np.radians(dec0))
    x, y = x * 3600, (dec - dec0) * 3600
    # Running mean over the samples within half the window of each one.
    half = 0.5 / JITTER_SPLIT
    first = np.searchsorted(t, t - half, "left")
    last = np.searchsorted(t, t + half, "right")
    count = last - first
    smooth = []
    for offsets in (x, y):
        total = np.concatenate([[0.0], np.cumsum(offsets)])
        smooth.append((total[last] - total[first]) / count)
    sx, sy = smooth
    rx, ry = x - sx, y - sy
    begin = np.searchsorted(t, starts, "left")
    end = np.searchsorted(t, ends, "left")
    for i, (j, k) in enumerate(zip(begin, end)):
        if k - j < MIN_JITTER_SAMPLES:
            continue
        lx, ly = sx[j:k] - sx[j:k].mean(), sy[j:k] - sy[j:k].mean()
        low[i] = np.sqrt(np.mean(lx**2 + ly**2))
        high[i] = np.sqrt(np.mean(rx[j:k] ** 2 + ry[j:k] ** 2))
    return low, high


def pointing_columns(hdulist):
    """Per-frame pointing columns, NaN where their source is missing:

    - POSX and POSY: the target's detector position predicted from the
      attitude in each frame (VECTORS);
    - JITLO and JITHI: the pointing jitter below and above JITTER_SPLIT Hz
      within each frame (`pointing_jitter`), from the attitude samples
      (ASTROMETRY);
    - EARTHANG: the angle between the boresight and the center of the
      Earth, and VITLMISS: the attitude samples missing or invalid in the
      frame (VECTORS)."""
    n_frames = len(hdulist["TIME"].data)
    values = {
        name: np.full(n_frames, np.nan)
        for name in ("POSX", "POSY", "EARTHANG", "VITLMISS")
    }
    if "VECTORS" in hdulist:
        vectors = hdulist["VECTORS"].data
        for name, key in (
            ("POSX", "posx"),
            ("POSY", "posy"),
            ("EARTHANG", "earth_angle"),
            ("VITLMISS", "vitl_missing_frames"),
        ):
            if key in vectors.columns.names:
                values[name] = np.asarray(vectors[key], float)
    low, high = np.full(n_frames, np.nan), np.full(n_frames, np.nan)
    if "ASTROMETRY" in hdulist:
        try:
            times, ra, dec, roll = hdulist.astrometry
        except (KeyError, ValueError) as error:
            logger.warning(f"No attitude samples for the jitter: {error}")
        else:
            starts, ends = hdulist.exposure_windows
            zero = starts.min()
            low, high = pointing_jitter(
                (times - zero).to_value(u.s),
                ra,
                dec,
                roll,
                (starts - zero).to_value(u.s),
                (ends - zero).to_value(u.s),
            )
    return [
        fits.Column(name="POSX", format="D", unit="pix", array=values["POSX"]),
        fits.Column(name="POSY", format="D", unit="pix", array=values["POSY"]),
        fits.Column(name="JITLO", format="D", unit="arcsec", array=low),
        fits.Column(name="JITHI", format="D", unit="arcsec", array=high),
        fits.Column(
            name="EARTHANG", format="D", unit="deg", array=values["EARTHANG"]
        ),
        fits.Column(name="VITLMISS", format="D", array=values["VITLMISS"]),
    ]


def numeric_cards(hdulist, comments, kind=float):
    """The cards of `comments` (keyword: comment) in a Level 2 primary
    header that hold a finite number, as `kind`. Others are left out, and
    the format check then adds them empty with a warning."""
    cards = []
    for key, comment in comments.items():
        value = hdulist[0].header.get(key)
        if (
            isinstance(value, (int, float, np.number))
            and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value)
        ):
            cards.append((key, kind(value), comment))
    return cards


def coldtip_cards(hdulist):
    """The `COLDTIP_CARDS` of a NIRDA Level 2 primary header that hold a
    finite number. A Level 3 file has one NIRDA file, so its NIRDA_FRAMES
    header holds that file's values."""
    return numeric_cards(hdulist, COLDTIP_CARDS)


def readout_cards(hdulist):
    """The `READOUT_CARDS` of a NIRDA Level 2 primary header that hold a
    finite number, as integers."""
    return numeric_cards(hdulist, READOUT_CARDS, int)


def group_differences(hdulist):
    """GROUPDIFF: the position of each NIRDA Level 2 frame within its
    integration, 0 for the first difference (group 1 - group 0), counted
    from the INTEGRATION number of each frame; -1 in files without
    INTEGRATION or with one that does not match the frames."""
    n_frames = len(hdulist["TIME"].data)
    position = np.full(n_frames, -1, np.int16)
    if "INTEGRATION" not in hdulist:
        return position
    integration = np.asarray(hdulist["INTEGRATION"].data).ravel()
    if len(integration) != n_frames:
        return position
    # Frames are in time order: a new integration starts wherever the
    # number changes.
    start = np.r_[True, integration[1:] != integration[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(n_frames), 0))
    return (np.arange(n_frames) - first).astype(np.int16)


def nirda_frame_columns(hdulist, spectra):
    """Per-frame NIRDA columns: position within the integration
    (`group_differences`), QUALITY (`nirda_quality`), trace centroid,
    shift along the rows and width (`NIRDALevel2HDUList.extract_spectra`),
    median row background, and the predicted target position; and the
    header cards: QUALITY definitions, the file's cold tip temperatures
    (`coldtip_cards`) and read pattern (`readout_cards`)."""
    background = np.median(hdulist["BACKGROUND"].data, axis=1)
    quality, cards = nirda_quality(hdulist, spectra, background)
    cards = cards + coldtip_cards(hdulist) + readout_cards(hdulist)
    columns = [
        fits.Column(
            name="GROUPDIFF", format="I", array=group_differences(hdulist)
        ),
        quality_column(quality),
        fits.Column(
            name="COLUMN",
            format="D",
            unit="pix",
            array=spectra["centroid_column"],
        ),
        fits.Column(
            name="ROWSHIFT", format="D", unit="pix", array=spectra["row_shift"]
        ),
        fits.Column(
            name="WIDTH", format="D", unit="pix", array=spectra["width"]
        ),
        fits.Column(
            name="BACKGROUND", format="D", unit="ct / s", array=background
        ),
        *pointing_columns(hdulist),
    ]
    return columns, cards


def visda_frame_columns(hdulist, photometry):
    """Per-frame VISDA columns: QUALITY (`visda_quality`), the target's
    centroid and shape (`VISDALevel2HDUList.aperture_photometry`),
    background, and the predicted target position; and the QUALITY header
    cards."""
    background = hdulist["BACKGROUND"].data
    exptime = u.Quantity(hdulist.exptime).to(u.s).value
    quality, cards = visda_quality(photometry, background, exptime)
    columns = [
        quality_column(quality),
        *[
            fits.Column(
                name=name, format="D", unit=unit, array=photometry[key]
            )
            for key, name, unit in SHAPE_COLUMNS
        ],
        fits.Column(
            name="BACKGROUND", format="D", unit="ct / s", array=background
        ),
        *pointing_columns(hdulist),
    ]
    return columns, cards


def nirda_spectra_hdus(spectra):
    """NIRDA_FLUX (optimal flux per frame and row), NIRDA_FLUX_APER
    (lobe-aperture flux per frame and row) and NIRDA_TRACE (wavelength,
    trace column, aperture width, masked and filled fractions, residual
    background and guard-band flux per row) from
    `NIRDALevel2HDUList.extract_spectra` with the lobe aperture."""
    if spectra["aperture"] != "lobes":
        raise ValueError("Level 3 spectra use the lobe aperture.")
    flux = fits.ImageHDU(spectra["flux"], name="NIRDA_FLUX")
    flux.header["UNIT"] = ("ct / s", "optimal flux per frame and row")
    flux.header["EXTRACT"] = ("OPTIMAL", "profile-weighted (Horne 1986)")
    flux.header["PROFILE"] = ("SHRUNK", "frame profiles shrunk to the median")
    # A file without valid rows has no contamination (NaN); FITS headers
    # take no NaN, so such cards are left out.
    for key, value, comment in [
        (
            "SHRINKW",
            spectra["shrink_weight"],
            "frame profile weight (0 median, 1 frame)",
        ),
        (
            "NOISEA",
            spectra["noise"][0],
            "[(ct/s)^2] pixel variance a + b level: a",
        ),
        ("NOISEB", spectra["noise"][1], "[ct/s] b"),
        (
            "CONTAM",
            spectra["contamination"],
            "guard-band flux / aperture flux",
        ),
    ]:
        if np.isfinite(value):
            flux.header[key] = (value, comment)
    flux.header["GUARDIN"] = (GUARD_BAND[0], "[pix] guard band inner edge")
    flux.header["GUARDOUT"] = (GUARD_BAND[1], "[pix] guard band outer edge")
    aperture = fits.ImageHDU(spectra["aperture_flux"], name="NIRDA_FLUX_APER")
    aperture.header["UNIT"] = ("ct / s", "aperture flux per frame and row")
    aperture.header["APERTURE"] = ("LOBES", "box keeping both PSF lobes")
    aperture.header["LOBEDT"] = (
        spectra["lobe_dt"],
        "[K] mirror dT of the aperture",
    )
    aperture.header["LOBEMARG"] = (
        spectra["lobe_margin"],
        "lobe widths kept beyond each lobe",
    )
    trace = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="ROW", format="K", unit="pix", array=spectra["row"]
            ),
            fits.Column(
                name="WAVELENGTH",
                format="D",
                unit="um",
                array=spectra["wavelength"],
            ),
            fits.Column(
                name="COLUMN", format="D", unit="pix", array=spectra["column"]
            ),
            fits.Column(
                name="APWIDTH",
                format="D",
                unit="pix",
                array=spectra["aperture_width"],
            ),
            fits.Column(name="FILLED", format="D", array=spectra["filled"]),
            fits.Column(name="MASKED", format="D", array=spectra["masked"]),
            fits.Column(
                name="BKGRESID",
                format="D",
                unit="ct / s",
                array=spectra["background_residual"],
            ),
            fits.Column(name="CONTAM", format="D", array=spectra["guard"]),
        ],
        name="NIRDA_TRACE",
    )
    return [flux, aperture, trace]


def visda_flux_hdu(photometry):
    """VISDA_FLUX: the target's flux per frame in circles, with (``R``) and
    without (``U``) the far bad pixels, and in the grown scene aperture
    (``A``), from `VISDALevel2HDUList.aperture_photometry`."""
    columns = [
        fits.Column(
            name=f"FLUX_{name[5:].upper()}",
            format="D",
            unit="ct / s",
            array=values,
        )
        for name, values in photometry.items()
        if name.startswith("flux_")
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="VISDA_FLUX")
    hdu.header["STARROW"] = (photometry["row"], "[pix] circle center row")
    hdu.header["STARCOL"] = (
        photometry["column"],
        "[pix] circle center column",
    )
    hdu.header["MASKDIST"] = (
        MASK_BAD_BEYOND,
        "[pix] R circles leave out bad pixels beyond",
    )
    hdu.header["APERGROW"] = (
        APERTURE_GROW,
        "[pix] A: APERTURE target pixels grown by",
    )
    hdu.header["APERPIX"] = (
        photometry["aperture_pixels"],
        "pixels in the A aperture",
    )
    return hdu


def visda_stamp_hdus(hdulist, photometry):
    """VISDA_STAMP (SCIENCE minus BACKGROUND per frame, 33 x 33 pixels
    about the circle center of VISDA_FLUX) and VISDA_STAMP_QUALITY (its
    QUALITY), for pixel-level decorrelation
    (`VISDALevel2HDUList.target_stamp`). The stamp is stored as the
    `float_compression` setting chooses when written."""
    cut = hdulist.target_stamp(photometry["row"], photometry["column"])
    stamp = fits.CompImageHDU(cut["stamp"], name="VISDA_STAMP")
    stamp.header["UNIT"] = ("ct / s", "SCIENCE minus BACKGROUND")
    stamp.header["STMPROW"] = (cut["row"], "[pix] detector row of pixel 0")
    stamp.header["STMPCOL"] = (
        cut["column"],
        "[pix] detector column of pixel 0",
    )
    quality = fits.CompImageHDU(cut["quality"], name="VISDA_STAMP_QUALITY")
    return [stamp, quality]


def visda_field_hdus(hdulist):
    """VISDA_FIELDS (one row per field star) and VISDA_FIELD_FLUX (circle
    fluxes, centroids and shape per frame, one value per field star) of a
    VISDA Level 2 file with field ROIs
    (`VISDALevel2HDUList.field_photometry`); empty without them."""
    photometry = hdulist.field_photometry()
    if photometry is None:
        return []
    table = hdulist["FIELD_TABLE"].data
    fields = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="ROI", format="K", array=table["ROI"]),
            fits.Column(
                name="STARROW", format="D", unit="pix", array=photometry["row"]
            ),
            fits.Column(
                name="STARCOL",
                format="D",
                unit="pix",
                array=photometry["column"],
            ),
            *[
                fits.Column(
                    name=name,
                    format="D",
                    unit=unit,
                    array=table[name],
                )
                for name, unit in [
                    ("EDGEDIST", "pix"),
                    ("CATRA", "deg"),
                    ("CATDEC", "deg"),
                    ("CATMAG", None),
                ]
            ],
        ],
        name="VISDA_FIELDS",
    )
    form = f"{len(table)}D"
    flux = fits.BinTableHDU.from_columns(
        [
            *[
                fits.Column(
                    name=f"FLUX_{name[5:].upper()}",
                    format=form,
                    unit="ct / s",
                    array=values,
                )
                for name, values in photometry.items()
                if name.startswith("flux_")
            ],
            *[
                fits.Column(
                    name=name, format=form, unit=unit, array=photometry[key]
                )
                for key, name, unit in SHAPE_COLUMNS
            ],
        ],
        name="VISDA_FIELD_FLUX",
    )
    flux.header["MASKDIST"] = (
        MASK_BAD_BEYOND,
        "[pix] R circles leave out bad pixels beyond",
    )
    return [fields, flux]


@register_hdulist(
    lambda h: (
        h
        and (h[0].header.get("TELESCOP") == "NASA Pandora")
        & (h[0].header.get("PFCLASS") == "Level3HDUList")
    )
)
class Level3HDUList(PandoraHDUList):
    """One observation: the NIRDA and VISDA files that were taken together.

    Each detector has a FRAMES table: time, exposure time, frame QUALITY
    bits (cuts that need no knowledge of the transit, defined by QBIT<n>
    header cards; NIRDA also has the cold tip temperatures of its Level 0
    header, TCLDTIP1 and TCLDTIP2, and its read pattern, GRPS, READS and
    the RESETS and DROPS cards), and the per-frame centroid, width,
    background and predicted target position (NIRDA also the spectrum's
    shift along the rows and each frame's position within its integration,
    GROUPDIFF; VISDA also the PSF elongation, skew, core and captured
    fractions and the flux on the ROI edge). NIRDA also
    has its optimal spectra (NIRDA_FLUX, frames by rows), its spectra in
    an aperture that keeps both PSF lobes (NIRDA_FLUX_APER), and their
    wavelengths, trace, aperture widths, residual background and
    guard-band flux (NIRDA_TRACE); VISDA has the target's aperture fluxes
    (VISDA_FLUX), its 33 x 33 pixel stamp per frame (VISDA_STAMP, with
    VISDA_STAMP_QUALITY) and, with field ROIs, the field stars
    (VISDA_FIELDS) and their fluxes and shapes per frame
    (VISDA_FIELD_FLUX). An incomplete
    observation has only one of the two detectors, and only that
    detector's extensions.
    """

    filename = FORMATSDIR + "level3/level3.xlsx"
    level = 3

    @classmethod
    def from_level2(cls, *hdulists):
        """Level 3 file from the Level 2 files of one observation.

        Parameters
        ----------
        *hdulists : PandoraHDUList or None
            At most one NIRDA and one VISDA Level 2 file of the same target.
            None entries are ignored.

        Returns
        -------
        Level3HDUList
        """
        by_instrument = {}
        for hdulist in hdulists:
            if hdulist is None:
                continue
            if getattr(hdulist, "level", None) != 2:
                raise ValueError("Level 3 is made from Level 2 files.")
            instrument = hdulist[0].header["INSTRMNT"]
            if instrument in by_instrument:
                raise ValueError(
                    f"Two {instrument} files given; an observation has one "
                    "file per detector."
                )
            by_instrument[instrument] = hdulist
        if not by_instrument:
            raise ValueError("No Level 2 file given.")
        targets = {h[0].header["TARG_ID"] for h in by_instrument.values()}
        if len(targets) > 1:
            raise ValueError(f"Files of different targets: {sorted(targets)}.")

        # The VISDA header holds the target coordinates and the onboard
        # attitude; the NIRDA values are copied from VISDA files.
        anchor = by_instrument.get("VISDA", by_instrument.get("NIRDA"))
        primary = fits.PrimaryHDU()
        primary.header["EXTNAME"] = "PRIMARY"
        for key in TARGET_CARDS:
            if key in anchor[0].header:
                primary.header[key] = (
                    anchor[0].header[key],
                    anchor[0].header.comments[key],
                )
        primary.header["TELESCOP"] = "NASA Pandora"
        primary.header["PFSOFTV"] = __version__
        primary.header["PRSOFTV"] = prversion
        primary.header["PPSOFTV"] = ppversion
        primary.header["PFCLASS"] = cls.__name__
        primary.header["PFTIME"] = (
            Time.now().isot,
            "Pandora DPC Processing Time",
        )
        hdus, begins, ends = [primary], [], []
        for instrument in INSTRUMENTS:
            primary.header[f"HAS{instrument}"] = instrument in by_instrument
            if instrument in by_instrument:
                hdulist = by_instrument[instrument]
                if instrument == "NIRDA":
                    spectra = hdulist.extract_spectra()
                    columns, cards = nirda_frame_columns(hdulist, spectra)
                    extensions = nirda_spectra_hdus(spectra)
                else:
                    photometry = hdulist.aperture_photometry()
                    columns, cards = visda_frame_columns(hdulist, photometry)
                    extensions = [
                        visda_flux_hdu(photometry),
                        *visda_stamp_hdus(hdulist, photometry),
                        *visda_field_hdus(hdulist),
                    ]
                hdu, begin, end = frames_hdu(hdulist, columns, cards)
                hdus.extend([hdu, *extensions])
                begins.append(begin)
                ends.append(end)
        primary.header["DATE-BEG"] = min(begins).utc.isot
        primary.header["DATE-END"] = max(ends).utc.isot
        primary.header["NEXTEND"] = len(hdus) - 1
        return cls(fits.HDUList(hdus))

    @property
    def instruments(self):
        """Detectors in this observation."""
        return [i for i in INSTRUMENTS if self[0].header.get(f"HAS{i}")]
