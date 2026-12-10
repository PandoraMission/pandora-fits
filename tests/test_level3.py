# Standard library
import sqlite3

# Third-party
import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

# First-party/Local
import pandorafits as pf
from pandorafits import __version__
from pandorafits.database import DPC_KEYS
from pandorafits.database.level0 import Level0DataBase
from pandorafits.database.level2 import Level2DataBase
from pandorafits.database.level3 import Level3DataBase
from pandorafits.level3 import (
    HIGH_BACKGROUND,
    MIN_CAPTURED,
    POINTING,
    ROI_EDGE,
    SETTLING,
    Level3HDUList,
    nirda_spectra_hdus,
    visda_quality,
)
from pandorafits.nirda import (
    BOX_WIDTH,
    LOBE_MARGIN,
    NIRDALevel1HDUList,
    NIRDALevel2HDUList,
    dispersion_shift,
    lobe_widths,
)
from pandorafits.utils import grow_mask
from pandorafits.visda import VISDALevel2HDUList

JD0 = 2461300.0
DAY = 86400
VERSION = __version__.replace(".", "-")

LEVEL2_CLASSES = {"NIRDA": NIRDALevel2HDUList, "VISDA": VISDALevel2HDUList}

# Synthetic NIRDA subarray: a curved Gaussian trace with a known flux per
# row, with features that fix the spectrum's position along the rows, and
# a row background that changes from frame to frame. A bad pixel
# on the trace wing is filled; one on the trace peak leaves too little of
# its row unfilled, so that row is NaN.
NIRDA_ROWS, NIRDA_COLUMNS = 40, 20
ROW0, COLUMN0 = 959, 1737
TRACE_SIGMA = 1.2
BAD_PIXELS = [(20, 12), (30, 10)]
PEAK_ROW = 30


def trace_center_truth():
    rows = np.arange(NIRDA_ROWS)
    return 9.6 + 0.02 * (rows - 20) + 0.001 * (rows - 20) ** 2


def row_flux_truth():
    rows = np.arange(NIRDA_ROWS)
    return 1000.0 * (1 + rows / NIRDA_ROWS) * (1 + 0.2 * np.sin(rows / 2.5))


def nirda_hdus(nframes, seed=0):
    """SCIENCE, QUALITY, WAVELENGTH_SOLUTION and BACKGROUND extensions."""
    rng = np.random.default_rng(seed)
    columns = np.arange(NIRDA_COLUMNS)
    offset = columns[None, :] - trace_center_truth()[:, None]
    profile = np.exp(-0.5 * (offset / TRACE_SIGMA) ** 2)
    profile /= profile.sum(axis=1, keepdims=True)
    background = 5.0 + rng.normal(0, 0.5, (nframes, NIRDA_ROWS))
    science = (
        row_flux_truth()[None, :, None] * profile[None]
        + background[:, :, None]
        + rng.normal(0, 0.3, (nframes, NIRDA_ROWS, NIRDA_COLUMNS))
    )
    quality = np.zeros((NIRDA_ROWS, NIRDA_COLUMNS), np.int16)
    for row, column in BAD_PIXELS:
        science[:, row, column] = 0.0
        quality[row, column] = 1
    wavelength = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="row",
                format="D",
                array=ROW0 + np.arange(NIRDA_ROWS, dtype=float),
            ),
            fits.Column(
                name="wavelength",
                format="D",
                array=np.linspace(1.8, 0.8, NIRDA_ROWS),
            ),
        ],
        name="WAVELENGTH_SOLUTION",
    )
    return [
        fits.ImageHDU(science, name="SCIENCE"),
        fits.ImageHDU(quality, name="QUALITY"),
        wavelength,
        fits.ImageHDU(background, name="BACKGROUND"),
    ]


# Synthetic VISDA region: a Gaussian star that jitters, a sky level that
# changes from frame to frame, and two hot pixels flagged in QUALITY, one
# near the star (kept by every circle) and one 11.4 pixels from it (left
# out of the R circles with its neighbors). The scene APERTURE marks the
# target within 8 pixels of the star.
VISDA_SIZE = 50
STAR = (24.3, 25.6)
STAR_FLUX = 1.0e5
STAR_SIGMA = 2.0
HOT_FLUX = 500.0
NEAR_HOT, FAR_HOT = (27, 25), (24, 37)
APERTURE_RADIUS = 8


def visda_target_pixels():
    rows, columns = np.mgrid[:VISDA_SIZE, :VISDA_SIZE]
    return np.hypot(rows - STAR[0], columns - STAR[1]) <= APERTURE_RADIUS


def visda_hdus(nframes, seed=0):
    """SCIENCE, QUALITY, APERTURE and BACKGROUND extensions."""
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[:VISDA_SIZE, :VISDA_SIZE]
    star_rows = STAR[0] + rng.normal(0, 0.05, nframes)
    star_columns = STAR[1] + rng.normal(0, 0.05, nframes)
    distance2 = (rows[None] - star_rows[:, None, None]) ** 2 + (
        columns[None] - star_columns[:, None, None]
    ) ** 2
    star = np.exp(-0.5 * distance2 / STAR_SIGMA**2)
    star *= STAR_FLUX / (2 * np.pi * STAR_SIGMA**2)
    background = 20.0 + rng.normal(0, 1.0, nframes)
    science = (
        star
        + background[:, None, None]
        + rng.normal(0, 1.0, (nframes, VISDA_SIZE, VISDA_SIZE))
    )
    quality = np.zeros((VISDA_SIZE, VISDA_SIZE), np.int16)
    for pixel in (NEAR_HOT, FAR_HOT):
        science[:, pixel[0], pixel[1]] += HOT_FLUX
        quality[pixel] = 1
    aperture = np.where(visda_target_pixels(), 2, 0).astype(np.int16)
    return [
        fits.ImageHDU(science, name="SCIENCE"),
        fits.ImageHDU(quality, name="QUALITY"),
        fits.ImageHDU(aperture, name="APERTURE"),
        fits.ImageHDU(background, name="BACKGROUND"),
    ]


# Synthetic field ROIs: a star in each, at (row, column, flux) in the ROI,
# and a flagged hot pixel 11 pixels from the first star.
FIELD_SIZE = 40
FIELD_STARS = [(20.3, 18.7, 3.0e4), (15.5, 22.2, 1.0e4)]
FIELD_CORNERS = [(500, 1100), (1300, 700)]
FIELD_HOT = (20, 30)


def field_hdus(nframes, seed=1):
    """FIELD_SCIENCE, FIELD_QUALITY, FIELD_BACKGROUND and FIELD_TABLE."""
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[:FIELD_SIZE, :FIELD_SIZE]
    science, background = [], []
    for row, column, flux in FIELD_STARS:
        star = np.exp(
            -0.5 * ((rows - row) ** 2 + (columns - column) ** 2) / 4.0
        ) * (flux / (8 * np.pi))
        sky = 30.0 + rng.normal(0, 1.0, nframes)
        science.append(
            star
            + sky[:, None, None]
            + rng.normal(0, 1.0, (nframes, FIELD_SIZE, FIELD_SIZE))
        )
        background.append(sky)
    science = np.asarray(science)
    quality = np.zeros((2, FIELD_SIZE, FIELD_SIZE), np.int16)
    science[0, :, FIELD_HOT[0], FIELD_HOT[1]] += HOT_FLUX
    quality[0][FIELD_HOT] = 1
    # FIELD_TABLE positions are those of the Level 2 median image, here
    # half a pixel off; the photometry refines them.
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="ROI", format="K", array=[3, 5]),
            fits.Column(
                name="ROISTRTY",
                format="K",
                array=[r for r, _ in FIELD_CORNERS],
            ),
            fits.Column(
                name="ROISTRTX",
                format="K",
                array=[c for _, c in FIELD_CORNERS],
            ),
            fits.Column(
                name="STARROW",
                format="D",
                array=[
                    r0 + row + 0.5
                    for (r0, _), (row, _, _) in zip(FIELD_CORNERS, FIELD_STARS)
                ],
            ),
            fits.Column(
                name="STARCOL",
                format="D",
                array=[
                    c0 + column - 0.5
                    for (_, c0), (_, column, _) in zip(
                        FIELD_CORNERS, FIELD_STARS
                    )
                ],
            ),
            *[
                fits.Column(name=name, format="D", array=values)
                for name, values in [
                    ("EDGEDIST", [18.7, 15.5]),
                    ("DETSIG", [300.0, 100.0]),
                    ("CATRA", [100.1, np.nan]),
                    ("CATDEC", [-5.1, np.nan]),
                    ("CATMAG", [11.5, np.nan]),
                    ("CATDIST", [4.0, np.nan]),
                ]
            ],
        ],
        name="FIELD_TABLE",
    )
    return [
        fits.ImageHDU(science, name="FIELD_SCIENCE"),
        fits.ImageHDU(quality, name="FIELD_QUALITY"),
        fits.ImageHDU(np.asarray(background), name="FIELD_BACKGROUND"),
        table,
    ]


def level2(instrument, start, nframes, exptime, targ_id="A", ra=100.0):
    """A small Level 2 file: frames of `exptime` seconds from `start`
    seconds after JD0, timed at mid-exposure, with the synthetic images of
    `nirda_hdus` or `visda_hdus`."""
    middle = JD0 + (start + exptime * (np.arange(nframes) + 0.5)) / DAY
    time = fits.ImageHDU(middle, name="TIME")
    time.header["TIMEPIXR"] = 0.5
    exposure = fits.ImageHDU(np.full(nframes, float(exptime)), name="EXPTIME")
    exposure.header["UNIT"] = "s"
    primary = fits.PrimaryHDU()
    for key, value in [
        ("TELESCOP", "NASA Pandora"),
        ("INSTRMNT", instrument),
        ("PFCLASS", f"{instrument}Level2HDUList"),
        ("TARG_ID", targ_id),
        ("TARG_RA", ra),
        ("TARG_DEC", -5.0),
        ("RA", ra + 0.001),
        ("DEC", -5.0),
        ("ROLL", 10.0),
        ("J_M", 8.0),
        ("ROISTRTY", ROW0),
        ("ROISTRTX", COLUMN0),
    ]:
        primary.header[key] = value
    hdus = [primary, time, exposure]
    if instrument == "NIRDA":
        hdus.extend(nirda_hdus(nframes))
    else:
        hdus.extend(visda_hdus(nframes))
    return LEVEL2_CLASSES[instrument](fits.HDUList(hdus), validate=False)


def test_level3_from_both_detectors(tmp_path):
    # NIRDA starts 40 s before VISDA; its coordinates differ so the test
    # shows which file the target cards come from.
    nirda = level2("NIRDA", -40, 30, 6.3, ra=101.0)
    visda = level2("VISDA", 0, 20, 10.0)
    path = tmp_path / "level3.fits"
    nirda.to_level3(visda).writeto(path)

    level3 = pf.open(path)
    assert isinstance(level3, Level3HDUList)
    Level3HDUList(level3, warn=False)
    header = level3[0].header
    assert header["TARG_ID"] == "A" and header["TARG_RA"] == 100.0
    assert header["J_M"] == 8.0
    assert header["HASNIRDA"] and header["HASVISDA"]
    assert level3.instruments == ["NIRDA", "VISDA"]
    for instrument, hdulist in [("NIRDA", nirda), ("VISDA", visda)]:
        frames = level3[f"{instrument}_FRAMES"]
        assert frames.header["INSTRMNT"] == instrument
        assert np.allclose(frames.data["TIME"], hdulist["TIME"].data)
        assert np.allclose(frames.data["EXPTIME"], hdulist["EXPTIME"].data)
        assert np.array_equal(
            frames.data["FRAME"], np.arange(len(frames.data))
        )
    begin = Time(JD0 - 40 / DAY, format="jd")
    end = Time(JD0 + 200 / DAY, format="jd")
    assert abs(Time(header["DATE-BEG"]) - begin).sec < 1e-3
    assert abs(Time(header["DATE-END"]) - end).sec < 1e-3


def test_nirda_spectra(tmp_path):
    nirda = level2("NIRDA", 0, 30, 6.3)
    path = tmp_path / "level3.fits"
    nirda.to_level3().writeto(path)
    level3 = Level3HDUList(pf.open(path), warn=False)
    flux = level3["NIRDA_FLUX"].data
    trace = level3["NIRDA_TRACE"].data
    assert flux.shape == (30, NIRDA_ROWS)
    header = level3["NIRDA_FLUX"].header
    assert header["APERTURE"] == "LOBES"
    assert header["LOBEDT"] == 2.7
    assert header["LOBEMARG"] == LOBE_MARGIN
    # The lobe aperture narrows from 12.2 columns at 0.95 um to 8.4 at
    # 1.55 um, held at the band edges beyond.
    widths = trace["APWIDTH"]
    assert np.allclose(widths, lobe_widths(trace["WAVELENGTH"]))
    assert np.all(np.diff(widths) >= 0)
    assert np.isclose(widths.min(), 8.38, atol=0.01)
    assert np.isclose(widths.max(), 12.16, atol=0.01)
    assert np.array_equal(trace["ROW"], ROW0 + np.arange(NIRDA_ROWS))
    assert np.allclose(trace["WAVELENGTH"], np.linspace(1.8, 0.8, NIRDA_ROWS))
    # The trace is fitted on the rows between 0.9 and 1.6 um (8 to 35)
    # without masked pixels near it.
    fitted = slice(8, 36)
    assert np.allclose(
        trace["COLUMN"][fitted],
        COLUMN0 + trace_center_truth()[fitted],
        atol=0.005,
    )
    # The box holds all of a trace with sigma 1.2. Bad pixels and their
    # four neighbors are filled from the rows around them, which misses up
    # to 1.3% of the flux across the spectrum's features.
    extracted = np.arange(NIRDA_ROWS) != PEAK_ROW
    clean = extracted & (trace["FILLED"] == 0)
    assert np.allclose(
        flux[:, clean].mean(axis=0), row_flux_truth()[clean], rtol=3e-3
    )
    assert np.allclose(flux[:, clean], row_flux_truth()[clean], rtol=1e-2)
    assert np.allclose(
        flux[:, extracted].mean(axis=0),
        row_flux_truth()[extracted],
        rtol=2e-2,
    )
    assert 0.1 < trace["FILLED"][20] < 0.6
    assert trace["FILLED"][PEAK_ROW] > 0.6
    assert np.isnan(flux[:, PEAK_ROW]).all()
    assert trace["FILLED"][0] == 0


def test_nirda_box_aperture():
    nirda = level2("NIRDA", 0, 10, 6.3)
    lobes = nirda.extract_spectra()
    box = nirda.extract_spectra("box", BOX_WIDTH)
    assert np.all(box["aperture_width"] == BOX_WIDTH)
    # Both hold the whole sigma 1.2 trace; they differ by the noise of
    # the pixels between them.
    clean = (np.arange(NIRDA_ROWS) != PEAK_ROW) & (box["filled"] == 0)
    assert np.allclose(
        lobes["flux"][:, clean].mean(axis=0),
        box["flux"][:, clean].mean(axis=0),
        rtol=1e-3,
    )
    with pytest.raises(ValueError, match="lobe aperture"):
        nirda_spectra_hdus(box)
    with pytest.raises(ValueError, match="Unknown aperture"):
        nirda.extract_spectra("circle")
    # Without wavelengths every row gets the box width.
    assert np.all(lobe_widths(np.full(5, np.nan)) == BOX_WIDTH)


def test_visda_flux(tmp_path):
    visda = level2("VISDA", 0, 20, 10.0)
    path = tmp_path / "level3.fits"
    visda.to_level3().writeto(path)
    level3 = Level3HDUList(pf.open(path), warn=False)
    table = level3["VISDA_FLUX"]
    flux = table.data
    assert flux.columns.names == [
        "FLUX_R10",
        "FLUX_U10",
        "FLUX_R12",
        "FLUX_U12",
        "FLUX_R15",
        "FLUX_U15",
        "FLUX_A",
    ]
    assert len(flux) == 20
    assert abs(table.header["STARROW"] - ROW0 - STAR[0]) < 0.05
    assert abs(table.header["STARCOL"] - COLUMN0 - STAR[1]) < 0.05
    # Every circle holds the star and the hot pixel near it; the far hot
    # pixel is in the 12 and 15 pixel circles, and left out of R.
    assert np.allclose(flux["FLUX_R10"], STAR_FLUX + HOT_FLUX, rtol=1e-3)
    assert np.allclose(flux["FLUX_U10"], flux["FLUX_R10"], atol=5)
    for radius in (12, 15):
        assert np.allclose(
            flux[f"FLUX_U{radius}"] - flux[f"FLUX_R{radius}"],
            HOT_FLUX,
            atol=15,
        )
    # The grown scene aperture reaches 10 pixels: the star and the near hot
    # pixel.
    assert table.header["APERPIX"] == grow_mask(visda_target_pixels(), 2).sum()
    assert np.allclose(flux["FLUX_A"], STAR_FLUX + HOT_FLUX, rtol=1e-3)
    # Without field ROIs in Level 2, there are no field tables.
    assert "VISDA_FIELDS" not in level3


def test_visda_field_flux(tmp_path):
    visda = level2("VISDA", 0, 20, 10.0)
    for hdu in field_hdus(20):
        visda.append(hdu)
    path = tmp_path / "level3.fits"
    visda.to_level3().writeto(path)
    level3 = Level3HDUList(pf.open(path), warn=False)
    assert [hdu.name for hdu in level3][-5:] == [
        "VISDA_FLUX",
        "VISDA_STAMP",
        "VISDA_STAMP_QUALITY",
        "VISDA_FIELDS",
        "VISDA_FIELD_FLUX",
    ]
    fields = level3["VISDA_FIELDS"].data
    assert list(fields["ROI"]) == [3, 5]
    for index, ((row0, column0), (row, column, _)) in enumerate(
        zip(FIELD_CORNERS, FIELD_STARS)
    ):
        assert abs(fields["STARROW"][index] - row0 - row) < 0.05
        assert abs(fields["STARCOL"][index] - column0 - column) < 0.05
    assert fields["CATMAG"][0] == 11.5 and np.isnan(fields["CATMAG"][1])
    flux = level3["VISDA_FIELD_FLUX"].data
    assert flux["FLUX_U10"].shape == (20, 2)
    # Every circle holds its star; the hot pixel 11 pixels from the first
    # star is in its 12 and 15 pixel U circles and left out of R.
    stars = np.array([f for _, _, f in FIELD_STARS])
    # Pixel noise of 1 ct/s over ~350 pixels: ~20 ct/s.
    assert np.allclose(flux["FLUX_R10"], stars, atol=100)
    for radius in (12, 15):
        difference = flux[f"FLUX_U{radius}"] - flux[f"FLUX_R{radius}"]
        assert np.allclose(difference[:, 0], HOT_FLUX, atol=15)
        assert np.allclose(difference[:, 1], 0)


def test_frame_columns():
    nirda = level2("NIRDA", 0, 30, 6.3)
    visda = level2("VISDA", 0, 20, 10.0)
    for hdu in field_hdus(20):
        visda.append(hdu)
    level3 = Level3HDUList.from_level2(nirda, visda)
    frames = level3["NIRDA_FRAMES"].data
    assert frames.columns.names[3:] == [
        "QUALITY",
        "COLUMN",
        "ROWSHIFT",
        "WIDTH",
        "BACKGROUND",
        "POSX",
        "POSY",
    ]
    # The trace centroid is the flux-weighted trace column over the
    # extracted rows; its width is the trace sigma.
    weights = np.where(
        np.arange(NIRDA_ROWS) != PEAK_ROW, row_flux_truth(), 0.0
    )
    centroid = COLUMN0 + np.average(trace_center_truth(), weights=weights)
    assert np.allclose(frames["COLUMN"], centroid, atol=0.005)
    assert np.allclose(frames["WIDTH"], TRACE_SIGMA, atol=0.01)
    assert np.allclose(frames["ROWSHIFT"], 0, atol=0.01)
    assert np.allclose(
        frames["BACKGROUND"], np.median(nirda["BACKGROUND"].data, axis=1)
    )
    # Without VECTORS there is no predicted position.
    assert np.isnan(frames["POSX"]).all() and np.isnan(frames["POSY"]).all()

    frames = level3["VISDA_FRAMES"].data
    assert frames.columns.names[3:] == [
        "QUALITY",
        "ROW",
        "COLUMN",
        "WIDTH",
        "ELONG",
        "SKEW",
        "CORE3",
        "CORE5",
        "CORE8",
        "CAPTURED",
        "EDGE",
        "BACKGROUND",
        "POSX",
        "POSY",
    ]
    # The star's jitter, drawn first in `visda_hdus`.
    rng = np.random.default_rng(0)
    star_rows = ROW0 + STAR[0] + rng.normal(0, 0.05, 20)
    star_columns = COLUMN0 + STAR[1] + rng.normal(0, 0.05, 20)
    assert np.allclose(frames["ROW"], star_rows, atol=0.03)
    assert np.allclose(frames["COLUMN"], star_columns, atol=0.03)
    # Moments of the pixels above 5% of the peak (within 4.9 pixels for
    # sigma 2) give a width of 2.60 for a round Gaussian.
    assert np.allclose(frames["WIDTH"], 2.60, atol=0.03)
    assert np.allclose(frames["ELONG"], 0, atol=0.02)
    assert np.allclose(frames["SKEW"], 0, atol=0.02)
    # Whole pixels cross the 3 pixel edge as the star jitters.
    for radius in (3, 5, 8):
        core = 1 - np.exp(-0.5 * radius**2 / STAR_SIGMA**2)
        assert np.allclose(frames[f"CORE{radius}"], core, atol=0.03)
    # The 12 pixel circle holds all of the star; the ROI edge none of it.
    assert np.allclose(frames["CAPTURED"], 1, atol=0.01)
    assert np.allclose(frames["EDGE"], 0, atol=1e-3)
    assert np.allclose(frames["BACKGROUND"], visda["BACKGROUND"].data)
    assert np.isnan(frames["POSX"]).all()

    # Field stars: the same shape columns, one value per field star.
    flux = level3["VISDA_FIELD_FLUX"].data
    assert flux["WIDTH"].shape == (20, 2)
    corners = np.array(FIELD_CORNERS)
    stars = np.array(FIELD_STARS)[:, :2]
    assert np.allclose(flux["ROW"], (corners + stars)[:, 0], atol=0.02)
    assert np.allclose(flux["COLUMN"], (corners + stars)[:, 1], atol=0.02)
    assert np.allclose(flux["WIDTH"], 2.60, atol=0.03)
    assert np.allclose(flux["CORE5"], 0.956, atol=0.01)
    assert np.allclose(flux["CAPTURED"], 1, atol=0.01)


def test_frame_quality():
    # NIRDA: 6.3 s frames, so the first 20 are within 2 minutes of the
    # first. Frame 25 has a high background and frame 28 is one column
    # off.
    nirda = level2("NIRDA", 0, 30, 6.3)
    for name in ("SCIENCE", "BACKGROUND"):
        nirda[name].data[25] += 200.0
    nirda["SCIENCE"].data[28] = np.roll(nirda["SCIENCE"].data[28], 1, axis=1)
    # VISDA: frame 3 has a high background.
    visda = level2("VISDA", 0, 20, 10.0)
    for name in ("SCIENCE", "BACKGROUND"):
        visda[name].data[3] += 50.0
    level3 = Level3HDUList.from_level2(nirda, visda)

    frames = level3["NIRDA_FRAMES"]
    expected = np.where(np.arange(30) < 20, SETTLING, 0)
    expected[25] |= HIGH_BACKGROUND
    expected[28] |= POINTING
    assert list(frames.data["QUALITY"]) == list(expected)
    assert frames.header["QBIT4"] == "POINTING"
    assert frames.header["MAXBKG"] == 40.0
    assert abs(frames.data["COLUMN"][28] - frames.data["COLUMN"][27] - 1) < 0.1

    frames = level3["VISDA_FRAMES"]
    expected = np.zeros(20, int)
    expected[3] = HIGH_BACKGROUND
    assert list(frames.data["QUALITY"]) == list(expected)
    assert frames.header["QBIT8"] == "ROI_EDGE"
    assert "QBIT1" not in frames.header


def test_visda_quality():
    n_frames = 6
    photometry = dict(
        row=10.0,
        column=20.0,
        centroid_row=np.full(n_frames, 10.0),
        centroid_column=np.full(n_frames, 20.0),
        captured=np.full(n_frames, 0.99),
        edge=np.zeros(n_frames),
    )
    # Frame 1 is 1.5 pixels off; frame 2 loses 5% of its flux; frame 3 has
    # 2% of its flux on the ROI edge; frame 4 has a NaN background.
    photometry["centroid_row"][1] += 1.5
    photometry["captured"][2] = 0.94
    photometry["edge"][3] = 0.02
    background = np.array([20.0, 20.0, 20.0, 20.0, np.nan, 20.0])
    quality, cards = visda_quality(photometry, background)
    assert list(quality) == [
        0,
        POINTING,
        POINTING,
        ROI_EDGE,
        HIGH_BACKGROUND,
        0,
    ]
    assert ("MINCAPT", MIN_CAPTURED) in [card[:2] for card in cards]


def test_dispersion_shift():
    rows = np.arange(60, dtype=float)

    def spectrum(shift, tilt=0.0):
        x = np.linspace(-1, 1, len(rows))
        shape = 1 + 0.3 * np.sin((rows - shift) / 3) + 0.01 * (rows - shift)
        return 1000 * shape * (1 + tilt * x)

    shifts = np.array([0.0, 0.2, -0.3, 0.1])
    spectra = np.array([spectrum(shift) for shift in shifts])
    measured = dispersion_shift(spectra)
    assert np.allclose(
        measured - measured.mean(), shifts - shifts.mean(), atol=0.01
    )
    # A change of slope (a chromatic transit) is not a shift; NaN rows are
    # left out.
    tilted = np.array([spectrum(0.0, tilt) for tilt in (0, 0.01, -0.01, 0)])
    tilted[:, 30] = np.nan
    assert np.allclose(dispersion_shift(tilted), 0, atol=1e-3)
    assert np.isnan(dispersion_shift(np.full((3, 2), 1.0))).all()


def test_visda_stamp(tmp_path):
    visda = level2("VISDA", 0, 20, 10.0)
    path = tmp_path / "level3.fits"
    visda.to_level3().writeto(path, float_compression="float64")
    level3 = Level3HDUList(pf.open(path), warn=False)
    stamp = level3["VISDA_STAMP"]
    # 33 x 33 pixels about the pixel nearest the star (24, 26).
    row0, column0 = 24 - 16, 26 - 16
    assert stamp.data.shape == (20, 33, 33)
    assert stamp.header["STMPROW"] == ROW0 + row0
    assert stamp.header["STMPCOL"] == COLUMN0 + column0
    cube = visda["SCIENCE"].data - visda["BACKGROUND"].data[:, None, None]
    expected = cube[:, row0 : row0 + 33, column0 : column0 + 33]
    assert np.array_equal(stamp.data, expected)
    quality = level3["VISDA_STAMP_QUALITY"].data
    flagged = {
        (row - row0, column - column0) for row, column in (NEAR_HOT, FAR_HOT)
    }
    assert set(zip(*np.nonzero(quality))) == flagged


def test_float_compression(tmp_path, monkeypatch):
    level3 = level2("VISDA", 0, 5, 10.0).to_level3()
    stamp = level3["VISDA_STAMP"].data
    quality = level3["VISDA_STAMP_QUALITY"].data

    def written(name, **kwargs):
        path = tmp_path / f"{name}.fits"
        level3.writeto(path, **kwargs)
        return Level3HDUList(pf.open(path), warn=False)

    # Without the config setting, float32 stored losslessly.
    settings = pf.config["SETTINGS"]
    monkeypatch.delitem(settings, "float_compression", raising=False)
    default = written("default")
    assert default["VISDA_STAMP"].data.dtype == np.float32
    assert np.array_equal(
        default["VISDA_STAMP"].data, stamp.astype(np.float32), equal_nan=True
    )
    # Integer images are kept as they are.
    assert np.array_equal(default["VISDA_STAMP_QUALITY"].data, quality)
    # The config setting, and the argument over it.
    monkeypatch.setitem(settings, "float_compression", "float64")
    data = written("config")["VISDA_STAMP"].data
    assert data.dtype == np.float64
    assert np.array_equal(data, stamp, equal_nan=True)
    data = written("quantized", float_compression="quantized")[
        "VISDA_STAMP"
    ].data
    # Lossy, by a small fraction of the peak.
    error = np.nanmax(np.abs(data - stamp))
    assert 0 < error < 0.01 * np.nanmax(stamp)
    with pytest.raises(ValueError, match="float_compression"):
        level3.writeto(tmp_path / "bad.fits", float_compression="float16")


def test_visda_flux_without_scene_aperture():
    visda = level2("VISDA", 0, 5, 10.0)
    visda["APERTURE"].data[:] = 0
    photometry = visda.aperture_photometry()
    assert photometry["aperture_pixels"] == 0
    assert np.isnan(photometry["flux_a"]).all()


def test_incomplete_observation(tmp_path):
    path = tmp_path / "level3.fits"
    Level3HDUList.from_level2(level2("NIRDA", 0, 10, 6.3), None).writeto(path)
    level3 = Level3HDUList(pf.open(path), warn=False)
    assert level3.instruments == ["NIRDA"]
    assert not level3[0].header["HASVISDA"]
    assert "VISDA_FRAMES" not in level3
    assert len(level3["NIRDA_FRAMES"].data) == 10


def test_level3_times_files_without_timepixr():
    # Files made before TIMEPIXR hold exposure start times.
    nirda = level2("NIRDA", 0, 5, 6.0)
    nirda["TIME"].data = nirda["TIME"].data - 3.0 / DAY
    del nirda["TIME"].header["TIMEPIXR"]
    frames = Level3HDUList.from_level2(nirda)["NIRDA_FRAMES"].data
    assert np.allclose(frames["TIME"], nirda["TIME"].data + 3.0 / DAY)


def test_from_level2_needs_one_observation():
    nirda = level2("NIRDA", 0, 5, 6.0)
    with pytest.raises(ValueError, match="Two NIRDA"):
        Level3HDUList.from_level2(nirda, level2("NIRDA", 0, 5, 6.0))
    with pytest.raises(ValueError, match="different targets"):
        Level3HDUList.from_level2(nirda, level2("VISDA", 0, 5, 6.0, "B"))
    with pytest.raises(ValueError, match="No Level 2"):
        Level3HDUList.from_level2(None)
    level1 = NIRDALevel1HDUList(fits.HDUList(list(nirda)), validate=False)
    with pytest.raises(ValueError, match="Level 2 files"):
        level1.to_level3()


def database_row(filename, instrmnt, start, exptime, folder=None):
    """A Level 0 or Level 2 database row (DPC_KEYS order)."""
    values = dict(
        filename=filename,
        lvlfilename=filename.replace(".fits", "_l2.fits"),
        lvldir=folder,
        instrmnt=instrmnt,
        targ_id="A",
        targ_ra=100.0,
        targ_dec=-5.0,
        jd=JD0 + start / DAY,
        start=JD0 + start / DAY,
        exptime=exptime,
    )
    return tuple(values.get(key) for key in DPC_KEYS)


def write_table(path, rows):
    columns = ", ".join(f"{key} {kind}" for key, kind in DPC_KEYS.items())
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE IF NOT EXISTS pointings ({columns})")
        connection.executemany(
            f"INSERT INTO pointings VALUES ({', '.join('?' * len(DPC_KEYS))})",
            rows,
        )
    connection.close()


@pytest.fixture
def level3_database(tmp_path, monkeypatch):
    monkeypatch.setattr(Level0DataBase, "db_path", str(tmp_path / "level0.db"))
    monkeypatch.setattr(Level2DataBase, "db_path", str(tmp_path / "level2.db"))
    monkeypatch.setattr(Level3DataBase, "level_dir", str(tmp_path / "l3"))
    monkeypatch.setattr(Level3DataBase, "db_path", str(tmp_path / "level3.db"))
    return tmp_path


def add_level2(folder, name, instrument, start, nframes, exptime):
    """Write a Level 2 file and its Level 2 database row."""
    row = database_row(name, instrument, start, exptime, folder.as_posix())
    level2(instrument, start, nframes, exptime).writeto(folder / row[1])
    write_table(folder / "level2.db", [row])


def test_level3_database(level3_database):
    folder = level3_database
    # Observation 1: NIRDA, a shorter repeat downlink of it, and VISDA.
    # Observation 2: NIRDA, with the VISDA Level 2 file still to come.
    # Observation 3: VISDA without a Level 2 file.
    level0 = [
        database_row("n1_InfImg.fits", "NIRDA", 0, 300),
        database_row("n1b_InfImg.fits", "NIRDA", 0, 100),
        database_row("v1_VisSci.fits", "VISDA", 0, 250),
        database_row("n2_InfImg.fits", "NIRDA", 8640, 300),
        database_row("v2_VisSci.fits", "VISDA", 8640, 250),
        database_row("v3_VisSci.fits", "VISDA", 20000, 250),
    ]
    write_table(folder / "level0.db", level0)
    add_level2(folder, "n1_InfImg.fits", "NIRDA", 0, 30, 10.0)
    add_level2(folder, "n1b_InfImg.fits", "NIRDA", 0, 10, 10.0)
    add_level2(folder, "v1_VisSci.fits", "VISDA", 0, 25, 10.0)
    add_level2(folder, "n2_InfImg.fits", "NIRDA", 8640, 30, 10.0)

    with Level3DataBase() as db:
        todo = db.get_observations_to_process()
        assert db.n_files_to_process == 2
        assert list(todo.nirda_file) == ["n1_InfImg.fits", "n2_InfImg.fits"]
        assert list(todo.visda_file) == ["v1_VisSci.fits", None]
        db.crawl_and_process()
        assert db.n_files_to_process == 0
        rows = db.to_pandas().sort_values("start")
    assert list(rows.instrmnt) == ["NIRDA+VISDA", "NIRDA"]
    assert list(rows.visda_file) == ["v1_VisSci.fits", None]
    first = pf.open(f"{rows.lvldir.iloc[0]}/{rows.lvlfilename.iloc[0]}")
    assert first.instruments == ["NIRDA", "VISDA"]
    assert len(first["NIRDA_FRAMES"].data) == 30
    assert first["NIRDA_FRAMES"].header["L2FILE"] == "n1_InfImg_l2.fits"
    first.close()
    assert rows.lvlfilename.iloc[1].endswith("_A_v" + VERSION + "_l3.fits")

    # The VISDA file of observation 2 arrives: its Level 3 file is remade.
    add_level2(folder, "v2_VisSci.fits", "VISDA", 8640, 25, 10.0)
    with Level3DataBase() as db:
        assert db.n_files_to_process == 1
        db.crawl_and_process()
        assert db.n_files_to_process == 0
        rows = db.to_pandas().sort_values("start")
    assert len(rows) == 2
    assert list(rows.visda_file) == ["v1_VisSci.fits", "v2_VisSci.fits"]
    second = pf.open(f"{rows.lvldir.iloc[1]}/{rows.lvlfilename.iloc[1]}")
    assert second.instruments == ["NIRDA", "VISDA"]
    second.close()
