# Third-party
import numpy as np
import pytest

# First-party/Local
import pandorafits as pf
from pandorafits import TESTDIR
from pandorafits.visda import cutout, detect_star, sky_background

# A real VisSci file cut to 2 frames: 9 ROIs of 50 x 50 pixels, the target
# in ROI 0 and a catalog star in each of the others.
TINY_VISSCI = TESTDIR + "testdata/tiny_vissci.fits"


@pytest.fixture(scope="module")
def tiny_level1():
    return pf.open(TINY_VISSCI).to_level1()


def test_field_hdus_calibrate_like_the_target(tiny_level1):
    science, quality, background, table = tiny_level1.field_hdus(0)
    assert science.name == "FIELD_SCIENCE"
    assert science.data.shape == (8, 2, 50, 50)
    assert quality.data.shape == (8, 50, 50)
    assert background.data.shape == (8, 2)
    assert list(table.data["ROI"]) == list(range(1, 9))
    assert table.header["TARGROI"] == 0
    # The target's own Level 2 steps on one field ROI give the same rates.
    roi = tiny_level1.split(3)
    roi._subtract_bias()
    rate = roi["SCIENCE"].data / tiny_level1.exptime.value[:, None, None]
    assert np.allclose(science.data[2], rate)
    # Every field star is detected well inside its ROI and matches an
    # onboard catalog star.
    assert (table.data["DETSIG"] > 10).all()
    assert (table.data["EDGEDIST"] > 15).all()
    assert (table.data["CATDIST"] < 5).all()
    assert np.isfinite(table.data["CATMAG"]).all()
    corner = np.column_stack([table.data["ROISTRTY"], table.data["ROISTRTX"]])
    assert [tuple(c) for c in corner] == tiny_level1.ROI_corners[1:]


def test_field_hdus_without_catalog_match():
    level1 = pf.open(TINY_VISSCI).to_level1()
    level1["STAR_TABLE"].data["CatalogStar"] = 0
    table = level1.field_hdus(0)[3].data
    assert np.isnan(table["CATRA"]).all() and np.isnan(table["CATDIST"]).all()


def test_detect_star():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1.0, (50, 50))
    assert detect_star(noise) is None
    rows, columns = np.mgrid[:50, :50]
    star = 500 * np.exp(-0.5 * ((rows - 30.2) ** 2 + (columns - 12.7) ** 2))
    row, column, significance = detect_star(noise + star)
    assert abs(row - 30.2) < 0.1 and abs(column - 12.7) < 0.1
    assert significance > 10


def test_sky_background():
    rng = np.random.default_rng(2)
    sky = np.array([40.0, 42.0, 45.0])
    rows, columns = np.mgrid[:50, :50]
    star = 1e4 * np.exp(-0.5 * ((rows - 25) ** 2 + (columns - 25) ** 2) / 4)
    cube = sky[:, None, None] + star + rng.normal(0, 0.5, (3, 50, 50))
    # A second source and a flagged hot pixel stay out of the sky.
    cube[:, 5:8, 40:43] += 300
    bad = np.zeros((50, 50), bool)
    bad[45, 5] = True
    cube[:, 45, 5] += 1e4
    assert np.allclose(sky_background(cube, bad, 25, 25), sky, atol=0.05)


def test_cutout_beyond_the_edge():
    image = np.arange(100.0).reshape(1, 10, 10)
    stamp, corner = cutout(image, 1.4, 8.6, 2, np.nan)
    assert corner == (-1, 7)
    assert stamp.shape == (1, 5, 5)
    # Row -1 and columns 10 and 11 are beyond the image.
    assert np.isnan(stamp[0, 0]).all() and np.isnan(stamp[0, :, 3:]).all()
    assert np.array_equal(stamp[0, 1:, :3], image[0, :4, 7:])
