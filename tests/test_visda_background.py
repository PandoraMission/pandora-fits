"""Synthetic VISDA background selection and producer checks."""

# Third-party
import numpy as np
import pytest
from astropy.io import fits

# First-party/Local
from pandorafits.inspect import BackgroundInspector, SNRInspector
from pandorafits.visda import VISDALevel1HDUList, _background_mask

pytestmark = [
    pytest.mark.filterwarnings("error::RuntimeWarning"),
    pytest.mark.filterwarnings("error:.*partition.*mask.*:UserWarning"),
]


def scene(data, aperture, quality=None):
    if quality is None:
        quality = np.zeros_like(aperture)
    primary = fits.PrimaryHDU()
    primary.header["PFCLASS"] = "VISDALevel1HDUList"
    science = fits.ImageHDU(data, name="SCIENCE")
    science.header["UNIT"] = "ct / s"
    hdus = fits.HDUList(
        [
            primary,
            science,
            fits.ImageHDU(aperture, name="APERTURE"),
            fits.ImageHDU(quality, name="QUALITY"),
        ]
    )
    return VISDALevel1HDUList(hdus, validate=False, warn=False)


@pytest.mark.parametrize("negative", [0, 4])
def test_issue_25(negative):
    y, x = np.indices((75, 75)) - 37
    source = x**2 + y**2 <= 13**2
    sky = 20.0 + 0.1 * x + 0.05 * y
    image = sky + 100 * source
    image[10, 10 : 10 + negative] -= 30
    data = np.stack([image] * 3)
    hdus = scene(data, 2 * source)

    # The linear slope sets the median gradient even at the perturbed sites.
    center = np.median(image[~source])
    scale = 1.486 * np.sqrt(2) * np.hypot(0.1, 0.05)
    expected = ~source & (image < center + 5 * scale)
    assert np.median(sky) == 20
    assert expected.sum() == 3190
    actual = _background_mask(image, hdus.aperture, hdus.bkg_aperture)
    np.testing.assert_array_equal(actual, expected)
    series = np.median(data[:, expected], axis=1)
    np.testing.assert_allclose(series, [18.4] * 3)
    np.testing.assert_allclose(hdus.get_bkg(), series)


@pytest.mark.parametrize("width, offset", [(50, 0), (51, 6)])
def test_gradient_and_additive_shift(width, offset):
    y, x = np.indices((width, width))
    source = (x - width // 2 - offset) ** 2 + (y - width // 2) ** 2 <= 5**2
    aperture = 2 * source
    aperture[0, :5] = [1, 3, 4, 6, 7]
    quality = np.zeros_like(aperture)
    quality[1:4, :10] = 1
    image = x + 0.5 * y + 100.0 * source
    data = image + np.array([-2, 0, 3])[:, None, None]
    hdus = scene(data, aperture, quality)

    # Bit 2 without bit 4 defines the source. All flags veto final selection.
    source[0, 1] = True
    eligible = (aperture == 0) & (quality == 0)
    np.testing.assert_array_equal(hdus.aperture, source)
    np.testing.assert_array_equal(hdus.bkg_aperture, eligible)
    threshold = np.median(image[~source]) + 5 * 1.486 * np.sqrt(2.5)
    expected = eligible & (image < threshold)
    series = np.median(data[:, expected], axis=1)
    for shift in (0, -100):
        shifted = scene(data + shift, aperture, quality)
        before = [h.data.copy() for h in shifted[1:]]
        mask = _background_mask(
            image + shift, shifted.aperture, shifted.bkg_aperture
        )
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(shifted.get_bkg(), series + shift)
        for h, original in zip(shifted[1:], before):
            np.testing.assert_array_equal(h.data, original)


def test_constant_sky_and_missing_samples():
    aperture = np.zeros((9, 9), dtype=int)
    aperture[3:6, 3:6] = 2
    data = np.empty((6, 9, 9))
    data[:] = np.array([-5, 0, 0, 0, 9, 12])[:, None, None]
    data[:, aperture == 2] += 100
    data[:, 0, 0] = np.nan
    data[0, 0, 1] = np.inf
    data[0, 0, 2] = -np.inf
    data[0, 0, 3] = np.nan
    data[-1, aperture == 0] = np.nan
    data[-1, 0, 1] = np.inf
    np.testing.assert_array_equal(
        scene(data, aperture).get_bkg(), [-5, 0, 0, 0, 9, np.nan]
    )


@pytest.mark.parametrize(
    "case", ["source", "quality", "missing", "isolated", "step"]
)
def test_unsupported_sky(case):
    aperture = np.zeros((9, 9), dtype=int)
    quality = np.zeros_like(aperture)
    data = np.ones((3, 9, 9))
    if case == "source":
        aperture[:] = 2
    elif case == "quality":
        quality[:] = 1
    elif case == "missing":
        data[:] = np.nan
    elif case == "isolated":
        data[:] = np.nan
        data[:, 4, 4] = 1
    elif case == "step":
        # The median gradient vanishes despite a nonconstant field.
        data[:, :, :4] = 2
    result = scene(data, aperture, quality).get_bkg()
    np.testing.assert_array_equal(result, [np.nan] * 3)


@pytest.mark.parametrize("missing", ["none", "one", "all"])
def test_background_roundtrip(tmp_path, missing):
    aperture = np.zeros((10, 10), dtype=int)
    aperture[4:6, 4:6] = 2
    sky = np.array([3.0, -2.0, 0.0, 5.0, 1.0])
    if missing == "one":
        sky[2] = np.nan
    if missing == "all":
        sky[:] = np.nan
    data = sky[:, None, None] + 50 * aperture
    hdus = scene(data, aperture)
    time = 2460000.0 + np.arange(len(sky)) / 86400
    hdus.append(fits.ImageHDU(time, name="TIME"))
    dt = fits.ImageHDU(np.ones(len(sky)), name="EXPTIME")
    dt.header["UNIT"] = "second"
    hdus.append(dt)
    fields = ["target_sep", "avg_ra", "avg_dec", "err_ra", "err_dec"]
    vectors = np.zeros(len(sky), dtype=[(f, float) for f in fields])
    hdus.append(fits.BinTableHDU(vectors, name="VECTORS"))
    hdus._append_background()
    BackgroundInspector(hdus).score()
    SNRInspector(hdus).score()
    np.testing.assert_array_equal(hdus["BACKGROUND"].data, sky)
    path = tmp_path / "synthetic.fits"
    hdus.writeto(path)
    with fits.open(path) as saved:
        bkg = saved["BACKGROUND"]
        assert bkg.header["UNIT"] == "ct / s"
        assert bkg.data.shape == time.shape
        np.testing.assert_array_equal(saved["TIME"].data, time)
        # Allow half a quantization step on the compressed sky tile.
        step = bkg.compressed_data["ZSCALE"].max()
        np.testing.assert_allclose(bkg.data, sky, atol=step / 2 + 1e-10)
        header = saved[0].header
        for p in (10, 50, 90):
            value = header[f"BKG{p}"]
            if missing == "all":
                assert value is None
            else:
                assert value == pytest.approx(np.nanpercentile(sky, p))
        if missing != "none":
            for key in ("LC_MED", "LC_MAD", "MAX_PIX"):
                assert header[key] is None
        else:
            assert header["LC_MED"] == 400
