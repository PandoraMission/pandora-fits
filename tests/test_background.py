# Third-party
import numpy as np
from astropy.io import fits

# First-party/Local
from pandorafits.background import (
    MIN_GAIN,
    nirda_sky_correction,
    nirda_sky_model,
)
from pandorafits.nirda import NIRDALevel1HDUList

N_ROWS, N_COLUMNS, CENTER = 120, 80, 40


def scene(sky, seed=0, star=2000.0, wing=20.0):
    """Median image of a trace at CENTER on `sky` (rows, columns), with
    pixel noise and PSF wings beyond the 7-column aperture; the aperture
    (sources) and the candidate sky pixels."""
    rng = np.random.default_rng(seed)
    columns = np.arange(N_COLUMNS)
    offset = np.abs(columns - CENTER)
    trace = star * np.exp(-0.5 * (offset / 1.5) ** 2)
    trace += wing * np.exp(-offset / 3.0)
    image = sky + trace[None, :] + rng.normal(0, 3, (N_ROWS, N_COLUMNS))
    sources = np.zeros((N_ROWS, N_COLUMNS), bool)
    sources[:, CENTER - 3 : CENTER + 4] = True
    candidates = ~sources
    candidates[:, :2] = candidates[:, -2:] = False
    return image, sources, candidates


def row_median(image, candidates):
    return np.nanmedian(np.where(candidates, image, np.nan), axis=1)


def test_flat_sky_is_degree_zero():
    sky = np.full((N_ROWS, N_COLUMNS), 100.0)
    image, sources, candidates = scene(sky)
    model, usable, info = nirda_sky_model(image, candidates, sources, CENTER)
    assert info["degree"] == 0
    # The wings are left out of the fit: the model is the sky.
    under = model[:, CENTER - 3 : CENTER + 4]
    assert abs(np.mean(under) - 100) < 0.3
    assert not usable[:, CENTER - 6 : CENTER + 7].any()


def test_flat_sky_has_no_correction():
    # A file-by-file correction on a flat sky would only add jumps between
    # files: below MIN_GAIN the correction is zero.
    sky = np.full((N_ROWS, N_COLUMNS), 100.0)
    image, sources, candidates = scene(sky, seed=1)
    correction, info = nirda_sky_correction(
        image, candidates, candidates, sources, CENTER
    )
    assert info["gain"] < MIN_GAIN
    assert info["degree"] == 0
    assert not correction.any()


def test_gradient_under_the_trace():
    # A halo rising to the left, as Saturn's around Titan: the row median
    # is above the sky under the trace, and the correction removes the
    # difference.
    columns = np.arange(N_COLUMNS)
    halo = 150 + 300 * np.exp(-columns / 20.0)
    sky = np.broadcast_to(halo, (N_ROWS, N_COLUMNS))
    image, sources, candidates = scene(sky)
    correction, info = nirda_sky_correction(
        image, candidates, candidates, sources, CENTER
    )
    assert info["degree"] >= 2
    sky_model = row_median(image, candidates)[:, None] + correction
    error = (
        sky_model[:, CENTER - 3 : CENTER + 4] - sky[:, CENTER - 3 : CENTER + 4]
    )
    flat_error = (
        row_median(image, candidates)[:, None]
        - sky[:, CENTER - 3 : CENTER + 4]
    )
    assert np.mean(np.abs(flat_error)) > 5
    assert abs(np.mean(error)) < 1


def test_unmodeled_source_is_clipped():
    sky = np.full((N_ROWS, N_COLUMNS), 100.0)
    image, sources, candidates = scene(sky)
    # A star missing from the catalog, 15 columns from the trace.
    columns = np.arange(N_COLUMNS)
    image += 300 * np.exp(-0.5 * ((columns - 55) / 1.0) ** 2)[None, :]
    model, usable, info = nirda_sky_model(image, candidates, sources, CENTER)
    assert info["clipped"] > 0
    assert not usable[:, 54:57].any()
    assert abs(np.mean(model[:, CENTER - 3 : CENTER + 4]) - 100) < 0.5


def test_background_shape_and_sky_model():
    n_frames = 5
    columns = np.arange(N_COLUMNS)
    halo = 150 + 300 * np.exp(-columns / 20.0)
    image, sources, _ = scene(np.broadcast_to(halo, (N_ROWS, N_COLUMNS)))
    level = np.arange(n_frames, dtype=float)[:, None, None]
    science = image[None] + level
    hdulist = NIRDALevel1HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(science, name="SCIENCE"),
                fits.ImageHDU(
                    np.zeros((N_ROWS, N_COLUMNS), np.int16), name="QUALITY"
                ),
                fits.ImageHDU(sources.astype(np.int16) * 2, name="APERTURE"),
            ]
        ),
        validate=False,
    )
    hdulist["SCIENCE"].header["UNIT"] = "ct / s"
    hdulist._append_background()
    assert hdulist["BACKGROUND"].data.shape == (n_frames, N_ROWS)
    assert hdulist["BACKGROUND_SHAPE"].data.shape == (N_ROWS, N_COLUMNS)
    assert hdulist["BACKGROUND_SHAPE"].header["BKGDEG"] >= 2
    sky = hdulist.sky_model()
    assert sky.shape == science.shape
    # The sky follows each frame's level; under the trace it is the halo.
    under = sky[:, :, CENTER - 3 : CENTER + 4] - level
    assert abs(np.mean(under) - np.mean(halo[CENTER - 3 : CENTER + 4])) < 1
