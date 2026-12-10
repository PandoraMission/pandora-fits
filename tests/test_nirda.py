# Third-party
import numpy as np
import pytest
from astropy.io import fits

# First-party/Local
import pandorafits as pf
from pandorafits.nirda import (
    NIRDALevel0HDUList,
    NIRDALevel1HDUList,
    get_nirda_acqd_ints,
    get_nirda_acquired_duration,
    quality_mask,
)


def test_level1_keeps_raw_counts(tmp_path):
    # Level 1 SCIENCE holds the Level 0 counts exactly: integers compress
    # losslessly, while a float CompImageHDU is quantized.
    level0 = NIRDALevel0HDUList()
    rng = np.random.default_rng(1)
    shape = level0["SCIENCE"].data.shape
    counts = rng.integers(18000, 60000, size=shape).astype(np.uint16)
    level0["SCIENCE"].data = counts
    level0.to_level1().writeto(tmp_path / "level1.fits")
    level1 = pf.open(tmp_path / "level1.fits")
    assert level1["SCIENCE"].data.dtype == np.uint16
    assert np.array_equal(level1["SCIENCE"].data.reshape(shape), counts)


def test_nirda_aperture_masks_pixels_not_rows():
    aperture_bits = np.zeros((6, 8), np.int16)
    aperture_bits[1:5, 2:6] = 2
    # A contaminating trace across two target pixels and one sky pixel.
    aperture_bits[2, 3:5] |= 4
    aperture_bits[2, 7] = 4
    quality = np.zeros((6, 8), np.int16)
    quality[3, 4] = 1
    quality[0, 0] = 1
    hdulist = NIRDALevel1HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(aperture_bits, name="APERTURE"),
                fits.ImageHDU(quality, name="QUALITY"),
            ]
        ),
        validate=False,
    )
    expected = (aperture_bits & 2) == 2
    expected[3, 4] = False
    assert np.array_equal(hdulist.aperture, expected)
    # Every target row is kept, including the contaminated and flagged ones.
    assert np.array_equal(hdulist.aperture.any(axis=1), expected.any(axis=1))


def nirda_header(integrations, frmsacq, groups_averaged=1):
    return fits.Header(
        [
            ("INTEGRTS", integrations),
            ("GRPS", 2),
            ("READS", 4),
            ("GRPSAVGD", groups_averaged),
            ("FRMSEXP", integrations * 8),
            ("FRMSACQ", frmsacq),
        ]
    )


@pytest.mark.parametrize(
    "integrations, frmsacq, nframes, groups_averaged, expected",
    [
        # Complete file.
        (10, 80, 20, 1, 10),
        (10, 80, 80, 0, 10),
        # Truncated after 5 complete integrations (40 reads); the old code
        # kept 3.
        (10, 40, 10, 1, 5),
        (10, 43, 11, 1, 5),
        (10, 43, 43, 0, 5),
        # FRMSACQ claims 246 integrations but the data hold 491 averaged
        # groups (245 integrations), as in real files.
        (349, 1971, 491, 1, 245),
        # Without the data length only FRMSACQ is used.
        (349, 1971, None, 1, 246),
    ],
)
def test_nirda_complete_integrations(
    integrations, frmsacq, nframes, groups_averaged, expected
):
    header = nirda_header(integrations, frmsacq, groups_averaged)
    assert get_nirda_acqd_ints(header, nframes) == expected


FRAME_SECONDS = 0.237


def flight_level0(data, column=1737, row=959):
    """Level 0 with the flight readout of two integrations: two groups of 4
    averaged reads, 1 drop after the reset and 16 between the groups, so
    the groups sit 3.5 and 23.5 frames after the reset."""
    header = fits.Header(
        [
            ("CORSTIME", 842115335),
            ("FINETIME", 0),
            ("FRMTIME", FRAME_SECONDS * 1000),
            ("EXPOSRES", 1),
            ("INTEGRTS", 2),
            ("GRPS", 2),
            ("READS", 4),
            ("GRPSAVGD", 1),
            ("RESETS1", 253),
            ("RESETS2", 1),
            ("DROPS1", 1),
            ("DROPS2", 16),
            ("DROPS3", 0),
            ("FRMSEXP", 16),
            ("FRMSACQ", 16),
            ("ROISTRTX", column),
            ("ROISTRTY", row),
            ("ROISIZEX", data.shape[-1]),
            ("ROISIZEY", data.shape[-2]),
        ]
    )
    return NIRDALevel0HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(header=header),
                fits.ImageHDU(data, name="SCIENCE"),
            ]
        ),
        validate=False,
    )


def ramp_groups(rate, beta=0.0):
    """Two integrations of the two group means of a constant ``rate``."""
    times = np.array([3.5, 23.5]) * FRAME_SECONDS
    signal = rate * times[:, None, None]
    measured = 10000 + signal - beta * signal**2
    return np.round(np.concatenate([measured, measured])).astype(np.uint16)


def test_acquired_duration_counts_complete_integrations():
    header = flight_level0(np.zeros((4, 2, 2), np.uint16))[0].header
    # Each integration: a reset (253 frames for the first, then 1), 1
    # drop, 4 reads, 16 drops and 4 reads.
    end_of_reads = np.array([0, 278, 304]) * FRAME_SECONDS
    assert get_nirda_acquired_duration(header) == pytest.approx(
        end_of_reads[2]
    )
    # Truncated to one complete integration (3 averaged groups).
    assert get_nirda_acquired_duration(header, 3) == pytest.approx(
        end_of_reads[1]
    )
    assert get_nirda_acquired_duration(header, 1) == 0


def test_difference_sample_corrects_nonlinearity():
    beta = pf.NIRDAReference.get_nonlin_parameters()["beta"].value
    rate = np.array([[10.0, 300.0], [1000.0, 2000.0]])
    data = ramp_groups(rate, beta)

    raw = flight_level0(data).difference_sample(linearize=False)
    assert raw[0].header["NLBETA"] == 0
    # Without the correction the rate is low by beta r (t1 + t2).
    time_sum = 27 * FRAME_SECONDS
    expected_raw = rate * (1 - beta * rate * time_sum)
    assert np.allclose(raw["SCIENCE"].data, expected_raw, atol=0.2)

    linear = flight_level0(data).difference_sample()
    assert linear[0].header["NLBETA"] == beta
    assert np.allclose(linear["SCIENCE"].data, rate, atol=0.2)


def test_difference_sample_averages_all_reads():
    # The same two integrations saved with every read (GRPSAVGD = 0): reads
    # 2-5 and 22-25 frames after the reset.
    rate = np.array([[10.0, 300.0], [1000.0, 2000.0]])
    read_times = np.r_[2:6, 22:26] * FRAME_SECONDS
    reads = 10000 + rate * read_times[:, None, None]
    data = np.round(np.concatenate([reads, reads])).astype(np.uint16)
    level0 = flight_level0(data)
    level0[0].header["GRPSAVGD"] = 0
    averaged = level0.difference_sample(linearize=False)
    reference = flight_level0(ramp_groups(rate)).difference_sample(
        linearize=False
    )
    # One rate per integration, as for the onboard average.
    assert averaged["SCIENCE"].data.shape == (2, 2, 2)
    assert np.allclose(averaged["SCIENCE"].data, rate, atol=0.2)
    assert np.allclose(averaged["TIME"].data, reference["TIME"].data)
    assert np.allclose(averaged["EXPTIME"].data, reference["EXPTIME"].data)

    level0 = flight_level0(data)
    level0[0].header["GRPSAVGD"] = 0
    every = level0.difference_sample(linearize=False, average_reads=False)
    # Three one-frame differences per group; rounding the counts costs up
    # to 1 / 0.237 ct/s.
    assert every["SCIENCE"].data.shape == (12, 2, 2)
    assert np.allclose(every["SCIENCE"].data, rate, atol=4.3)


def test_quality_mask_grows_bad_pixels_once():
    # A BAD pixel (1) with its NEIGHBOR bits (2) set by pandoraref: the mask
    # is the pixel and its 4 neighbors, not a second ring.
    quality = np.zeros((9, 9), np.uint16)
    quality[4, 4] = 1
    for row, column in ((3, 4), (5, 4), (4, 3), (4, 5)):
        quality[row, column] = 2
    expected = quality != 0
    assert np.array_equal(quality_mask(quality), expected)
    # Without NEIGHBOR bits (older maps) the BAD pixel is still grown.
    quality[quality == 2] = 0
    assert np.array_equal(quality_mask(quality), expected)
    # Other bits (here 4) are grown as well.
    quality[4, 4] = 4
    assert np.array_equal(quality_mask(quality), expected)


def test_divide_flat_uses_the_window_flat():
    rate = np.full((3, 4), 1000.0)
    column, row = 1760, 1000
    hdulist = flight_level0(ramp_groups(rate), column, row)
    hdulist = hdulist.difference_sample(linearize=False)
    hdulist._divide_flat()
    flat = pf.NIRDAReference.get_flat()[row : row + 3, column : column + 4]
    assert not np.allclose(flat, 1)
    assert np.allclose(hdulist["SCIENCE"].data, rate / flat, rtol=1e-3)
    assert "Applied flat." in hdulist[0].header["COMMENT"]


def test_replace_temporal_outliers():
    # As many frames as a typical file, so the per-pixel scale is good.
    rng = np.random.default_rng(3)
    n_frames, n_rows, n_columns = 400, 3, 5
    background = np.full((n_frames, n_rows), 100.0)
    # A frame-wide jump in the background is not an outlier.
    background[20] += 500
    science = rng.normal(0, 2, (n_frames, n_rows, n_columns))
    science += 1000 + background[:, :, None]
    science[10, 1, 2] += 400
    spike = np.zeros(science.shape, bool)
    spike[10, 1, 2] = True
    hdulist = NIRDALevel1HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(science.copy(), name="SCIENCE"),
                fits.ImageHDU(background, name="BACKGROUND"),
            ]
        ),
        validate=False,
    )
    hdulist._replace_temporal_outliers()
    cleaned = hdulist["SCIENCE"].data
    assert hdulist[0].header["NOUTLIER"] == 1
    assert abs(cleaned[10, 1, 2] - 1100) < 10
    assert np.array_equal(cleaned[~spike], science[~spike])
    # A second call changes nothing.
    hdulist._replace_temporal_outliers()
    assert hdulist[0].header["NOUTLIER"] == 1
