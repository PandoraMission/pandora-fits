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


def test_difference_sample_corrects_nonlinearity():
    # Two groups of 4 averaged reads: 1 drop after the reset, 16 between the
    # groups, so the groups sit 3.5 and 23.5 frames after the reset.
    frame = 0.237
    header = fits.Header(
        [
            ("CORSTIME", 842115335),
            ("FINETIME", 0),
            ("FRMTIME", frame * 1000),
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
        ]
    )
    beta = pf.NIRDAReference.get_nonlin_parameters()["beta"].value
    rate = np.array([[10.0, 300.0], [1000.0, 2000.0]])
    times = np.array([3.5, 23.5]) * frame
    signal = rate * times[:, None, None]
    measured = 10000 + signal - beta * signal**2
    data = np.round(np.concatenate([measured, measured])).astype(np.uint16)

    def level0():
        return NIRDALevel0HDUList(
            fits.HDUList(
                [
                    fits.PrimaryHDU(header=header.copy()),
                    fits.ImageHDU(data, name="SCIENCE"),
                ]
            ),
            validate=False,
        )

    raw = level0().difference_sample(linearize=False)
    assert raw[0].header["NLBETA"] == 0
    # Without the correction the rate is low by beta r (t1 + t2).
    expected_raw = rate * (1 - beta * rate * times.sum())
    assert np.allclose(raw["SCIENCE"].data, expected_raw, atol=0.2)

    linear = level0().difference_sample()
    assert linear[0].header["NLBETA"] == beta
    assert np.allclose(linear["SCIENCE"].data, rate, atol=0.2)
