# Third-party
import numpy as np
from astropy.io import fits

# First-party/Local
from pandorafits.inspect import (
    BackgroundInspector,
    SNRInspector,
    cadence_durations,
    time_within_fraction,
)
from pandorafits.nirda import NIRDALevel1HDUList

# One minute cadence, 10 cadences, 10 minute file
JD = 2460000 + np.arange(10) / (24 * 60)


def test_time_within_fraction_all_and_none():
    distance = np.full(10, 5.0)
    assert np.isclose(time_within_fraction(JD, distance, 10, 10), 1)
    assert np.isclose(time_within_fraction(JD, distance, 2, 10), 0)


def test_time_within_fraction_partial_and_nan():
    distance = np.full(10, 5.0)
    distance[:3] = 25
    distance[3:5] = np.nan
    assert np.isclose(time_within_fraction(JD, distance, 10, 10), 0.5)
    assert np.isclose(time_within_fraction(JD, distance, 30, 10), 0.8)


def test_time_within_fraction_gap():
    # Drop cadences 4-7; the gap counts against the fraction.
    keep = np.r_[0:4, 8:10]
    distance = np.full(len(keep), 5.0)
    assert np.isclose(time_within_fraction(JD[keep], distance, 10, 10), 0.6)


def test_time_within_fraction_edge_cases():
    assert time_within_fraction(JD[:0], np.array([]), 10, 10) == 0
    assert time_within_fraction(JD, np.full(10, 5.0), 10, 0) == 0
    assert np.isclose(time_within_fraction(JD[:1], np.array([5.0]), 10, 1), 1)


def test_time_within_fraction_three_groups():
    # Three groups: two differences per integration, 20 and 26 frames
    # apart. Every cadence counts in full; a single typical spacing would
    # cap the longer ones.
    spacing = np.tile([20.0, 26.0], 10) * 0.237 / 60
    jd = 2460000 + np.r_[0, np.cumsum(spacing)[:-1]] / (24 * 60)
    integration = np.repeat(np.arange(10), 2)
    total = spacing.sum()
    durations = cadence_durations(jd, integration)
    assert np.allclose(durations, spacing)
    distance = np.full(20, 5.0)
    assert np.isclose(
        time_within_fraction(jd, distance, 10, total, integration), 1
    )
    assert time_within_fraction(jd, distance, 10, total) < 0.95
    # A dropped integration counts against the fraction.
    keep = np.r_[0:8, 10:20]
    assert np.isclose(
        time_within_fraction(
            jd[keep], distance[keep], 10, total, integration[keep]
        ),
        0.9,
    )


def make_nirda_hdulist(target_pixels, frames_per_integration=1):
    """Synthetic NIRDA file with 100 one-minute cadences on target and a
    target aperture of `target_pixels` pixels of 10 ct/s above the sky.
    With more than 2 groups an integration holds several frames."""
    nframes, shape = 100, (6, 8)
    aperture = np.zeros(shape, np.int16)
    aperture.flat[:target_pixels] = 2
    science = np.full((nframes, *shape), 5.0) + 10.0 * (aperture == 2)
    vectors = fits.BinTableHDU.from_columns(
        [
            fits.Column(name, "D", array=np.full(nframes, value))
            for name, value in [
                ("target_sep", 0.0),
                ("avg_ra", 10.0),
                ("avg_dec", 20.0),
                ("err_ra", 1 / 3600),
                ("err_dec", 0.0),
            ]
        ],
        name="VECTORS",
    )
    header = fits.Header([("PFCLASS", "NIRDALevel1HDUList")])
    return NIRDALevel1HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(header=header),
                fits.ImageHDU(science, name="SCIENCE"),
                fits.ImageHDU(
                    np.full((nframes, shape[0]), 5.0), name="BACKGROUND"
                ),
                fits.ImageHDU(
                    np.arange(nframes) // frames_per_integration,
                    name="INTEGRATION",
                ),
                fits.ImageHDU(
                    JD[0] + np.arange(nframes) / (24 * 60), name="TIME"
                ),
                fits.ImageHDU(
                    np.full(nframes, 4.74),
                    header=fits.Header([("UNIT", "second")]),
                    name="EXPTIME",
                ),
                vectors,
                fits.ImageHDU(aperture, name="APERTURE"),
                fits.ImageHDU(np.zeros(shape, np.int16), name="QUALITY"),
            ]
        ),
        validate=False,
    )


def test_snr_inspector_with_target_aperture():
    cards = {
        c.keyword: c.value
        for c in SNRInspector(make_nirda_hdulist(4)).calculate()
    }
    assert np.isclose(cards["LC_MED"], 40)
    assert np.isclose(cards["MAX_PIX"], 10)
    # 1 arcsecond of RA at Dec 20 deg is cos(20 deg) arcsecond on the sky.
    assert np.isclose(cards["PRECSN"], np.cos(np.radians(20)))


def test_snr_inspector_with_empty_target_aperture():
    cards = {
        c.keyword: c.value
        for c in SNRInspector(make_nirda_hdulist(0)).calculate()
    }
    assert cards["LC_MED"] == 0
    assert cards["MAX_PIX"] == 0
    # Pointing precision does not depend on the aperture.
    assert np.isclose(cards["PRECSN"], np.cos(np.radians(20)))


def test_snr_inspector_with_three_groups():
    # Two differences per integration: the light curve has one value per
    # frame, as the cadence mask.
    cards = {
        c.keyword: c.value
        for c in SNRInspector(make_nirda_hdulist(4, 2)).calculate()
    }
    assert np.isclose(cards["LC_MED"], 40)
    assert np.isclose(cards["MAX_PIX"], 10)


def test_inspectors_write_no_nan():
    # No finite flux: the flux scores are 0 and every card is finite.
    hdulist = make_nirda_hdulist(4)
    hdulist["SCIENCE"].data[:] = np.nan
    hdulist["VECTORS"].data["err_ra"] = np.nan
    cards = {c.keyword: c.value for c in SNRInspector(hdulist).calculate()}
    assert cards["LC_MED"] == 0
    assert cards["LC_MAD"] == 0
    assert cards["MAX_PIX"] == 0
    assert cards["PRECSN"] == 0
    SNRInspector(hdulist).score()
    assert hdulist[0].header["LC_MED"] == 0
    # A NaN background leaves its cards out.
    hdulist["BACKGROUND"].data[:] = np.nan
    BackgroundInspector(hdulist).score()
    assert "BKG50" not in hdulist[0].header
    inspector = BackgroundInspector(hdulist)
    assert inspector.card("BKG50", np.nan, "") is None
    assert inspector.card("BKG50", np.float32(np.inf), "") is None
    assert inspector.card("BKG50", 1.5, "").value == 1.5
