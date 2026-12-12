# Third-party
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

# First-party/Local
import pandorafits as pf
from pandorafits import nirda as nirda_module
from pandorafits.nirda import (
    NIRDALevel0HDUList,
    NIRDALevel1HDUList,
    get_nirda_acqd_ints,
    get_nirda_acquired_duration,
    RECOVERED_CORNER_COMMENT,
    quality_mask,
    recovered_window_corner,
)
from pandorafits.utils import convert_time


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


def neighbor_rows(start, entries, size=(1, 1)):
    """Level 0 database rows of a window `size`: (days from `start`,
    targ_id, corner)."""
    return pd.DataFrame(
        [
            dict(
                jd=start + days,
                instrmnt="NIRDA",
                targ_id=target,
                roisizex=size[0],
                roisizey=size[1],
                roistrtx=corner[0],
                roistrty=corner[1],
            )
            for days, target, corner in entries
        ]
    )


def test_window_without_corner_is_refused(monkeypatch):
    # All-reads files of March to June 2026 record a (0, 0) corner; with
    # no neighboring file of the same window size it stays unknown.
    monkeypatch.setattr(
        nirda_module, "recovered_window_corner", lambda hdr: None
    )
    data = ramp_groups(100.0)
    with pytest.raises(ValueError, match="corner missing"):
        flight_level0(data, column=0, row=0).fix()
    # Windows anywhere else are kept, the March and April ones included.
    for column, row in [(1968, 824), (1855, 1107), (1737, 907)]:
        assert flight_level0(data, column=column, row=row).fix().fixed


def test_window_corner_from_neighbors(monkeypatch):
    data = ramp_groups(100.0)
    header = flight_level0(data, column=0, row=0)[0].header
    header["TARG_ID"] = "WASP-178b"
    start = convert_time(header["CORSTIME"], header["FINETIME"]).jd
    window = (1737, 962)
    # The same corner before and after (other targets, days apart).
    rows = neighbor_rows(
        start, [(-8.0, "TOI-3235b", window), (2.0, "WASP-80b", window)]
    )
    assert recovered_window_corner(header, rows) == window
    # The file after is more than RECOVER_CORNER_DAYS away: one side only,
    # of another target.
    rows = neighbor_rows(
        start, [(-8.0, "TOI-3235b", window), (15.0, "WASP-80b", window)]
    )
    assert recovered_window_corner(header, rows) is None
    # Different corners before and after: unknown.
    rows = neighbor_rows(start, [(-1.0, "A", (1737, 907)), (1.0, "B", window)])
    assert recovered_window_corner(header, rows) is None
    # One side only: the same target within 3 hours.
    rows = neighbor_rows(start, [(-0.05, "WASP-178b", window)])
    assert recovered_window_corner(header, rows) == window
    rows = neighbor_rows(start, [(-0.05, "TOI-3235b", window)])
    assert recovered_window_corner(header, rows) is None
    rows = neighbor_rows(start, [(-1.0, "WASP-178b", window)])
    assert recovered_window_corner(header, rows) is None
    # Other window sizes and (0, 0) corners do not count.
    rows = neighbor_rows(
        start, [(-1.0, "A", (0, 0)), (1.0, "B", window)]
    ).assign(roisizey=[1, 3])
    assert recovered_window_corner(header, rows) is None
    # fix() applies it and marks the header.
    monkeypatch.setattr(
        nirda_module, "recovered_window_corner", lambda hdr: window
    )
    fixed = flight_level0(data, column=0, row=0).fix()
    assert (fixed[0].header["ROISTRTX"], fixed[0].header["ROISTRTY"]) == (
        window
    )
    assert RECOVERED_CORNER_COMMENT in fixed[0].header["COMMENT"]


@pytest.mark.parametrize(
    "column, row, posx, posy, inside",
    [
        # The science window and the April 13-15 2026 window.
        (1737, 959, 1776.0, 1086.5, True),
        (1737, 907, 1776.0, 1086.6, True),
        # March 2026: the target sat near column 2007.
        (1968, 824, 2007.5, 1033.0, True),
        # April 6-10 2026: the target is 79 columns left of the window.
        (1855, 1107, 1776.0, 1086.4, False),
        # A window far below the whole trace.
        (1737, 1300, 1776.0, 1086.5, False),
    ],
)
def test_target_must_be_in_window(column, row, posx, posy, inside):
    hdulist = NIRDALevel1HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(
                    header=fits.Header(
                        [("ROISTRTX", column), ("ROISTRTY", row)]
                    )
                ),
                fits.ImageHDU(np.zeros((2, 400, 80)), name="SCIENCE"),
                fits.BinTableHDU.from_columns(
                    [
                        fits.Column("posx", "D", array=np.full(3, posx)),
                        fits.Column("posy", "D", array=np.full(3, posy)),
                    ],
                    name="VECTORS",
                ),
            ]
        ),
        validate=False,
    )
    if inside:
        hdulist._check_target_in_window()
    else:
        with pytest.raises(ValueError, match="Target outside"):
            hdulist._check_target_in_window()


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


# Readouts with any number of groups: (READS, GRPSAVGD).
READOUTS = [(1, 1), (4, 1), (4, 0)]


def ramp_level0(groups, reads, averaged, rate, integrations=3):
    """Level 0 of a constant ``rate`` with the flight timing of
    `flight_level0` (1 drop after the reset, 16 between groups) and any
    number of groups and reads."""
    drops2 = 16
    # Frames from the reset to each read: the drop, then the groups.
    offsets = np.array(
        [
            1 + g * (reads + drops2) + r + 1
            for g in range(groups)
            for r in range(reads)
        ],
        float,
    ).reshape(groups, reads)
    signal = rate[None, None] * (offsets * FRAME_SECONDS)[:, :, None, None]
    counts = 10000 + signal
    if averaged:
        counts = counts.mean(axis=1, keepdims=True)
    counts = np.round(counts.reshape(-1, *rate.shape)).astype(np.uint16)
    data = np.concatenate([counts] * integrations)
    hdulist = flight_level0(data)
    header = hdulist[0].header
    header["INTEGRTS"] = integrations
    header["GRPS"] = groups
    header["READS"] = reads
    header["GRPSAVGD"] = averaged
    header["DROPS2"] = drops2
    header["FRMSEXP"] = integrations * groups * reads
    header["FRMSACQ"] = integrations * groups * reads
    return hdulist


@pytest.mark.parametrize("groups", [2, 3, 4, 6])
@pytest.mark.parametrize("reads, averaged", READOUTS)
def test_difference_sample_any_groups(groups, reads, averaged):
    rate = np.array([[10.0, 300.0], [1000.0, 2000.0]])
    spacing = (reads + 16) * FRAME_SECONDS
    level1 = ramp_level0(groups, reads, averaged, rate).difference_sample(
        linearize=False
    )
    # One rate per pair of consecutive groups, the reads averaged.
    nframes = 3 * (groups - 1)
    assert level1["SCIENCE"].data.shape == (nframes, 2, 2)
    assert np.allclose(level1["SCIENCE"].data, rate, atol=0.3)
    assert np.array_equal(
        level1["INTEGRATION"].data, np.repeat(np.arange(3), groups - 1)
    )
    assert np.allclose(level1["EXPTIME"].data, spacing)
    time = level1["TIME"].data.reshape(3, groups - 1)
    # JD values hold about 40 us.
    assert np.allclose(np.diff(time, axis=1) * 86400, spacing, atol=1e-3)
    assert np.all(np.diff(level1["TIME"].data) > 0)

    fowler = ramp_level0(groups, reads, averaged, rate).fowler_sample(
        linearize=False
    )
    assert fowler["SCIENCE"].data.shape == (3, 2, 2)
    assert np.allclose(fowler["SCIENCE"].data, rate, atol=0.3)
    assert np.allclose(fowler["EXPTIME"].data, (groups - 1) * spacing)
    # The Fowler and difference rates of an integration share its middle.
    assert np.allclose(fowler["TIME"].data, time.mean(axis=1))

    if reads > 1 and not averaged:
        every = ramp_level0(groups, reads, averaged, rate).difference_sample(
            linearize=False, average_reads=False
        )
        assert every["SCIENCE"].data.shape == (3 * groups * (reads - 1), 2, 2)
        # Rounding the counts costs up to 1 / 0.237 ct/s.
        assert np.allclose(every["SCIENCE"].data, rate, atol=4.3)


@pytest.mark.parametrize("groups", [2, 3, 4, 6])
@pytest.mark.parametrize("reads, averaged", READOUTS)
def test_truncated_file_any_groups(groups, reads, averaged):
    # A file cut one resultant into its third integration keeps two.
    header = ramp_level0(groups, reads, averaged, np.ones((2, 2)))[0].header
    per_integration = groups if averaged else groups * reads
    assert get_nirda_acqd_ints(header, 3 * per_integration) == 3
    assert get_nirda_acqd_ints(header, 2 * per_integration + 1) == 2
    # Each integration: the reset (253 frames, then 1), 1 drop, the reads
    # and 16 drops between groups.
    ramp = groups * reads + 16 * (groups - 1)
    end = (253 + 1 + ramp + 1 + 1 + ramp) * FRAME_SECONDS
    assert get_nirda_acquired_duration(
        header, 2 * per_integration + 1
    ) == pytest.approx(end)


def pointing_level1(astrometry):
    """Level 1 with a header pointing and an ASTROMETRY table of
    ``astrometry`` (RA, Dec, roll) rows."""
    header = fits.Header(
        [
            ("TELESCOP", "NASA Pandora"),
            ("INSTRMNT", "NIRDA"),
            ("PFCLASS", "NIRDALevel1HDUList"),
            ("RA", 100.0),
            ("DEC", -5.0),
            ("ROLL", 10.0),
            ("TARG_RA", 100.0),
            ("TARG_DEC", -5.0),
            ("ROISTRTX", 1737),
            ("ROISTRTY", 959),
        ]
    )
    rows = np.asarray(astrometry, float).reshape(-1, 3)
    jd = 2461300.0 + np.arange(len(rows)) / 86400
    table = fits.BinTableHDU.from_columns(
        [fits.Column("JD", "D", array=jd)]
        + [
            fits.Column(name, "D", array=rows[:, index])
            for index, name in enumerate(
                ["RightAscension", "Declination", "Rotation"]
            )
        ],
        name="ASTROMETRY",
    )
    return NIRDALevel1HDUList(
        fits.HDUList(
            [
                fits.PrimaryHDU(header=header),
                fits.ImageHDU(np.zeros((2, 4, 4)), name="SCIENCE"),
                table,
            ]
        ),
        validate=False,
    )


def test_wcs_without_valid_astrometry():
    # No valid astrometry sample: the WCS falls back to the header pointing
    # (the median of no samples is NaN, which stopped Level 2).
    reference = pointing_level1([100.0, -5.0, 10.0])
    reference._append_wcs()
    empty = pointing_level1([[np.nan, np.nan, np.nan], [0.0, 0.0, 0.0]])
    empty._append_wcs()
    assert np.isfinite(empty[0].header["POSX"])
    assert empty[0].header["POSX"] == pytest.approx(
        reference[0].header["POSX"]
    )
    assert empty[0].header["POSY"] == pytest.approx(
        reference[0].header["POSY"]
    )
