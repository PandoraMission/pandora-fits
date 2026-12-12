# Standard library
import warnings

# Third-party
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.time import Time
from pandorapsf.lobes import lobe_aperture_width, lobe_reference

from . import FORMATSDIR, NIRDAPRF, NIRDAReference, logger
from .fits import PandoraHDUList
from .io import register_hdulist

# from .scene import get_NIRDA_scene
from .background import nirda_sky_correction
from .utils import convert_time, get_nirda_frame_time, grow_mask

__all__ = [
    "NIRDALevel0HDUList",
    "NIRDALevel1HDUList",
    "NIRDALevel2HDUList",
]


def get_nirda_frame_indexes_tot(hdr):
    totframes = 0
    times = []
    for e in range(hdr["EXPOSRES"]):
        for i in range(hdr["INTEGRTS"]):
            if i == 0:
                totframes += hdr["RESETS1"]
            else:
                totframes += hdr["RESETS2"]
            totframes += hdr["DROPS1"]
            for g in range(hdr["GRPS"]):
                if g != 0:
                    totframes += hdr["DROPS2"]
                times.extend(totframes + np.arange(hdr["READS"]))
                totframes += hdr["READS"]
                if g == hdr["GRPS"] - 1:
                    totframes += hdr["DROPS3"]
    return np.asarray(times)


def get_nirda_frame_times(hdr):
    indexes = get_nirda_frame_indexes_tot(hdr)
    return convert_time(hdr["CORSTIME"], hdr["FINETIME"]) + (
        indexes * get_nirda_frame_time(hdr)
    )


def get_nirda_read_mid_times(hdr):
    """Middle of each read: its frame start time plus half a frame."""
    return get_nirda_frame_times(hdr) + get_nirda_frame_time(hdr) / 2


def get_nirda_read_frame_indexes(hdr):
    totframes = 0
    times = []
    for e in range(hdr["EXPOSRES"]):
        for i in range(hdr["INTEGRTS"]):
            for g in range(hdr["GRPS"]):
                times.extend(totframes + np.arange(hdr["READS"]))
                totframes += hdr["READS"]
    return np.asarray(times)


def get_nirda_acqd_ints(hdr0, nframes=None):
    """Number of complete integrations in a NIRDA file.

    Parameters
    ----------
    hdr0 : astropy.io.fits.Header
        Primary header.
    nframes : int, optional
        Number of frames in the SCIENCE data: one per group when groups are
        averaged onboard (``GRPSAVGD = 1``), otherwise one per read. The
        header can count more acquired reads (``FRMSACQ``) than the data
        hold, so the result is capped by the data when this is given.

    Returns
    -------
    int
        Number of complete integrations, at most ``INTEGRTS``.
    """
    reads_per_integration = hdr0["GRPS"] * hdr0["READS"]
    acqd_ints = min(hdr0["INTEGRTS"], hdr0["FRMSACQ"] // reads_per_integration)
    if nframes is not None:
        frames_per_integration = (
            hdr0["GRPS"] if hdr0["GRPSAVGD"] == 1 else reads_per_integration
        )
        acqd_ints = min(acqd_ints, nframes // frames_per_integration)
    return int(acqd_ints)


def get_nirda_acquired_duration(hdr0, nframes=None):
    """Seconds from the start of a NIRDA file to the end of its last read.

    Only complete integrations count (see `get_nirda_acqd_ints`), so a
    truncated file is shorter than its planned ``FRMSTOT`` frames.

    Parameters
    ----------
    hdr0 : astropy.io.fits.Header
        Primary header.
    nframes : int, optional
        Number of frames in the SCIENCE data.

    Returns
    -------
    float
        Duration [s]; 0 without a complete integration.
    """
    nreads = get_nirda_acqd_ints(hdr0, nframes) * hdr0["GRPS"] * hdr0["READS"]
    if nreads == 0:
        return 0.0
    last_read = get_nirda_frame_indexes_tot(hdr0)[nreads - 1]
    return float((last_read + 1) * get_nirda_frame_time(hdr0).to_value(u.s))


# Window corner of files that record (0, 0): taken from the NIRDA files of
# the same window size within this many days before and after.
RECOVER_CORNER_DAYS = 14.0
# With a file on one side only, it must be of the same target and within
# this many hours.
RECOVER_CORNER_ONE_SIDE_HOURS = 3.0
# Primary header COMMENT of a file whose corner was recovered (COMMENT
# cards pass the format templates unchanged).
RECOVERED_CORNER_COMMENT = "Window corner taken from neighboring files."


def recovered_window_corner(hdr0, neighbors=None):
    """Window corner of a NIRDA file whose header records (0, 0).

    The all-reads files (``GRPSAVGD = 0``) of March to June 2026 record
    ``ROISTRTX = ROISTRTY = 0``. Their window is the one commanded for the
    observation: the scene of the WASP-178 b, WASP-69 b and TOI-3235 b
    files of June 2026 (80 by 250) matches the files of the same window
    size around them at (1737, 962) to the column and row (WASP-178 b
    against its own 80 by 400 files at (1737, 907): 0 columns and 55 rows,
    correlation 0.97 and 0.93). The corner is taken from the nearest file
    of the same window size with a recorded corner before and after the
    file, within `RECOVER_CORNER_DAYS`, when both give the same corner, or
    from a file of the same target within `RECOVER_CORNER_ONE_SIDE_HOURS`
    when only one side has one. `NIRDALevel0HDUList.fix` adds the primary
    COMMENT `RECOVERED_CORNER_COMMENT`, and Level 2 then requires the red
    filter edge of the data to confirm the target row
    (``WAVSRC = 'EDGE'``).

    Parameters
    ----------
    hdr0 : astropy.io.fits.Header
        Primary header.
    neighbors : pandas.DataFrame, optional
        Level 0 database rows (``jd``, ``instrmnt``, ``targ_id``,
        ``roisizex``, ``roisizey``, ``roistrtx``, ``roistrty``); read from
        `Level0DataBase` when not given.

    Returns
    -------
    tuple of int or None
        ``(ROISTRTX, ROISTRTY)``, or None when the neighbors do not decide
        it.
    """
    start = convert_time(hdr0["CORSTIME"], hdr0["FINETIME"]).jd
    if neighbors is None:
        from .database import Level0DataBase

        with Level0DataBase() as db:
            neighbors = db.to_pandas(
                time_range=(
                    start - RECOVER_CORNER_DAYS,
                    start + RECOVER_CORNER_DAYS,
                ),
                instrmnt="NIRDA",
            )
    if neighbors is None or not len(neighbors):
        return None
    rows = neighbors[
        (neighbors.roisizex == hdr0.get("ROISIZEX"))
        & (neighbors.roisizey == hdr0.get("ROISIZEY"))
        & ~((neighbors.roistrtx == 0) & (neighbors.roistrty == 0))
        & (np.abs(neighbors.jd - start) <= RECOVER_CORNER_DAYS)
    ]
    before = rows[rows.jd < start].sort_values("jd").tail(1)
    after = rows[rows.jd > start].sort_values("jd").head(1)
    corners = [
        (int(r.roistrtx), int(r.roistrty))
        for part in (before, after)
        for r in part.itertuples()
    ]
    if len(corners) == 2:
        return corners[0] if corners[0] == corners[1] else None
    if len(corners) == 1:
        side = before if len(before) else after
        same_target = side.targ_id.iloc[0] == hdr0.get("TARG_ID")
        hours = abs(side.jd.iloc[0] - start) * 24
        if same_target and hours <= RECOVER_CORNER_ONE_SIDE_HOURS:
            return corners[0]
    return None


# Rows used to find the target's red filter edge, relative to the target's
# expected (WCS) row: the trace rows that set its column, the red plateau,
# and the first row searched for the edge. The spectrum's red end is at the
# low rows; its edge lies about 103 rows below the target row (pandoraref
# REDEDGE). Relative rows follow the target in every window (80 x 400 at
# rows 824, 907 or 1107; 80 x 250 at 962; 80 x 256 at 959, where the target
# row is 1086.5 and these were detector rows 999-1159, 989-1029 and 963).
TRACE_ROWS = (-88, 72)
RED_PLATEAU_ROWS = (-98, -58)
RED_EDGE_FIRST_ROW = -124


def trace_column(image, prior, rows, min_fraction=0.4):
    """Column of a spectral trace in a sky-subtracted median image.

    The image is summed over ``rows`` and smoothed over 5 columns; of the
    peaks above ``min_fraction`` of the highest, the one closest to
    ``prior`` is taken. The result is the flux-weighted column within 6
    columns of that peak.

    Parameters
    ----------
    image : np.ndarray
        (rows, columns), with the sky of each row removed.
    prior : float
        Expected column of the trace.
    rows : slice
        Rows summed (in band, away from the filter edges).
    min_fraction : float
        Smallest peak considered, relative to the highest.

    Returns
    -------
    float
        Column, or NaN without a trace.
    """
    profile = np.convolve(
        np.clip(image[rows].sum(axis=0), 0, None), np.ones(5) / 5, "same"
    )
    profile[:3] = 0
    profile[-3:] = 0
    if profile.max() <= 0:
        return np.nan
    peaks = [
        column
        for column in range(1, len(profile) - 1)
        if profile[column] >= max(profile[column - 1], profile[column + 1])
        and profile[column] >= min_fraction * profile.max()
    ]
    peak = min(peaks, key=lambda column: abs(column - prior))
    columns = np.arange(max(peak - 6, 0), min(peak + 7, len(profile)))
    weights = np.clip(image[rows][:, columns].sum(axis=0), 0, None)
    if weights.sum() <= 0:
        return float(peak)
    return float((weights * columns).sum() / weights.sum())


def red_edge_row(spectrum, plateau, first):
    """Row where a spectrum reaches half its red plateau at the red end.

    Rows increase toward the blue. The spectrum is smoothed over 3 rows;
    the edge is the first row from ``first`` that reaches half the median of
    the plateau, interpolated linearly with the row before it. The search
    runs to the plateau's end, so an edge a few rows into the plateau (a
    WCS row several rows off) is still found.

    Parameters
    ----------
    spectrum : np.ndarray
        Flux per row.
    plateau : tuple of int
        First and last (excluded) row of the red plateau.
    first : int
        First row searched; at least 1.

    Returns
    -------
    float
        Edge row, or NaN without an edge.
    """
    smooth = np.convolve(np.nan_to_num(spectrum), np.ones(3) / 3, "same")
    level = np.median(smooth[plateau[0] : plateau[1]])
    rows = np.arange(first, plateau[1])
    above = np.flatnonzero(smooth[rows] >= 0.5 * level)
    if level <= 0 or not len(above):
        return np.nan
    edge = rows[above[0]]
    low, high = smooth[edge - 1], smooth[edge]
    if high == low:
        return float(edge)
    return float(edge - 1 + (0.5 * level - low) / (high - low))


def running_median(cube, frames):
    """Median of each pixel over ``frames`` consecutive frames.

    The first and last frames are repeated at the edges, so the result has
    the shape of ``cube``. Rows are processed one at a time to keep the
    sliding windows small.

    Parameters
    ----------
    cube : np.ndarray
        (frames, rows, columns).
    frames : int
        Odd window width.

    Returns
    -------
    np.ndarray
        Running median, the shape of ``cube``.
    """
    half = frames // 2
    padded = np.concatenate(
        [
            np.repeat(cube[:1], half, axis=0),
            cube,
            np.repeat(cube[-1:], half, axis=0),
        ]
    )
    result = np.empty(cube.shape, float)
    for row in range(cube.shape[1]):
        windows = np.lib.stride_tricks.sliding_window_view(
            padded[:, row], frames, axis=0
        )
        result[:, row] = np.median(windows, axis=-1)
    return result


# =============================================================================
# Spectral extraction
# =============================================================================
# Box width [columns] of the fixed-box option, of the box that locates the
# trace, and of rows without a wavelength: the width that holds both PSF
# lobes at 0.95 um. On TOI-500b, band fluxes from an 8-column box scatter 2
# to 3 times more.
BOX_WIDTH = 12.0
# Lobe aperture: lobe widths kept beyond each lobe center (pandorapsf
# `lobe_aperture_width`, at the in-flight 99th percentile of mirror dT).
LOBE_MARGIN = 3.0
# Half width of the centroid window [columns].
CENTROID_HALF_WIDTH = 6
# Half width [columns] and smoothing [rows] of the spatial profile.
PROFILE_HALF_WIDTH = 7
PROFILE_SMOOTH_ROWS = 10
# Rows whose filled pixels carry more of the box flux are not extracted.
MAX_FILLED_FRACTION = 0.6
# Telegraph pixels: scatter over expected noise.
NOISY_PIXEL_THRESHOLD = 5.0
# Telegraph pixels and the noise model are measured on the differences of
# consecutive steady frames (`steady_frames`): frames that pass the Level 3
# SETTLING and POINTING tests (level3.SETTLING_MINUTES and
# MAX_OFFSET["NIRDA"]).
MASK_SETTLING_MINUTES = 2.0
MASK_MAX_OFFSET = 0.5
# Fewest frame differences the telegraph mask is measured on.
MIN_MASK_FRAMES = 20
# QUALITY bit of the 4 neighbors of a BAD pixel (pandoraref bad-pixel map).
NEIGHBOR_BIT = 2
# Wavelengths [um] of the rows used to fit the trace.
TRACE_BAND = (0.9, 1.6)
# Guard band [columns from the trace center]: light of a neighbor next to
# the trace (contamination). Columns beyond it, away from the subarray
# edges, measure the residual background.
GUARD_BAND = (7, 12)
EDGE_COLUMNS = 2
# The noise model is fitted to pixels below this level [ct/s].
NOISE_FIT_LEVEL = 3000.0


def quality_mask(quality):
    """Pixels to fill: QUALITY-flagged pixels and the 4 neighbors of each.

    Pixels flagged only with ``NEIGHBOR_BIT`` are already the neighbors of
    a flagged pixel, so they are not grown again. A second ring makes
    columns of 5 masked rows around each bad pixel, too long to
    interpolate (`fill_masked`); their profile fill misses the jitter and
    added red noise to those rows (HD 209458b, rows 1003-1007).

    Parameters
    ----------
    quality : np.ndarray of int
        (rows, columns).

    Returns
    -------
    np.ndarray of bool
        (rows, columns).
    """
    quality = np.asarray(quality).astype(np.int64)
    return (quality != 0) | grow_mask((quality & ~NEIGHBOR_BIT) != 0)


def frame_differences(image, frames=None):
    """Differences of consecutive frames, keeping those whose two frames are
    both in ``frames`` (all when None).

    Differences across left-out frames would hold the scene's changes
    between distant times; on HD 189733b 2026-08-28 04:01, they made 13,937
    pixels look noisy.

    Parameters
    ----------
    image : np.ndarray
        (frames, rows, columns).
    frames : np.ndarray of bool, optional
        (frames).

    Returns
    -------
    np.ndarray
        (differences, rows, columns).
    """
    difference = np.diff(image, axis=0)
    if frames is None:
        return difference
    frames = np.asarray(frames, bool)
    return difference[frames[1:] & frames[:-1]]


def noise_model(image, frames=None):
    """Per-pixel noise of a file: variance a + b level per frame.

    The robust frame-to-frame scatter of each pixel (median absolute
    deviation of its differences) is fitted against its median level, over
    the pixels below `NOISE_FIT_LEVEL`. The constant holds the read noise
    and the Poisson noise of the subtracted sky; the slope, the Poisson
    noise of the source. Both are kept at 0 or above: a negative constant,
    possible without sky, would give the faint profile wings variances
    near 0 and huge optimal weights.

    Parameters
    ----------
    image : np.ndarray
        (frames, rows, columns) background-subtracted rates [ct/s], at
        least 3 frames.
    frames : np.ndarray of bool, optional
        Frames used (`frame_differences`), such as `steady_frames`; at
        least 2 consecutive pairs. All when None.

    Returns
    -------
    tuple of float
        a [(ct/s)^2] and b [ct/s].
    """
    difference = frame_differences(image, frames)
    robust = (
        1.4826
        * np.median(np.abs(difference - np.median(difference, axis=0)), axis=0)
        / np.sqrt(2)
    )
    used = slice(None) if frames is None else np.asarray(frames, bool)
    level = np.clip(np.median(image[used], axis=0), 0, None)
    fit = level < NOISE_FIT_LEVEL
    design = np.column_stack([np.ones(fit.sum()), level[fit]])
    coefficients, *_ = np.linalg.lstsq(design, robust[fit] ** 2, rcond=None)
    return max(float(coefficients[0]), 0.0), max(float(coefficients[1]), 0.0)


def noisy_pixels(
    image, threshold=NOISY_PIXEL_THRESHOLD, noise=None, frames=None
):
    """Pixels whose frame-to-frame scatter is far above the noise expected at
    their level (telegraph pixels).

    The expected noise is sqrt(a + b level) (`noise_model`). Telegraph
    pixels jump between levels for many frames, so the temporal outlier
    clip misses them; their standard deviation is many times the expected
    noise, while their median absolute deviation is not. Pixels at the
    trace edges, whose flux follows the pointing jitter, reach about twice
    the expected noise.

    Parameters
    ----------
    image : np.ndarray
        (frames, rows, columns), at least 3 frames.
    threshold : float
        Smallest flagged ratio of scatter to expected noise.
    noise : tuple of float, optional
        `noise_model` of ``image``, if already computed.
    frames : np.ndarray of bool, optional
        Frames used (`frame_differences`), such as `steady_frames`. All
        when None.

    Returns
    -------
    np.ndarray of bool
        (rows, columns).
    """
    if noise is None:
        noise = noise_model(image, frames)
    difference = frame_differences(image, frames)
    scatter = np.std(difference, axis=0) / np.sqrt(2)
    used = slice(None) if frames is None else np.asarray(frames, bool)
    level = np.clip(np.median(image[used], axis=0), 0, None)
    expected = np.sqrt(np.clip(noise[0] + noise[1] * level, 1e-6, None))
    return scatter > threshold * expected


def trace_center(
    image, approximate, band, half_width=CENTROID_HALF_WIDTH, order=2
):
    """Trace column per row: a polynomial fit to the flux-weighted centroids
    near ``approximate``.

    Parameters
    ----------
    image : np.ndarray
        Background-subtracted median image (rows, columns), zero at masked
        pixels.
    approximate : float
        Approximate trace column.
    band : np.ndarray of bool
        Rows with enough flux to fit.
    half_width : int
        Half width of the centroid window [columns].
    order : int
        Polynomial order in row.

    Returns
    -------
    np.ndarray
        Center per row, extrapolated linearly outside the fitted rows; a
        straight trace at ``approximate`` with fewer than 10 usable rows.
    """
    rows = np.arange(image.shape[0])
    columns = np.arange(image.shape[1])
    window = np.abs(columns - approximate) <= half_width
    weights = np.clip(image, 0, None) * window[None]
    flux = weights.sum(axis=1)
    fitted = band & (flux > 0)
    if fitted.sum() < 10:
        return np.full(len(rows), float(approximate))
    centroid = (weights * columns).sum(axis=1)[fitted] / flux[fitted]
    coefficients = np.polyfit(
        rows[fitted], centroid, order, w=np.sqrt(flux[fitted])
    )
    clipped = np.clip(rows, rows[fitted].min(), rows[fitted].max())
    slope = np.polyval(np.polyder(coefficients), clipped)
    return np.polyval(coefficients, clipped) + slope * (rows - clipped)


def box_weights(center, width, n_columns):
    """Box aperture ``width`` columns wide (one value, or one per row)
    around ``center`` (per row), with fractional edge pixels.

    Returns
    -------
    np.ndarray
        (rows, columns), between 0 and 1.
    """
    columns = np.arange(n_columns)
    width = np.reshape(width, (-1, 1))
    return np.clip(
        width / 2 + 0.5 - np.abs(columns[None, :] - center[:, None]), 0, 1
    )


def lobe_widths(wavelength, dt=None, margin=LOBE_MARGIN, fallback=BOX_WIDTH):
    """Width per row [columns] of a box that keeps both PSF lobes
    (pandorapsf `lobe_aperture_width`). It depends only on wavelength, so
    every file at a wavelength gets the same aperture.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength per row [um]. Rows without one take the width at the
        nearest row with one; without any, every row is `fallback` wide.
    dt : float, optional
        Mirror temperature difference [K]; default the in-flight 99th
        percentile.
    margin : float
        Lobe widths kept beyond each lobe center.
    fallback : float

    Returns
    -------
    np.ndarray
    """
    wavelength = np.asarray(wavelength, float)
    finite = np.isfinite(wavelength)
    if not finite.any():
        return np.full(len(wavelength), float(fallback))
    rows = np.arange(len(wavelength))
    filled = np.interp(rows, rows[finite], wavelength[finite])
    return lobe_aperture_width(filled, dt, margin).to_value(u.pix)


def spatial_profile(
    image,
    center,
    masked,
    half_width=PROFILE_HALF_WIDTH,
    smooth_rows=PROFILE_SMOOTH_ROWS,
):
    """Cross-dispersion profile per row, with unit sum.

    Each row's flux within ``half_width`` columns of the center (masked
    pixels left out) is normalized to unit sum, then replaced by its running
    median over 2 ``smooth_rows`` + 1 rows, so masked pixels take the
    profile of the neighboring rows. A row with masked pixels sums only its
    unmasked part, so its normalized values come out too high; they are
    scaled by the fraction of this first profile in its unmasked pixels and
    the running median is taken again. Without that, masked rows near the
    peak raised the profile of their neighbors and biased the optimal flux
    by up to 2%.

    Parameters
    ----------
    image : np.ndarray
        Background-subtracted median image (rows, columns).
    center : np.ndarray
        Trace column per row.
    masked : np.ndarray of bool
        (rows, columns).

    Returns
    -------
    np.ndarray
        (rows, columns), zero outside the window.
    """
    columns = np.arange(image.shape[1])
    region = np.abs(columns[None, :] - center[:, None]) <= half_width
    unmasked = region & ~masked
    flux = np.where(unmasked, np.clip(image, 0, None), np.nan)

    def smoothed(shape):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            padded = np.pad(
                shape,
                ((smooth_rows, smooth_rows), (0, 0)),
                constant_values=np.nan,
            )
            windows = np.lib.stride_tricks.sliding_window_view(
                padded, 2 * smooth_rows + 1, axis=0
            )
            profile = np.nanmedian(windows, axis=-1)
        profile = np.where(region, np.nan_to_num(profile), 0.0)
        total = profile.sum(axis=1, keepdims=True)
        return np.where(total > 0, profile / np.where(total > 0, total, 1), 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        shape = flux / np.nansum(flux, axis=1, keepdims=True)
    first = smoothed(shape)
    covered = np.where(unmasked, first, 0.0).sum(axis=1, keepdims=True)
    return smoothed(shape * np.where(covered > 0, covered, np.nan))


def fill_masked(image, masked, profile, max_gap=3):
    """Fill masked pixels in every frame.

    Each masked pixel is interpolated linearly, in its frame and column,
    between the nearest unmasked rows above and below, with at most
    ``max_gap`` masked rows between them. Neighboring rows see the same
    trace, so the filled values follow its jitter from frame to frame.
    Other masked pixels are filled with the row's amplitude times
    ``profile``.

    Parameters
    ----------
    image : np.ndarray
        (frames, rows, columns).
    masked : np.ndarray of bool
        Pixels to fill (rows, columns).
    profile : np.ndarray
        Spatial profile (rows, columns) with unit sum per row.
    max_gap : int
        Longest run of masked rows interpolated across.

    Returns
    -------
    np.ndarray
        Filled copy of ``image``.
    """
    filled = image.copy()
    n_rows = image.shape[1]
    remaining = masked.copy()
    for row, column in zip(*np.nonzero(masked)):
        below = row - 1
        while below >= 0 and masked[below, column] and row - below <= max_gap:
            below -= 1
        above = row + 1
        while (
            above < n_rows and masked[above, column] and above - row <= max_gap
        ):
            above += 1
        if (
            below < 0
            or above >= n_rows
            or masked[below, column]
            or masked[above, column]
        ):
            continue
        fraction = (row - below) / (above - below)
        filled[:, row, column] = (
            image[:, below, column] * (1 - fraction)
            + image[:, above, column] * fraction
        )
        remaining[row, column] = False
    if remaining.any():
        use = (profile > 0) & ~masked
        unmasked = np.where(use, profile, 0).sum(axis=1)
        amplitude = np.where(use[None], image, 0).sum(axis=2) / np.where(
            unmasked > 0, unmasked, np.nan
        )
        filled = np.where(
            remaining[None], amplitude[:, :, None] * profile[None], filled
        )
    return filled


def frame_profiles(
    image, static, center, masked, noise, smooth_rows=PROFILE_SMOOTH_ROWS
):
    """Spatial profile of each frame, shrunk toward the file's profile.

    Each frame's own profile (`spatial_profile`) follows the pointing
    jitter, but on a faint star it is mostly noise. Each pixel's profile is
    P_t = P + w (P_frame,t - P), with P the profile of the median image and
    w = max(0, 1 - s / v): v is the variance over frames of P_frame,t - P
    and s the part that pixel noise alone gives it, (a + b F P) / F^2 times
    pi / 2 / (2 ``smooth_rows`` + 1) for the running median over rows (F the
    row's flux, a and b from `noise_model`). A bright star keeps its frame
    profiles (w near 1); where the sky dominates, the file's profile is used
    (w near 0).

    Parameters
    ----------
    image : np.ndarray
        Background-subtracted frames (frames, rows, columns).
    static : np.ndarray
        Profile of the median image (rows, columns), from
        `spatial_profile`.
    center : np.ndarray
        Trace column per row.
    masked : np.ndarray of bool
        (rows, columns).
    noise : tuple of float
        a [(ct/s)^2] and b [ct/s] of `noise_model`.
    smooth_rows : int
        Running median half length of `spatial_profile` [rows].

    Returns
    -------
    profiles : np.ndarray
        (frames, rows, columns), unit sum per row.
    weight : np.ndarray
        w per pixel (rows, columns); zero outside the profile.
    """
    use = static > 0
    weight = np.zeros_like(static)
    if len(image) < 3:
        return np.repeat(static[None], len(image), axis=0), weight
    frames = np.array(
        [spatial_profile(frame, center, masked) for frame in image]
    )
    median = np.median(image, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.where(use, static * median, 0).sum(axis=1) / np.where(
            use, static**2, 0
        ).sum(axis=1)
    level = np.clip(np.nan_to_num(level), 1e-6, None)[:, None]
    expected = (noise[0] + noise[1] * level * static) / level**2
    expected *= np.pi / 2 / (2 * smooth_rows + 1)
    spread = np.var(frames - static[None], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        weight = np.clip(1 - expected / spread, 0, 1)
    weight = np.where(use, np.nan_to_num(weight), 0.0)
    profiles = np.clip(
        static[None] + weight[None] * (frames - static[None]), 0, None
    )
    total = profiles.sum(axis=2, keepdims=True)
    profiles = np.where(
        total > 0, profiles / np.where(total > 0, total, 1), 0.0
    )
    return profiles, weight


def optimal_weights(median, profile, masked, noise):
    """Weights of the profile-weighted (optimal) extraction (Horne 1986,
    PASP 98, 609).

    The flux of a row is F = sum(P D / V) / sum(P^2 / V) over its unmasked
    pixels, with D the background-subtracted image, P the spatial profile
    and V the pixel variance a + b F0 P (`noise_model`). F0 is the row's
    flux in the median image, so the weights are fixed for the file and the
    extraction is linear in the data. Masked pixels get zero weight; the
    normalization over the unmasked pixels keeps the flux unbiased. Where
    the sky dominates, V is nearly constant and the weights follow the
    profile; for a bright star they approach a sum over the profile window.

    Parameters
    ----------
    median : np.ndarray
        Background-subtracted median image (rows, columns).
    profile : np.ndarray
        Spatial profile (rows, columns) with unit sum per row.
    masked : np.ndarray of bool
        (rows, columns).
    noise : tuple of float
        a [(ct/s)^2] and b [ct/s] of `noise_model`.

    Returns
    -------
    np.ndarray
        (rows, columns): the flux of a frame is the sum of the weights
        times its image over the columns. Zero in rows without unmasked
        profile.
    """
    use = (profile > 0) & ~masked
    with np.errstate(invalid="ignore", divide="ignore"):
        first = np.where(use, profile * median, 0).sum(axis=1) / np.where(
            use, profile**2, 0
        ).sum(axis=1)
    model = np.clip(np.nan_to_num(first), 0, None)[:, None] * profile
    variance = np.clip(noise[0] + noise[1] * model, 1e-6, None)
    weights = np.where(use, profile / variance, 0.0)
    norm = (weights * profile).sum(axis=1, keepdims=True)
    return np.where(norm > 0, weights / np.where(norm > 0, norm, 1), 0.0)


def background_residual(median, center, masked, edge=EDGE_COLUMNS):
    """Background left after subtraction, per row: the median of the
    unmasked pixels beyond the guard band (`GUARD_BAND`) on both sides of
    the trace, away from ``edge`` columns at each subarray edge.

    Parameters
    ----------
    median : np.ndarray
        Background-subtracted median image (rows, columns).
    center : np.ndarray
        Trace column per row.
    masked : np.ndarray of bool
        (rows, columns).
    edge : int

    Returns
    -------
    np.ndarray
        [ct/s/pixel] per row; NaN without such pixels.
    """
    offset = np.arange(median.shape[1])[None, :] - center[:, None]
    sky = (np.abs(offset) > GUARD_BAND[1] + 0.5) & ~masked
    sky[:, :edge] = False
    sky[:, median.shape[1] - edge :] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.where(sky, median, np.nan), axis=1)


def guard_flux(image, center, masked):
    """Flux per row in the guard band (`GUARD_BAND` columns from the trace
    center on both sides, fractional edges), where the light of a neighbor
    next to the trace shows. Masked pixels are left out and the sum is
    scaled by the band's unmasked fraction.

    Parameters
    ----------
    image : np.ndarray
        Median image (rows, columns), background-subtracted, with the
        residual background (`background_residual`) removed.
    center : np.ndarray
        Trace column per row.
    masked : np.ndarray of bool
        (rows, columns).

    Returns
    -------
    np.ndarray
        [ct/s] per row; NaN where the band is fully masked.
    """
    n_columns = image.shape[1]
    band = box_weights(center, 2 * GUARD_BAND[1] + 1, n_columns) - (
        box_weights(center, 2 * GUARD_BAND[0] - 1, n_columns)
    )
    unmasked = np.where(masked, 0.0, band)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = band.sum(axis=1) / unmasked.sum(axis=1)
    return (np.nan_to_num(image) * unmasked).sum(axis=1) * scale


def dispersion_shift(spectra):
    """Shift of each spectrum along the rows relative to the median
    spectrum, to first order (as the pipeline's ``dy``).

    Each spectrum, scaled to the median spectrum's total, is fitted as
    median + a median + b x median - shift d(median)/d(row), where x runs
    linearly across the rows. The tilt terms absorb smooth changes of the
    spectral slope, so a chromatic transit does not leak into the shift.
    Rows that are NaN in any frame, or next to one, are left out.

    Parameters
    ----------
    spectra : np.ndarray
        (frames, rows).

    Returns
    -------
    np.ndarray
        Shift per frame [rows], positive toward higher rows; NaN with fewer
        than 3 usable rows.
    """
    spectra = np.asarray(spectra, float)
    finite = np.isfinite(spectra).all(axis=0)
    template = np.where(finite, np.median(spectra, axis=0), np.nan)
    gradient = np.gradient(template)
    use = finite & np.isfinite(gradient)
    if use.sum() < 3:
        return np.full(len(spectra), np.nan)
    template, gradient = template[use], gradient[use]
    block = spectra[:, use]
    scaled = block * template.sum() / block.sum(axis=1, keepdims=True)
    rows = np.flatnonzero(use)
    x = np.interp(rows, [rows[0], rows[-1]], [-1, 1])
    design = np.column_stack([gradient, template, x * template])
    coefficients, *_ = np.linalg.lstsq(
        design, (scaled - template).T, rcond=None
    )
    return -coefficients[0]


def get_nirda_ramp_times(hdr):
    times = []
    for e in range(hdr["EXPOSRES"]):
        for i in range(hdr["INTEGRTS"]):
            totframes = 0
            for g in range(hdr["GRPS"]):
                if g != 0:
                    totframes += hdr["DROPS2"]
                times.extend(totframes + np.arange(1, hdr["READS"] + 1))
                totframes += hdr["READS"]
    return np.asarray(times)


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "NIRDA")
            & ("PFCLASS" not in h[0].header)
        )
    )
)
class NIRDALevel0HDUList(PandoraHDUList):
    filename = FORMATSDIR + "nirda/level0_nirda.xlsx"
    reference = NIRDAReference
    prf = NIRDAPRF
    level = 0
    instrument = "NIRDA"

    def _update_data(self, data, time, exptime, integrations, hdr1):
        """Helper function to update data when we sample"""
        self["SCIENCE"] = fits.CompImageHDU(
            data.value, name="SCIENCE", header=hdr1
        )
        self["SCIENCE"].header["UNIT"] = data.unit.to_string()
        for hdu in ["TIME", "EXPTIME", "INTEGRATION"]:
            if hdu in self:
                self.pop(hdu)

        self.append(
            fits.ImageHDU(
                time.jd,
                name="TIME",
                header=fits.Header(
                    [
                        ("FRAME", "JD", "Time frame is JD"),
                        (
                            "TIMEPIXR",
                            0.5,
                            "TIME is the middle of each exposure",
                        ),
                    ]
                ),
            )
        )
        self.append(
            fits.ImageHDU(
                exptime.value,
                name="EXPTIME",
                header=fits.Header([("UNIT", "second", "Exposure time unit")]),
            )
        )
        self.append(
            fits.ImageHDU(
                integrations,
                name="INTEGRATION",
            )
        )

    def _linearize(self, rate, ramp_time_sum, linearize=True):
        """Classical nonlinearity correction of difference rates.

        The resultants measure S - beta S^2 of the signal S above the reset
        level. For a constant rate r, the rate between two resultants at
        times t_a and t_b after the reset is R = r - beta s r^2, with
        s = t_a + t_b, so r = 2 R / (1 + sqrt(1 - 4 beta s R)). R is the
        total rate (star, sky and dark), so this runs before any background
        subtraction. Rates too high for a root (over ~15,000 DN/s, i.e.
        saturated) are doubled.

        Parameters
        ----------
        rate : np.ndarray
            Difference rates in DN / s, (frames, rows, columns).
        ramp_time_sum : np.ndarray
            t_a + t_b of each rate in seconds, (frames,), as ramp times
            (``EXPTIME``: from the start of the first read). The dropped
            frames after the reset (``DROPS1``) are added here.
        linearize : bool
            Apply the correction; when False only ``NLBETA`` = 0 is set.

        Returns
        -------
        np.ndarray
            Linearized rates.
        """
        hdr = self[0].header
        beta = 0.0
        if linearize:
            beta = self.reference.get_nonlin_parameters()["beta"]
            beta = beta.to_value(1 / u.adu)
            drop_time = hdr["DROPS1"] * get_nirda_frame_time(hdr).to_value(u.s)
            time_sum = np.asarray(ramp_time_sum) + 2 * drop_time
            discriminant = 1 - 4 * beta * time_sum[:, None, None] * rate
            rate = 2 * rate / (1 + np.sqrt(np.clip(discriminant, 0, None)))
            hdr["COMMENT"] = "Applied nonlinearity."
            logger.info("Applied nonlinearity.")
        hdr["NLBETA"] = (beta, "[1/DN] nonlinearity coefficient applied")
        return rate

    def fix(self):
        if self.fixed:
            return self
        hdr = self[0].header
        # The all-reads files of March to June 2026 record a window corner
        # of (0, 0). The corner comes from the files around them
        # (`recovered_window_corner`, marked by RECOVERED_CORNER_COMMENT,
        # which Level 2 checks against the red filter edge); without one
        # the trace cannot be placed on the detector. Headers without the
        # cards are kept.
        corner = (hdr.get("ROISTRTX"), hdr.get("ROISTRTY"))
        if corner == (0, 0) and hdr.get("ROISIZEX", 2048) < 2048:
            recovered = recovered_window_corner(hdr)
            if recovered is None:
                raise ValueError(
                    "NIRDA window corner missing (ROISTRTX = ROISTRTY = 0 "
                    f"for a {hdr.get('ROISIZEX')} x {hdr.get('ROISIZEY')} "
                    "window) and not given by the files around it; the "
                    "file cannot be placed on the detector."
                )
            hdr["ROISTRTX"], hdr["ROISTRTY"] = recovered
            hdr["COMMENT"] = RECOVERED_CORNER_COMMENT
            logger.warning(
                f"NIRDA window corner recorded as (0, 0); using {recovered} "
                "from the files of the same window size around it."
            )
        acqd_ints = get_nirda_acqd_ints(hdr, self["SCIENCE"].data.shape[0])
        if acqd_ints == 0:
            raise ValueError("NIRDA file holds no complete integration.")
        # Fix the number of integrations and read frames so that we only keep whole integrations
        if acqd_ints != hdr["INTEGRTS"]:
            hdr["INTEGRTS"] = acqd_ints
            hdr["FRMSEXP"] = acqd_ints * hdr["GRPS"] * hdr["READS"]
            hdr["FRMSACQ"] = acqd_ints * hdr["GRPS"] * hdr["READS"]
            # Frames up to and including the last kept read.
            hdr["FRMSTOT"] = (
                get_nirda_frame_indexes_tot(hdr)[
                    acqd_ints * hdr["GRPS"] * hdr["READS"] - 1
                ]
                + 1
            )
            if hdr["GRPSAVGD"] == 0:
                idx = acqd_ints * hdr["GRPS"] * hdr["READS"]
            else:
                idx = acqd_ints * hdr["GRPS"]
            self = self.__class__(
                fits.HDUList(
                    [
                        fits.PrimaryHDU(header=hdr),
                        fits.CompImageHDU(
                            data=self["SCIENCE"].data[:idx], name="SCIENCE"
                        ),
                    ]
                )
            )
            logger.info("Fixed truncated NIRDA file.")

        hdr = self[0].header
        data = self["SCIENCE"].data
        shape = (
            hdr["INTEGRTS"],
            hdr["GRPS"],
            hdr["READS"],
            self["SCIENCE"].header["NAXIS2"],
            self["SCIENCE"].header["NAXIS1"],
        )
        t = get_nirda_read_mid_times(hdr).reshape(shape[:-2])
        exptime = get_nirda_ramp_times(hdr).reshape(
            shape[:-2]
        ) * get_nirda_frame_time(hdr)
        I, _, _ = np.mgrid[: hdr["INTEGRTS"], : hdr["GRPS"], : hdr["READS"]]

        if hdr["GRPSAVGD"] == 1:
            # An averaged group is stamped at the mean time of its reads.
            t = Time(t.jd.mean(axis=2)[:, :, None], format="jd")
            exptime = exptime.mean(axis=2)[:, :, None]
            I = I[:, :, 0][:, :, None]
            data = data.reshape((shape[0], shape[1], 1, shape[3], shape[4]))
        else:
            data = data.reshape(shape)

        hdr1 = self[1].header
        # Keep the raw counts as integers: a float CompImageHDU is quantized
        # (lossy), an integer one is compressed losslessly.
        counts = u.Quantity(data, u.count, dtype=data.dtype)
        self._update_data(counts, t, exptime, I, hdr1)

        self[0].header["FIXED"] = True
        logger.info("Rearranged NIRDA file.")
        return self

    @property
    def fixed(self):
        hdr = self[0].header
        if "FIXED" in hdr:
            if hdr["FIXED"] == 1:
                return True
        return False

    @property
    def collapsed(self):
        hdr = self[0].header
        if "COLLAPS" in hdr:
            if hdr["COLLAPS"] == 1:
                return True
        return False

    def fowler_sample(self, linearize=True):
        """Rates from the first and last resultant of each integration.

        Parameters
        ----------
        linearize : bool
            Correct the classical nonlinearity (`_linearize`).
        """
        if self.collapsed:
            return self
        if not self.fixed:
            self = self.fix()
        logger.info("Fowler sampling data.")
        hdr = self[0].header
        if hdr["GRPS"] > 1:
            # Each group's resultant: its average over the reads (one
            # value per group when averaged onboard).
            t = self["TIME"].data.mean(axis=2)
            i = self["INTEGRATION"].data[:, :, 0]
            exptime = self["EXPTIME"].data.mean(axis=2)
            d = self["SCIENCE"].data.astype(float).mean(axis=2)
        elif (hdr["READS"] > 1) & (hdr["GRPSAVGD"] == 0):
            i = self["INTEGRATION"].data[:, 0, :]
            exptime = self["EXPTIME"].data[:, 0, :]
            t = self["TIME"].data[:, 0, :]
            d = self["SCIENCE"].data.astype(float)[:, 0, :]
        else:
            # A single resultant per integration.
            raise ValueError("No groups or reads to fowler sample.")

        hdr1 = self[1].header
        unit = u.Quantity(1, self["EXPTIME"].header["unit"])
        rate = (
            ((d[:, -1] - d[:, 0]) * u.count)
            / ((exptime[:, -1] - exptime[:, 0])[:, None, None] * unit)
        ).to(u.count / u.s)
        rate = self._linearize(
            rate.value,
            ((exptime[:, -1] + exptime[:, 0]) * unit).to_value(u.s),
            linearize,
        )
        self._update_data(
            rate * u.count / u.s,
            # Midpoint of the two resultants that are differenced.
            Time((t[:, 0] + t[:, -1]) / 2, format="jd"),
            (exptime[:, -1] - exptime[:, 0])
            * u.Quantity(1, self["EXPTIME"].header["unit"]),
            i[:, 1],
            hdr1=hdr1,
        )
        self[0].header["COLLAPS"] = 1
        logger.info("Fowlered sampled NIRDA file.")
        return self

    def difference_sample(self, linearize=True, average_reads=True):
        """Rates from each pair of consecutive resultants.

        Parameters
        ----------
        linearize : bool
            Correct the classical nonlinearity (`_linearize`).
        average_reads : bool
            In files with every read saved (``GRPSAVGD = 0``) and more than
            one group, average the reads of each group before differencing,
            as done onboard for ``GRPSAVGD = 1``. The rates then have the
            cadence and noise of an averaged file. Otherwise every pair of
            consecutive reads gives a rate.
        """
        if self.collapsed:
            return self
        if not self.fixed:
            self = self.fix()
        logger.info("Difference sampling data.")
        hdr = self[0].header
        science = self["SCIENCE"].data.astype(float)
        # Each difference is stamped at the midpoint of its two resultants.
        resultant_time = self["TIME"].data
        ramp = self["EXPTIME"].data
        integration = self["INTEGRATION"].data
        all_reads = (hdr["READS"] > 1) & (hdr["GRPSAVGD"] == 0)
        if all_reads & average_reads & (hdr["GRPS"] > 1):
            science = science.mean(axis=2, keepdims=True)
            resultant_time = resultant_time.mean(axis=2, keepdims=True)
            ramp = ramp.mean(axis=2, keepdims=True)
            integration = integration[:, :, :1]
            all_reads = False
        shape = science.shape
        if all_reads:
            a = np.ones((shape[0], shape[1], shape[2] - 1), bool)
            d = np.diff(science, axis=2)[a]
            t = ((resultant_time[:, :, :-1] + resultant_time[:, :, 1:]) / 2)[a]
            exptime = np.diff(ramp, axis=2)[a]
            ramp_sum = (ramp[:, :, :-1] + ramp[:, :, 1:])[a]
            i = integration[:, :, 1:][a]
        elif hdr["GRPS"] > 1:
            a = np.ones((shape[0], shape[1] - 1, shape[2]), bool)
            d = np.diff(science, axis=1)[a]
            t = ((resultant_time[:, :-1, :] + resultant_time[:, 1:, :]) / 2)[a]
            exptime = np.diff(ramp, axis=1)[a]
            ramp_sum = (ramp[:, :-1, :] + ramp[:, 1:, :])[a]
            i = integration[:, 1:, :][a]
        else:
            raise ValueError(
                "Can not difference sample when integrations contain a single resultant read frame."
            )
        hdr1 = self[1].header
        unit = u.Quantity(1, self["EXPTIME"].header["unit"])
        rate = (d * u.count / (exptime[:, None, None] * unit)).to(
            u.count / u.s
        )
        rate = self._linearize(
            rate.value, (ramp_sum * unit).to_value(u.s), linearize
        )
        self._update_data(
            rate * u.count / u.s,
            Time(t, format="jd"),
            exptime * u.Quantity(1, self["EXPTIME"].header["unit"]),
            i,
            hdr1=hdr1,
        )
        self[0].header["COLLAPS"] = 1
        logger.info("Difference sampled NIRDA file.")
        return self

    @property
    def time(self):
        if "TIME" not in self:
            hdr = self[0].header
            shape = (
                hdr["INTEGRTS"],
                hdr["GRPS"],
                hdr["READS"],
                self["SCIENCE"].header["NAXIS2"],
                self["SCIENCE"].header["NAXIS1"],
            )
            return get_nirda_read_mid_times(hdr).reshape(shape[:-2])
        else:
            return Time(self["TIME"].data, format="jd")

    @property
    def exptime(self):
        if "EXPTIME" not in self:
            hdr = self[0].header
            shape = (
                hdr["INTEGRTS"],
                hdr["GRPS"],
                hdr["READS"],
                self["SCIENCE"].header["NAXIS2"],
                self["SCIENCE"].header["NAXIS1"],
            )
            return get_nirda_ramp_times(hdr).reshape(
                shape[:-2]
            ) * get_nirda_frame_time(hdr)
        else:
            return u.Quantity(
                self["EXPTIME"].data, self["EXPTIME"].header["UNIT"]
            )

    # @property
    # def time(self):
    #     hdr0 = self[0].header
    #     time = get_nirda_frame_times(hdr0).jd.reshape(
    #         (hdr0["INTEGRTS"], hdr0["GRPS"], hdr0["READS"])
    #     )[:, 0, 0]
    #     if self.fowlered:
    #         time = Time(
    #             (
    #                 time[:, None, None]
    #                 * np.ones((hdr0["INTEGRTS"], hdr0["GRPS"], hdr0["READS"]))
    #             )[:, 0, :].mean(axis=-1),
    #             format="jd",
    #         )
    #     else:
    #         if hdr0["GRPSAVGD"] == 0:
    #             time = Time(
    #                 (
    #                     time[:, None, None]
    #                     * np.ones((hdr0["INTEGRTS"], hdr0["GRPS"], hdr0["READS"]))
    #                 ).ravel(),
    #                 format="jd",
    #             )
    #         else:
    #             time = Time(
    #                 (time[:, None] * np.ones((hdr0["INTEGRTS"], hdr0["GRPS"]))).ravel(),
    #                 format="jd",
    #             )
    #     return time

    # @property
    # def integration_time(self):
    #     hdr0 = self[0].header
    #     ramp_time = get_nirda_ramp_times(hdr0).reshape(
    #         (hdr0["INTEGRTS"], hdr0["GRPS"], hdr0["READS"])
    #     ) * (hdr0["FRMTIME"] * u.millisecond).to(u.second)
    #     if self.fowlered:
    #         ramp_time = ramp_time[:, :, :].mean(axis=-1)
    #         ramp_time = ramp_time[:, -1] - ramp_time[:, 0]
    #     else:
    #         if hdr0["GRPSAVGD"] == 1:
    #             ramp_time = ramp_time[:, :, -1].ravel()
    #         else:
    #             ramp_time = ramp_time.ravel()
    #     return ramp_time

    def __to_l1__(self):
        return NIRDALevel1HDUList(self)

    def plot_data(self, ax=None, idx=0, **kwargs):
        if ax is None:
            _, ax = plt.subplots(dpi=150, facecolor="white")
        d = self["science"].data[idx]
        k = d != 0
        vmin = kwargs.pop("vmin", np.nanpercentile(d[k], 1))
        vmax = kwargs.pop("vmax", np.nanpercentile(d[k], 1) + 100)
        im = ax.pcolormesh(
            self.column, self.row, d, vmin=vmin, vmax=vmax, **kwargs
        )
        ax.set(
            aspect="equal",
            title=f"{self[0].header['targ_id']} {self.start_time.isot}",
            xlabel="ROI Column",
            ylabel="ROI Row",
        )
        plt.colorbar(im, ax=ax)
        # ax.margins(0)
        return ax


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "NIRDA")
            & (h[0].header.get("PFCLASS") == "NIRDALevel1HDUList")
        )
    )
)
class NIRDALevel1HDUList(NIRDALevel0HDUList):
    filename = FORMATSDIR + "nirda/level1_nirda.xlsx"
    level = 1

    # def get_scene(self):
    #     hdr = self[0].header
    #     prf = pa.DispersedPRF.from_reference()
    #     prf.imcorner = (hdr["ROISTRTY"], hdr["ROISTRTX"])
    #     prf.imshape = (hdr["ROISIZEY"], hdr["ROISIZEX"])
    #     scene = pa.DispersedSkyScene(prf, self.wcs, self.start_time)
    #     return scene

    # def get_scene(self):
    #     hdr = self[0].header
    #     imcorner = (hdr["ROISTRTY"], hdr["ROISTRTX"])
    #     imshape = (hdr["ROISIZEY"], hdr["ROISIZEX"])
    #     return get_NIRDA_scene(
    #         time_jd=self.sequence_start_time.jd,
    #         ra=hdr["TARG_RA"],
    #         dec=hdr["TARG_DEC"],
    #         roll=hdr["TARG_RLL"],
    #         imcorner=imcorner,
    #         imshape=imshape,
    #     )

    # def _append_scene_extensions(self):
    #     hdr = self[0].header
    #     scene = self.get_scene()
    #     self.append(scene.get_catalog_hdu())
    #     self.append(scene.get_prf_hdu())
    #     self.append(scene.get_model_hdu())
    #     self.append(
    #         scene.get_aperture_hdu(
    #             SkyCoord(hdr["targ_ra"], hdr["targ_dec"], unit="deg"),
    #             relative_threshold=0.0001,
    #             absolute_threshold=30,
    #         )
    #     )
    #     self[0].header["GAIA_ID"] = self["APERTURE"].header["GAIA_ID"]
    #     logger.info("Appended scene extensions")

    @property
    def aperture(self):
        """Target aperture pixels (APERTURE bit 2) that are good in QUALITY.

        Each row is a wavelength, so flagged pixels are excluded one by one
        and their rows are kept. Pixels flagged as contaminated by another
        star (bit 4) are kept: in NIRDA they lie along dispersed traces, and
        removing them would remove whole wavelength ranges. Their light is a
        dilution, reported by the APERTURE header card CONTAM.
        """
        if "APERTURE" not in self:
            raise KeyError("No APERTURE extension available")
        target = (self["APERTURE"].data & 2) == 2
        return target & (self["QUALITY"].data == 0)

    @property
    def bkg_aperture(self):
        if "APERTURE" not in self:
            raise KeyError("No APERTURE extension available")
        return (self["APERTURE"].data == 0) & (self["QUALITY"].data == 0)

    def get_bkg(self):
        """Per-frame, per-row background with shape (frame, row).

        Each value is the median of the row's background pixels: outside
        the scene apertures, unflagged in QUALITY, away from the two
        subarray edge columns on each side, and less than 5 sigma above
        their row's median in the median image. The outermost columns read
        ~3x the sky and are not flagged in QUALITY. The clip is relative to
        each row because whole rows can be offset (the edge rows, 1/f
        noise); every row keeps background pixels. The sky under the trace
        is this plus `get_bkg_shape`.
        """
        d = self["SCIENCE"].data
        _, bkgaper = self._background_pixels()
        return np.nanmedian(np.where(bkgaper, d, np.nan), axis=2)

    def _background_pixels(self):
        """Sky pixels (outside apertures, unflagged, without the two edge
        columns on each side) and the BACKGROUND pixels among them (less
        than 5 sigma above their row's median in the median image)."""
        sky = self.bkg_aperture.copy()
        sky[:, :2] = False
        sky[:, -2:] = False
        thumb = np.median(self["SCIENCE"].data, axis=0)
        row_residual = thumb - np.nanmedian(
            np.where(sky, thumb, np.nan), axis=1, keepdims=True
        )
        sigma = 1.4826 * np.nanmedian(
            np.abs(np.where(sky, row_residual, np.nan))
        )
        return sky, sky & (row_residual < 5 * sigma)

    def get_bkg_shape(self):
        """Static sky correction (row, column) [ct/s/pix] and its header
        cards: the polynomial sky of the median image near the expected
        trace minus the BACKGROUND row median of the median image
        (`background.nirda_sky_correction`). It removes the error of a flat
        row median under a sky gradient, such as Saturn's halo around
        Titan. It is zero when the fit is not clearly better than a flat
        row (``MIN_GAIN``).

        Returns
        -------
        correction : numpy.ndarray
            (row, column) [ct/s/pix].
        cards : list of tuple
            BKGDEG, BKGGAIN, BKGCLIP and BKGNSKY.
        """
        sky, bkgaper = self._background_pixels()
        thumb = np.median(self["SCIENCE"].data, axis=0)
        correction, info = nirda_sky_correction(
            thumb,
            sky,
            bkgaper,
            self["APERTURE"].data != 0,
            self._trace_prior(),
        )
        cards = [
            ("BKGDEG", info["degree"], "sky fit degree (0: no correction)"),
            ("BKGGAIN", round(info["gain"], 3), "flat-row error / best error"),
            ("BKGCLIP", info["clipped"], "sky pixels clipped as sources"),
            ("BKGNSKY", info["n_sky"], "sky pixels in the fit"),
        ]
        return correction.astype(np.float32), cards

    def _trace_prior(self):
        """Expected trace column in the subarray: the median target column
        of VECTORS, or the middle column."""
        hdr = self[0].header
        if "VECTORS" in self and "ROISTRTX" in hdr:
            posx = np.nanmedian(self["VECTORS"].data["posx"])
            return posx - hdr["ROISTRTX"]
        return self["SCIENCE"].data.shape[2] / 2

    def _target_row_prior(self):
        """Expected target row on the detector: the median target row of
        VECTORS, or the header ``POSY``; NaN without either."""
        if "VECTORS" in self:
            return float(np.nanmedian(self["VECTORS"].data["posy"]))
        return float(self[0].header.get("POSY", np.nan))

    def _check_target_in_window(self, margin=5):
        """Raise ValueError when the window cannot hold the target's
        spectrum.

        The target's WCS column (`_trace_prior`) must lie within
        ``margin`` columns of the window, and its trace rows
        (``TRACE_ROWS`` about `_target_row_prior`) must overlap it. The
        windows of 2026-04-06 to 04-10, at column 1855, lie about 80
        columns from the target and hold another star's spectrum. Nothing
        is checked without a finite WCS position.
        """
        hdr = self[0].header
        n_rows, n_columns = self["SCIENCE"].data.shape[-2:]
        column = self._trace_prior()
        row = self._target_row_prior() - hdr["ROISTRTY"]
        if not (np.isfinite(column) and np.isfinite(row)):
            return
        if (
            column < -margin
            or column >= n_columns + margin
            or row + TRACE_ROWS[1] <= 0
            or row + TRACE_ROWS[0] >= n_rows
        ):
            raise ValueError(
                "Target outside the NIRDA window: its WCS position is "
                f"column {column + hdr['ROISTRTX']:.1f}, row "
                f"{row + hdr['ROISTRTY']:.1f}; the window is {n_columns} by "
                f"{n_rows} at ({hdr['ROISTRTX']}, {hdr['ROISTRTY']})."
            )

    def red_edge_posy(self):
        """Target row implied by the red filter edge of the median spectrum.

        The trace is found in the median SCIENCE image (sky removed per
        row, QUALITY-flagged pixels ignored) near the WCS-predicted column,
        and summed in an 8-column box. Its red half-maximum row, minus the
        pandoraref red-edge offset (``REDEDGE`` of the pixel-position file,
        the anchor of its wavelength fit), gives the target row. The rows
        searched (``TRACE_ROWS``, ``RED_PLATEAU_ROWS``,
        ``RED_EDGE_FIRST_ROW``) are relative to the WCS-predicted row, so
        any window that holds them works.

        Returns
        -------
        float
            Detector row, or NaN without SCIENCE, a predicted row, a trace or
            an edge, or when the window does not hold the rows searched.
        """
        if "SCIENCE" not in self:
            return np.nan
        hdr = self[0].header
        row0 = hdr["ROISTRTY"]
        prior = self._target_row_prior()
        if not np.isfinite(prior):
            return np.nan
        # Window row of the expected target row.
        target = int(np.floor(prior + 0.5)) - row0
        n_rows, n_columns = self["SCIENCE"].data.shape[1:]
        plateau = (target + RED_PLATEAU_ROWS[0], target + RED_PLATEAU_ROWS[1])
        # The search may start at the window's second row (row 963 of the
        # 80 x 250 window at 962), but the plateau and trace rows must fit.
        first = max(target + RED_EDGE_FIRST_ROW, 1)
        if plateau[0] <= first or target + TRACE_ROWS[1] > n_rows:
            return np.nan
        anchor = fits.getheader(self.reference.pixel_position_file).get(
            "REDEDGE"
        )
        if anchor is None:
            return np.nan

        median = np.median(self["SCIENCE"].data, axis=0).astype(float)
        if "QUALITY" in self:
            median[self["QUALITY"].data != 0] = np.nan
        image = median - np.nanmedian(median, axis=1, keepdims=True)
        image = np.nan_to_num(image)
        rows = slice(target + TRACE_ROWS[0], target + TRACE_ROWS[1])
        column = trace_column(image, self._trace_prior(), rows)
        if not np.isfinite(column):
            return np.nan
        box = np.clip(4.5 - np.abs(np.arange(n_columns) - column), 0, 1)
        edge = red_edge_row((image * box).sum(axis=1), plateau, first)
        return row0 + edge - anchor

    def _replace_temporal_outliers(self, sigma=7.0, frames=7):
        """Replace single-pixel outliers in time (cosmic rays, telegraph
        jumps) with the pixel's running median.

        Each pixel's rate minus its row's BACKGROUND is compared with its
        running median over ``frames`` frames. Values further than
        ``sigma`` robust standard deviations (of that pixel's residuals)
        are replaced by the running median plus the background. Removing
        the background first keeps frame-wide changes (scattered light, 1/f
        row offsets) from counting as outliers. The cube keeps its shape and
        QUALITY stays 2-D, so the number replaced goes to the ``NOUTLIER``
        card.

        Parameters
        ----------
        sigma : float
            Threshold in robust standard deviations.
        frames : int
            Width of the running median, in frames.
        """
        hdr = self[0].header
        if "Replaced temporal outliers." in hdr.get("COMMENT", []):
            logger.warning("Temporal outliers were already replaced.")
            return
        logger.info("Replacing temporal outliers")
        science = self["SCIENCE"].data.astype(float)
        background = np.zeros(science.shape)
        if "BACKGROUND" in self:
            background = self.sky_model()
        residual = science - background
        running = running_median(residual, frames)
        deviation = residual - running
        scale = 1.4826 * np.median(np.abs(deviation), axis=0)
        threshold = sigma * np.where(scale > 0, scale, np.inf)
        outliers = np.abs(deviation) > threshold
        science[outliers] = (running + background)[outliers]
        self["SCIENCE"].data = science
        hdr["NOUTLIER"] = (
            int(outliers.sum()),
            "temporal outliers replaced in SCIENCE",
        )
        hdr["COMMENT"] = "Replaced temporal outliers."

    def __to_l2__(self):
        return NIRDALevel2HDUList(self)


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "NIRDA")
            & (h[0].header.get("PFCLASS") == "NIRDALevel2HDUList")
        )
    )
)
class NIRDALevel2HDUList(NIRDALevel1HDUList):
    filename = FORMATSDIR + "nirda/level2_nirda.xlsx"
    level = 2

    def _trace_geometry(self, unmasked, masked, box_width=BOX_WIDTH):
        """Trace center per row and the rows between the TRACE_BAND
        wavelengths.

        The trace is a quadratic fit to the flux-weighted centroids
        (`trace_center`) of the band rows with at least a fifth of their
        median flux and no masked pixel near the column found by
        `trace_column`.

        Parameters
        ----------
        unmasked : np.ndarray
            Sky-subtracted median image (rows, columns), zero at masked
            pixels.
        masked : np.ndarray of bool
            (rows, columns).
        box_width : float
            Width of the box that measures the flux of each row [columns].

        Returns
        -------
        center : np.ndarray
            Trace column per row, in the subarray.
        in_band : np.ndarray of bool
            Rows between the TRACE_BAND wavelengths.
        """
        n_rows, n_columns = unmasked.shape
        wavelength = self["WAVELENGTH_SOLUTION"].data["wavelength"]
        band = (wavelength > TRACE_BAND[0]) & (wavelength < TRACE_BAND[1])
        in_band = band.copy()
        approximate = self._trace_prior()
        if band.any():
            column = trace_column(unmasked, approximate, band)
            if np.isfinite(column):
                approximate = column
        rough = box_weights(np.full(n_rows, approximate), box_width, n_columns)
        rough_spectrum = (unmasked * rough).sum(axis=1)
        if band.any():
            band &= rough_spectrum > 0.2 * np.median(rough_spectrum[band])
        # Masked pixels would pull the centroids of their rows aside.
        window = (
            np.abs(np.arange(n_columns) - approximate) <= CENTROID_HALF_WIDTH
        )
        band &= ~masked[:, window].any(axis=1)
        return trace_center(unmasked, approximate, band), in_band

    def steady_frames(self, image, masked, box_width=BOX_WIDTH):
        """Frames that pass the Level 3 SETTLING and POINTING tests, on which
        the telegraph-pixel mask (`noisy_pixels`) is measured.

        A pointing excursion moves the trace pixels by many times their
        noise, so over all frames they look like telegraph pixels. On
        TOI-544b 2026-11-22 11:03, an excursion in the first 40 frames
        flagged 8298 pixels and left 31 rows of the 0.9 to 1.6 um band
        without flux; on the steady frames, 1 pixel is flagged.

        The tests run before the telegraph mask exists, on ``image`` with
        the ``masked`` pixels left out, in a ``box_width`` box about the
        trace (`_trace_geometry`) over the band rows. A frame is steady
        from ``MASK_SETTLING_MINUTES`` after the first frame, when the
        flux-weighted column of the box's positive pixels is within
        ``MASK_MAX_OFFSET`` of its median and the spectrum's shift along
        the rows (`dispersion_shift`) is within ``MASK_MAX_OFFSET`` too.
        The mask uses the differences of consecutive steady frames
        (`frame_differences`). With fewer than ``MIN_MASK_FRAMES`` of them
        (long excursions, short files), the frames of the
        ``MIN_MASK_FRAMES`` consecutive pairs nearest the median pointing
        are used, settling or not; files with fewer pairs use all frames.
        The median pointing is set by the majority of the frames, so an
        excursion in a minority of them cannot set the mask.

        Parameters
        ----------
        image : np.ndarray
            Sky-subtracted frames (frames, rows, columns).
        masked : np.ndarray of bool
            Pixels left out (rows, columns), such as `quality_mask`.
        box_width : float
            Width of the box [columns].

        Returns
        -------
        np.ndarray of bool
            Frames to use (frames).
        """
        n_frames, n_rows, n_columns = image.shape
        unmasked = np.where(masked, 0, np.median(image, axis=0))
        center, in_band = self._trace_geometry(unmasked, masked, box_width)
        rows = in_band if in_band.any() else np.ones(n_rows, bool)
        weights = box_weights(center, box_width, n_columns) * ~masked
        weights[~rows] = 0
        positive = np.clip(image, 0, None)
        with np.errstate(invalid="ignore", divide="ignore"):
            column = np.einsum(
                "frc,rc,c->f", positive, weights, np.arange(n_columns)
            ) / np.einsum("frc,rc->f", positive, weights)
        spectra = np.einsum("frc,rc->fr", image, weights)
        shift = dispersion_shift(spectra[:, rows])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            offset = np.fmax(
                np.abs(column - np.nanmedian(column)), np.abs(shift)
            )
        offset = np.where(np.isfinite(offset), offset, np.inf)
        settled = np.ones(n_frames, bool)
        if "TIME" in self:
            time = np.asarray(self["TIME"].data, float)
            settled = (time - time.min()) * 1440 >= MASK_SETTLING_MINUTES
        steady = settled & (offset < MASK_MAX_OFFSET)
        pairs = steady[1:] & steady[:-1]
        if pairs.sum() >= min(MIN_MASK_FRAMES, n_frames - 1):
            return steady
        pair_offset = np.fmax(offset[1:], offset[:-1])
        closest = np.argsort(pair_offset, kind="stable")[:MIN_MASK_FRAMES]
        logger.info(
            f"{pairs.sum()} pairs of steady NIRDA frames; the telegraph mask "
            f"uses the {len(closest)} pairs with the smallest pointing "
            "offsets."
        )
        steady = np.zeros(n_frames, bool)
        steady[closest] = True
        steady[closest + 1] = True
        return steady

    def extract_spectra(
        self,
        aperture="lobes",
        box_width=BOX_WIDTH,
        lobe_dt=None,
        lobe_margin=LOBE_MARGIN,
    ):
        """Optimal and aperture spectra of the target in every frame.

        The trace is a quadratic fit to the flux-weighted centroids of the
        median SCIENCE minus BACKGROUND image (`trace_center`) over the rows
        between 0.9 and 1.6 um with at least a fifth of their median flux,
        near the column found by `trace_column`. Pixels flagged in QUALITY
        (`quality_mask`) and telegraph pixels (`noisy_pixels`, measured with
        `noise_model` on the `steady_frames`) are masked.
        The residual background per row (`background_residual`) is removed
        from the median image before its spatial profile is measured
        (`spatial_profile`), so the profile holds only the star.

        The optimal flux weights each pixel by the profile over the
        variance of `noise_model` (`optimal_weights`, Horne 1986), with
        masked pixels at zero weight. Each frame has its own profile,
        shrunk toward the profile of the median image by the noise of the
        frame profiles (`frame_profiles`): a bright star's profile follows
        the pointing jitter, a faint star's stays that of the file. Rows
        whose masked pixels hold more than ``MAX_FILLED_FRACTION`` of the
        profile are NaN.

        The aperture flux sums a box with fractional edges, centered on the
        trace in each row. With ``aperture="lobes"`` the box width follows
        wavelength and keeps both PSF lobes (`lobe_widths`: the lobe
        separation plus ``lobe_margin`` lobe widths beyond each lobe center
        at mirror dT ``lobe_dt``); with ``aperture="box"`` it is
        ``box_width`` columns wide. Masked pixels are filled from the rows
        above and below, or from the spatial profile (`fill_masked`). Rows
        where filled pixels carry more than ``MAX_FILLED_FRACTION`` of the
        box flux are NaN.

        The trace position and width in each frame are measured on the
        filled image, from the positive pixels of the box in the extracted
        rows: the flux-weighted column (as the pipeline's ``dx``) and the
        rms of the columns about the fitted trace, after removing the
        frame's mean offset from it. The shift along the rows is that of
        the aperture spectrum between 0.9 and 1.6 um (`dispersion_shift`).

        The guard band (`guard_flux`, 7 to 12 columns from the trace) shows
        the light of a neighbor next to the trace; its flux over the
        aperture flux, summed over the rows between 0.9 and 1.6 um, is
        ``contamination``. A clean star has its own PSF wings there.

        Parameters
        ----------
        aperture : {"lobes", "box"}
            Aperture of ``aperture_flux``.
        box_width : float
            Width of the fixed box [columns], also used to locate the trace
            and for every row when no row has a wavelength.
        lobe_dt : float, optional
            Mirror temperature difference of the lobe aperture [K]; default
            the in-flight 99th percentile (2.7 K).
        lobe_margin : float

        Returns
        -------
        dict
            ``flux`` (optimal) and ``aperture_flux`` (frames, rows)
            [ct/s]; per row, ``row`` (detector row), ``wavelength`` [um]
            (WAVELENGTH_SOLUTION), ``column`` (trace center, detector
            column), ``aperture_width`` [columns], ``filled`` (fraction of
            the box flux in filled pixels), ``masked`` (fraction of the
            profile in masked pixels), ``background_residual``
            [ct/s/pixel] and ``guard`` (guard-band flux over the median
            aperture flux); per frame, ``centroid_column`` (detector
            column), ``row_shift`` [rows] and ``width`` [columns]; and
            ``contamination``, ``noise`` (a and b of `noise_model`),
            ``shrink_weight`` (median `frame_profiles` weight in the profile
            core) and the settings ``aperture``, ``lobe_dt`` [K] and
            ``lobe_margin``.
        """
        if aperture not in ("lobes", "box"):
            raise ValueError(f"Unknown aperture `{aperture}`.")
        hdr = self[0].header
        image = self["SCIENCE"].data.astype(float) - self.sky_model()
        n_rows, n_columns = image.shape[1:]
        masked = np.zeros((n_rows, n_columns), bool)
        if "QUALITY" in self:
            masked = quality_mask(self["QUALITY"].data)
        # With fewer than 3 frames the noise cannot be measured; equal
        # variances weight the pixels by the profile.
        noise = (1.0, 0.0)
        if len(image) >= 3:
            steady = self.steady_frames(image, masked, box_width)
            noise = noise_model(image, steady)
            masked |= noisy_pixels(image, noise=noise, frames=steady)
        median = np.median(image, axis=0)
        unmasked = np.where(masked, 0, median)

        wavelength = self["WAVELENGTH_SOLUTION"].data["wavelength"]
        center, in_band = self._trace_geometry(unmasked, masked, box_width)

        residual = background_residual(median, center, masked)
        star = median - np.nan_to_num(residual)[:, None]
        profile = spatial_profile(star, center, masked)

        # Optimal flux, with each frame's profile shrunk toward the file's.
        profiles, shrink = frame_profiles(
            image - np.nan_to_num(residual)[None, :, None],
            profile,
            center,
            masked,
            noise,
        )
        flux = np.zeros(image.shape[:2])
        for index, frame in enumerate(image):
            optimal = optimal_weights(median, profiles[index], masked, noise)
            flux[index] = (np.where(optimal > 0, frame, 0) * optimal).sum(
                axis=1
            )
        with np.errstate(invalid="ignore", divide="ignore"):
            masked_fraction = (profile * masked).sum(axis=1) / profile.sum(
                axis=1
            )
        # NaN fractions (rows without a profile) compare False.
        flux[:, ~(masked_fraction <= MAX_FILLED_FRACTION)] = np.nan
        core = profile > 0.05
        with np.errstate(invalid="ignore", divide="ignore"):
            row_shrink = (shrink * core).sum(axis=1) / core.sum(axis=1)
        shrink_weight = (
            float(np.nanmedian(row_shrink[in_band]))
            if (np.isfinite(row_shrink[in_band]).any())
            else 0.0
        )

        # Aperture flux.
        if lobe_dt is None:
            lobe_dt = lobe_reference()[1].to_value(u.K)
        if aperture == "lobes":
            widths = lobe_widths(wavelength, lobe_dt, lobe_margin, box_width)
        else:
            widths = np.full(n_rows, float(box_width))
        weights = box_weights(center, widths, n_columns)
        filled = fill_masked(image, masked & (profile > 0), profile)
        in_box = (weights * profile).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            fraction = (weights * profile * masked).sum(axis=1) / in_box
        valid = fraction <= MAX_FILLED_FRACTION
        aperture_flux = np.where(
            valid[None], (filled * weights[None]).sum(axis=2), np.nan
        )

        # Neighbor light in the guard band, relative to the aperture flux.
        guard = guard_flux(star, center, masked)
        aperture_median = np.median(aperture_flux, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            guard_fraction = guard / aperture_median
        summed = in_band & valid & np.isfinite(guard)
        contamination = np.nan
        if summed.any() and aperture_median[summed].sum() > 0:
            contamination = float(
                guard[summed].sum() / aperture_median[summed].sum()
            )

        trace = np.where(
            ((weights > 0) & valid[:, None])[None],
            np.clip(np.nan_to_num(filled), 0, None),
            0.0,
        )
        total = np.where(
            trace.sum(axis=(1, 2)) > 0, trace.sum(axis=(1, 2)), np.nan
        )
        columns = np.arange(n_columns)
        offset = columns[None, :] - center[:, None]
        mean_offset = (trace * offset[None]).sum(axis=(1, 2)) / total
        variance = (
            trace * (offset[None] - mean_offset[:, None, None]) ** 2
        ).sum(axis=(1, 2)) / total
        return dict(
            flux=flux,
            aperture_flux=aperture_flux,
            row=hdr["ROISTRTY"] + np.arange(n_rows),
            wavelength=np.asarray(wavelength, float),
            column=hdr["ROISTRTX"] + center,
            aperture_width=widths,
            filled=fraction,
            masked=masked_fraction,
            background_residual=residual,
            guard=guard_fraction,
            centroid_column=hdr["ROISTRTX"]
            + (trace * columns).sum(axis=(1, 2)) / total,
            row_shift=dispersion_shift(aperture_flux[:, in_band]),
            width=np.sqrt(variance),
            contamination=contamination,
            noise=noise,
            shrink_weight=shrink_weight,
            aperture=aperture,
            lobe_dt=float(lobe_dt),
            lobe_margin=float(lobe_margin),
        )
