"""Static sky shape of a NIRDA subarray, as a correction to BACKGROUND.

The NIRDA BACKGROUND (frame, row) is the median of each row's sky pixels. It
follows the sky in time but assumes the sky is flat along the row. Where it
is not (the halo of a bright planet, scattered light), the median differs
from the sky under the target trace: under Saturn's halo the Titan methane
bands came out 30 to 55% too faint. This module fits a low-order polynomial
to the sky of the time-median image near the trace and returns the
correction, the fitted sky minus the row median of the median image. The
sky of frame t is ``BACKGROUND[t][:, None] + BACKGROUND_SHAPE``.

Sky pixels used in the fit are outside the scene apertures and the expected
trace, unflagged, not clipped as sources, more than ``WING_DISTANCE``
columns from a masked pixel (the apertures leave out the faint PSF wings)
and within ``NIRDA_WINDOW`` columns of the trace. The degree is chosen by
cross-validation on rows averaged in blocks of ``ROW_BIN``: fitted to the
sky beyond ``NEAR_DISTANCE``, each degree predicts the sky just outside the
wing zone, and the lowest degree within ``DEGREE_TOLERANCE`` of the best
error wins. Each row's final fit pools the ``ROW_HALF`` rows on each side.

The correction is applied only when the best degree predicts the near sky
``MIN_GAIN`` times better than a flat row (degree 0); otherwise it is zero
and the sky is BACKGROUND alone. A correction computed file by file changes
by 0.1 to 3 ct/s/pixel between the files of a visit even on a flat sky, and
on a bright star 0.1 ct/s/pixel moves the white flux by 200 ppm.
"""

# Third-party
import numpy as np

from .utils import grow_mask

__all__ = ["nirda_sky_model", "nirda_sky_correction"]

# Sky pixels further than this from a fit, in robust standard deviations of
# the median image, are sources (other stars, unmodeled PSF wings).
CLIP_SIGMA = 5.0
CLIP_ITERATIONS = 5
# Sky pixels this close to a masked pixel [columns] hold PSF wings and are
# left out of the fit. Larger values leave too few columns near the trace to
# follow a steep gradient (the Saturn halo of Titan).
WING_DISTANCE = 2
# Sky pixels in this distance range [columns] are the "near" sky that the
# far sky predicts in the cross-validation.
NEAR_DISTANCE = (3, 6)
# A higher degree must predict the near sky this much better. A degree that
# changes between the files of a visit makes the sky under the trace jump,
# so the margin is wide: Titan improves by 25 to 47% per degree, flat skies
# by less than 20%.
DEGREE_TOLERANCE = 1.3
DEGREES = (0, 1, 2, 3)
# Smallest gain (degree-0 error over the best error) that applies the
# correction: 1.08 to 1.51 on the flat skies of HD 209458 (68 files), 4.7 on
# Titan under Saturn's halo.
MIN_GAIN = 2.0
# Columns beyond the trace half width used for the sky, and the half width
# of the trace about its expected column.
NIRDA_WINDOW = 20
TRACE_HALF_WIDTH = 6
# Rows averaged for the degree choice, and rows on each side pooled in the
# final fit of a row: single rows are too noisy to see a gradient of
# 0.05 ct/s/pix per column.
ROW_BIN = 8
ROW_HALF = 3


def _scaled(x, low, high):
    return (x - (low + high) / 2) / max((high - low) / 2, 1)


def _fit(columns, values, degree, low, high):
    """Polynomial coefficients in scaled column, or None."""
    if len(values) < degree + 3:
        return None
    return np.polynomial.polynomial.polyfit(
        _scaled(columns, low, high), values, degree
    )


def _evaluate(coefficients, columns, low, high):
    return np.polynomial.polynomial.polyval(
        _scaled(columns, low, high), coefficients
    )


def _row_distance(masked):
    """Column distance of every pixel to the nearest masked pixel of its
    row (inf for rows without one)."""
    columns = np.arange(masked.shape[1])
    distance = np.full(masked.shape, np.inf)
    for row in range(masked.shape[0]):
        where = np.where(masked[row])[0]
        if len(where):
            distance[row] = np.abs(columns[:, None] - where[None]).min(axis=1)
    return distance


def _clip(median, usable, top, low, high):
    """Pixels further than CLIP_SIGMA from a per-row fit of degree `top`,
    grown by one pixel."""
    n_rows, n_columns = median.shape
    columns = np.arange(n_columns)
    clipped = np.zeros_like(usable)
    for _ in range(CLIP_ITERATIONS):
        model = np.full(median.shape, np.nan)
        for row in range(n_rows):
            use = usable[row] & ~clipped[row]
            coefficients = _fit(columns[use], median[row, use], top, low, high)
            if coefficients is not None:
                model[row] = _evaluate(coefficients, columns, low, high)
        residual = median - model
        good = usable & ~clipped & np.isfinite(residual)
        if good.sum() < 10:
            break
        sigma = 1.4826 * np.median(
            np.abs(residual[good] - np.median(residual[good]))
        )
        new = usable & (np.abs(residual) > CLIP_SIGMA * sigma)
        new = grow_mask(new, 1) & usable
        if not (new & ~clipped).any():
            break
        clipped |= new
    return clipped


def _cross_validate(median, usable, near, degrees, low, high):
    """Root mean square error [ct/s/pix] of each degree predicting the near
    sky from the far sky, on rows averaged in blocks of ROW_BIN."""
    n_rows, n_columns = median.shape
    columns = np.arange(n_columns)
    errors = {degree: [] for degree in degrees}
    for first in range(0, n_rows, ROW_BIN):
        block = slice(first, first + ROW_BIN)
        count = usable[block].sum(axis=0)
        enough = count >= max(ROW_BIN // 2, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = (
                np.where(usable[block], median[block], 0).sum(axis=0) / count
            )
        is_near = enough & (near[block].sum(axis=0) * 2 >= count)
        is_far = enough & ~is_near
        if is_near.sum() < 2:
            continue
        for degree in degrees:
            coefficients = _fit(
                columns[is_far], profile[is_far], degree, low, high
            )
            if coefficients is None:
                continue
            errors[degree].extend(
                profile[is_near]
                - _evaluate(coefficients, columns[is_near], low, high)
            )
    return {
        degree: float(np.sqrt(np.mean(np.square(values))))
        for degree, values in errors.items()
        if len(values)
    }


def nirda_sky_model(median, sky, sources, center, degrees=DEGREES):
    """Fitted sky of a NIRDA median image near the target trace.

    Parameters
    ----------
    median : numpy.ndarray
        Time-median image (rows, columns) [ct/s/pix].
    sky : numpy.ndarray of bool
        Candidate sky pixels (outside the apertures, unflagged).
    sources : numpy.ndarray of bool
        Pixels in any scene aperture (APERTURE not 0).
    center : float
        Expected trace column, from the pointing (extended targets such as
        moons have no catalog star, so no aperture).
    degrees : tuple of int
        Polynomial degrees compared.

    Returns
    -------
    model : numpy.ndarray
        Fitted sky (rows, columns) [ct/s/pix]; NaN outside the window and
        in rows without enough sky.
    usable : numpy.ndarray of bool
        Sky pixels used in the fit.
    info : dict
        ``degree``, ``rms`` per degree [ct/s/pix], ``gain`` (degree-0
        error over the best error), ``window`` (first and last column) and
        ``clipped`` pixel count.
    """
    n_rows, n_columns = median.shape
    columns = np.arange(n_columns)
    if not np.isfinite(center):
        center = n_columns / 2
    low = int(max(np.floor(center - TRACE_HALF_WIDTH - NIRDA_WINDOW), 0))
    high = int(
        min(np.ceil(center + TRACE_HALF_WIDTH + NIRDA_WINDOW), n_columns - 1)
    )
    in_window = (columns >= low) & (columns <= high)
    trace = np.abs(columns - center) <= TRACE_HALF_WIDTH
    usable = sky & np.isfinite(median) & (in_window & ~trace)[None, :]
    clipped = _clip(median, usable, max(degrees), low, high)

    distance = _row_distance(sources | clipped | trace[None, :])
    usable &= ~clipped & (distance > WING_DISTANCE)
    near = usable & (distance <= NEAR_DISTANCE[1])
    rms = _cross_validate(median, usable, near, degrees, low, high)
    degree, gain = 0, 1.0
    if rms:
        best = min(rms.values())
        degree = min(d for d in rms if rms[d] <= DEGREE_TOLERANCE * best)
        if best > 0 and 0 in rms:
            gain = rms[0] / best

    model = np.full(median.shape, np.nan)
    grid = np.broadcast_to(columns, median.shape)
    for row in range(n_rows):
        pool = slice(max(row - ROW_HALF, 0), row + ROW_HALF + 1)
        use = usable[pool]
        coefficients = _fit(
            grid[pool][use], median[pool][use], degree, low, high
        )
        if coefficients is not None:
            model[row, in_window] = _evaluate(
                coefficients, columns[in_window], low, high
            )
    info = dict(
        degree=int(degree),
        rms=rms,
        gain=float(gain),
        window=(low, high),
        clipped=int(clipped.sum()),
    )
    return model, usable, info


def nirda_sky_correction(median, sky, row_sky, sources, center):
    """BACKGROUND_SHAPE: the fitted sky minus the row median of the median
    image, zero where there is no fit, and zero everywhere when the gain is
    below MIN_GAIN (then ``degree`` is set to 0).

    Parameters
    ----------
    median, sky, sources, center
        As `nirda_sky_model`.
    row_sky : numpy.ndarray of bool
        Pixels of the BACKGROUND row median.

    Returns
    -------
    correction : numpy.ndarray
        (rows, columns) [ct/s/pix].
    info : dict
        As `nirda_sky_model`, plus ``n_sky`` (pixels used).
    """
    model, usable, info = nirda_sky_model(median, sky, sources, center)
    info["n_sky"] = int(usable.sum())
    if info["gain"] < MIN_GAIN:
        info["degree"] = 0
        return np.zeros(median.shape), info
    row_median = np.nanmedian(np.where(row_sky, median, np.nan), axis=1)
    correction = np.nan_to_num(model - row_median[:, None])
    return correction, info
