# Standard library
import warnings
from datetime import timedelta

# Third-party
import astropy.units as u
import gaiaoffline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import Distance, SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from pandoraref import __version__ as prversion

from . import FORMATSDIR, VISDAPRF, VISDAReference, __version__, logger
from .fits import PandoraHDUList
from .io import register_hdulist
from .report import ReportMixins
from .reshape import array_to_panels, panels_to_array, panels_to_cube
from .processing import full_reference_image
from .utils import grow_mask

# from .scene import get_VISDA_scene, get_VISDAFFI_scene

__all__ = [
    "VISDAFFILevel0HDUList",
    "VISDAFFILevel1HDUList",
    "VISDALevel0HDUList",
    "VISDALevel1HDUList",
    "VISDALevel2HDUList",
]


# =============================================================================
# Target photometry
# =============================================================================
# Circle radii [pix].
APERTURE_RADII = (10, 12, 15)
# Bad pixels farther than this from the star [pix] are left out of the
# masked apertures with their 8 neighbors; nearer ones are kept, since
# leaving them out makes the flux follow the jitter.
MASK_BAD_BEYOND = 9.0
# Half width [pix] of the window of the star's centroid and moments.
CENTROID_RADIUS = 12.0
# Core fractions: flux within these radii [pix] over the flux within
# CORE_OUTER [pix] of each frame's centroid.
CORE_RADII = (3, 5, 8)
CORE_OUTER = 15
# Captured fraction: flux in the circle of this radius [pix] at the
# median position over the flux within CORE_OUTER of each frame's centroid.
CAPTURE_RADIUS = 12
# Half size [pix] of the target's pixel stamp (33 x 33), for pixel-level
# decorrelation.
STAMP_HALF = 16
# Distance [pix] from the predicted position searched for the star.
SEARCH_RADIUS = 15.0
# Pixels added around the APERTURE target pixels for FLUX_A.
APERTURE_GROW = 2
# Field ROIs: a star is detected when the peak of the median image,
# smoothed over 5 x 5 pixels, is this many times the noise of that smoothed
# image; sky pixels are farther than FIELD_SKY_RADIUS [pix] from the star;
# the brightest catalog star (onboard STAR_TABLE, or Gaia DR3 without it)
# within CATALOG_MATCH_RADIUS [pix] is the field star.
DETECTION_SIGMA = 10.0
FIELD_SKY_RADIUS = 15.0
CATALOG_MATCH_RADIUS = 10.0


def circle_weights(shape, row, column, radius):
    """Circle of ``radius`` around (``row``, ``column``) with soft edges:
    each pixel weighs clip(radius + 0.5 - distance, 0, 1), so the flux
    changes smoothly with the center.

    Returns
    -------
    np.ndarray
        ``shape``.
    """
    rows, columns = np.mgrid[: shape[0], : shape[1]]
    distance = np.hypot(rows - row, columns - column)
    return np.clip(radius + 0.5 - distance, 0, 1)


def windowed_centroids(
    cube, row, column, radius=CENTROID_RADIUS, iterations=3, threshold=0.05
):
    """Flux-weighted centroid of each frame within ``radius`` of a moving
    center.

    Pixels below ``threshold`` times the frame's peak in the window weigh
    zero, so sky noise does not pull the centroid. The center starts at
    (``row``, ``column``) and moves to the centroid ``iterations`` times.

    Parameters
    ----------
    cube : np.ndarray
        Background-subtracted (frames, rows, columns).

    Returns
    -------
    rows, columns : np.ndarray
        Centroid per frame.
    """
    n_frames = len(cube)
    rows = np.full(n_frames, float(row))
    columns = np.full(n_frames, float(column))
    grid_rows, grid_columns = np.mgrid[: cube.shape[1], : cube.shape[2]]
    for _ in range(iterations):
        distance = np.hypot(
            grid_rows[None] - rows[:, None, None],
            grid_columns[None] - columns[:, None, None],
        )
        values = np.where(distance < radius, cube, 0.0)
        peak = values.max(axis=(1, 2), keepdims=True)
        weights = np.where(values > threshold * peak, values, 0.0)
        total = weights.sum(axis=(1, 2))
        good = total > 0
        total = np.where(good, total, 1)
        rows = np.where(
            good, (weights * grid_rows).sum(axis=(1, 2)) / total, rows
        )
        columns = np.where(
            good, (weights * grid_columns).sum(axis=(1, 2)) / total, columns
        )
    return rows, columns


def locate_star(image, row, column, search_radius=SEARCH_RADIUS):
    """Star near (``row``, ``column``) in a background-subtracted median
    image: the brightest pixel of the image smoothed over 5 x 5 pixels
    within ``search_radius``, then its windowed centroid.

    Returns
    -------
    row, column : float
    """
    smooth = smooth_image(image)
    rows, columns = np.mgrid[: image.shape[0], : image.shape[1]]
    search = np.hypot(rows - row, columns - column) < search_radius
    if not search.any():
        search[:] = True
    peak = np.unravel_index(
        np.argmax(np.where(search, smooth, -np.inf)), image.shape
    )
    star_rows, star_columns = windowed_centroids(image[None], *peak)
    return float(star_rows[0]), float(star_columns[0])


def circle_photometry(cube, bad, star, radii=APERTURE_RADII):
    """Flux of a star in circles around its median position, in every
    frame.

    The star's centroid in each frame (`windowed_centroids`, starting at
    ``star``) ignores flagged pixels farther than ``MASK_BAD_BEYOND`` from
    it, since hot ones would pull it. The circles (`circle_weights`) are
    centered on the median centroid. Each radius gives two fluxes: ``r``
    leaves out flagged pixels farther than ``MASK_BAD_BEYOND`` from the
    star, with their 8 neighbors; ``u`` keeps every pixel. The shape of the
    star in each frame (`psf_moments`, `core_fractions`) is measured about
    its centroid, also without those flagged pixels.

    Parameters
    ----------
    cube : np.ndarray
        Background-subtracted (frames, rows, columns).
    bad : np.ndarray of bool
        Flagged pixels (rows, columns).
    star : tuple of float
        Approximate row and column of the star.
    radii : sequence of int
        Circle radii [pix].

    Returns
    -------
    dict
        Per frame: ``flux_r<radius>`` and ``flux_u<radius>``;
        ``centroid_row`` and ``centroid_column``; ``width``, ``elongation``
        and ``skew``; ``core<radius>``; ``captured`` (flux in the
        ``CAPTURE_RADIUS`` circle) and ``edge`` (flux on the outer ring of
        pixels), both over the flux within ``CORE_OUTER`` of the centroid.
        ``row`` and ``column``: the center of the circles. Positions are in
        ``cube``.
    """
    shape = cube.shape[1:]
    grid_rows, grid_columns = np.mgrid[: shape[0], : shape[1]]

    def far_from(row, column):
        distance = np.hypot(grid_rows - row, grid_columns - column)
        return bad & (distance > MASK_BAD_BEYOND)

    clean = np.where(far_from(*star), 0.0, cube)
    rows, columns = windowed_centroids(clean, *star)
    row, column = float(np.median(rows)), float(np.median(columns))
    usable = ~grow_mask(far_from(row, column), diagonal=True)
    photometry = {}
    for radius in radii:
        weights = circle_weights(shape, row, column, radius)
        photometry[f"flux_r{radius}"] = (cube * (weights * usable)).sum(
            axis=(1, 2)
        )
        photometry[f"flux_u{radius}"] = (cube * weights).sum(axis=(1, 2))
    photometry["centroid_row"] = rows
    photometry["centroid_column"] = columns
    photometry.update(psf_moments(clean, rows, columns))
    photometry.update(core_fractions(clean, rows, columns))
    # Pointing and ROI-edge losses, relative to the flux within CORE_OUTER
    # of each frame's centroid.
    near = frame_distances(shape, rows, columns) < CORE_OUTER
    within = (clean * near).sum(axis=(1, 2))
    captured = circle_weights(shape, row, column, CAPTURE_RADIUS)
    ring = np.ones(shape, bool)
    ring[1:-1, 1:-1] = False
    photometry["captured"] = (clean * captured).sum(axis=(1, 2)) / within
    photometry["edge"] = (clean * (near & ring)).sum(axis=(1, 2)) / within
    photometry["row"] = row
    photometry["column"] = column
    return photometry


def frame_distances(shape, rows, columns):
    """Distance of every pixel from each frame's (``rows``, ``columns``):
    (frames, ``shape[0]``, ``shape[1]``)."""
    grid_rows, grid_columns = np.mgrid[: shape[0], : shape[1]]
    return np.hypot(
        grid_rows[None] - np.asarray(rows)[:, None, None],
        grid_columns[None] - np.asarray(columns)[:, None, None],
    )


def psf_moments(cube, rows, columns, radius=CENTROID_RADIUS, threshold=0.05):
    """Second moments of the star about each frame's centroid, within
    ``radius``, from the pixels above ``threshold`` times the frame's peak
    (as `windowed_centroids`).

    Returns
    -------
    dict
        Per frame: ``width`` (square root of the trace [pix]),
        ``elongation`` ((row variance - column variance) / trace) and
        ``skew`` (2 covariance / trace).
    """
    rows, columns = np.asarray(rows), np.asarray(columns)
    distance = frame_distances(cube.shape[1:], rows, columns)
    values = np.where(distance < radius, cube, 0.0)
    peak = values.max(axis=(1, 2), keepdims=True)
    weights = np.where(values > threshold * peak, values, 0.0)
    grid_rows, grid_columns = np.mgrid[: cube.shape[1], : cube.shape[2]]
    d_row = grid_rows[None] - rows[:, None, None]
    d_column = grid_columns[None] - columns[:, None, None]
    total = np.maximum(weights.sum(axis=(1, 2)), 1e-12)
    var_row = (weights * d_row**2).sum(axis=(1, 2)) / total
    var_column = (weights * d_column**2).sum(axis=(1, 2)) / total
    covariance = (weights * d_row * d_column).sum(axis=(1, 2)) / total
    trace = np.maximum(var_row + var_column, 1e-12)
    return dict(
        width=np.sqrt(trace),
        elongation=(var_row - var_column) / trace,
        skew=2 * covariance / trace,
    )


def core_fractions(cube, rows, columns, radii=CORE_RADII, outer=CORE_OUTER):
    """Flux within each of ``radii`` of each frame's centroid over the
    flux within ``outer`` (the concentration of the PSF, which follows
    focus).

    Returns
    -------
    dict
        ``core<radius>`` per frame.
    """
    distance = frame_distances(cube.shape[1:], rows, columns)
    total = (cube * (distance < outer)).sum(axis=(1, 2))
    return {
        f"core{radius}": (cube * (distance < radius)).sum(axis=(1, 2)) / total
        for radius in radii
    }


def cutout(array, row, column, half, fill):
    """Square cut-out of the last two axes of ``array``, 2 ``half`` + 1
    pixels wide, about the pixel nearest (``row``, ``column``); ``fill``
    beyond the array.

    Returns
    -------
    stamp : np.ndarray
        (..., 2 half + 1, 2 half + 1).
    corner : tuple of int
        Row and column in ``array`` of the stamp's first pixel.
    """
    size = 2 * half + 1
    row0, column0 = int(round(row)) - half, int(round(column)) - half
    stamp = np.full((*array.shape[:-2], size, size), fill, array.dtype)
    low = (max(row0, 0), max(column0, 0))
    high = (
        min(row0 + size, array.shape[-2]),
        min(column0 + size, array.shape[-1]),
    )
    if high[0] > low[0] and high[1] > low[1]:
        stamp[
            ...,
            low[0] - row0 : high[0] - row0,
            low[1] - column0 : high[1] - column0,
        ] = array[..., low[0] : high[0], low[1] : high[1]]
    return stamp, (row0, column0)


def smooth_image(image):
    """Mean of each pixel's 5 x 5 neighborhood (zero beyond the edges)."""
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(image, 2), (5, 5)
    )
    return windows.mean(axis=(2, 3))


def detect_star(image, threshold=DETECTION_SIGMA):
    """Brightest star of a background-subtracted median image, if any.

    Parameters
    ----------
    image : np.ndarray
        (rows, columns), zero at bad pixels.
    threshold : float
        Least peak of the smoothed image (`smooth_image`) over its robust
        noise.

    Returns
    -------
    tuple of float or None
        Row, column and significance; None without a star.
    """
    smooth = smooth_image(image)
    level = np.median(smooth)
    noise = 1.4826 * np.median(np.abs(smooth - level))
    significance = (smooth.max() - level) / noise if noise > 0 else 0.0
    if significance < threshold:
        return None
    peak = np.unravel_index(np.argmax(smooth), image.shape)
    row, column = locate_star(image, *peak, search_radius=1)
    return row, column, float(significance)


def sky_background(cube, bad, row, column, radius=FIELD_SKY_RADIUS):
    """Sky level of each frame: the median of the pixels farther than
    ``radius`` from the star at (``row``, ``column``), unflagged, and less
    than 5 robust sigma above the sky in the median image (other sources).

    Returns
    -------
    np.ndarray
        Per frame.
    """
    rows, columns = np.mgrid[: cube.shape[1], : cube.shape[2]]
    sky = (np.hypot(rows - row, columns - column) > radius) & ~bad
    median = np.median(cube, axis=0)
    residual = median - np.median(median[sky])
    sigma = 1.4826 * np.median(np.abs(residual[sky]))
    sky &= residual < 5 * sigma
    return np.median(cube[:, sky], axis=1)


def gaia_field_catalog(gaia, wcs, time, corners, size):
    """Gaia DR3 stars on the field ROIs, placed on the detector with the
    file's WCS: the field catalog of files without an onboard STAR_TABLE.

    Positions move with each star's proper motion and parallax from the
    Gaia epoch (2016.0) to ``time``. Stars without a G magnitude, or more
    than ``CATALOG_MATCH_RADIUS`` beyond every ROI, are left out.

    Parameters
    ----------
    gaia : pandas.DataFrame
        Gaia DR3 cone search (`gaiaoffline`, magnitudes): ``ra``, ``dec``,
        ``pmra``, ``pmdec``, ``parallax``, ``radial_velocity`` and
        ``phot_g_mean_mag``.
    wcs : astropy.wcs.WCS
        Detector WCS (column, row).
    time : astropy.time.Time
        Observation time.
    corners : list of tuple
        Detector (row, column) of each ROI's first pixel.
    size : int
        ROI side [pix].

    Returns
    -------
    np.ndarray
        (stars, 5): detector row and column, RA and Dec [deg], G magnitude.
    """
    gaia = gaia[np.isfinite(np.asarray(gaia["phot_g_mean_mag"], float))]
    if not len(gaia):
        return np.zeros((0, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coords = SkyCoord(
            ra=np.asarray(gaia["ra"], float) * u.deg,
            dec=np.asarray(gaia["dec"], float) * u.deg,
            pm_ra_cosdec=gaia["pmra"].fillna(0).values * u.mas / u.year,
            pm_dec=gaia["pmdec"].fillna(0).values * u.mas / u.year,
            obstime=Time.strptime("2016", "%Y"),
            distance=Distance(
                parallax=gaia["parallax"].fillna(0).values * u.mas,
                allow_negative=True,
            ),
            radial_velocity=gaia["radial_velocity"].fillna(0).values
            * u.km
            / u.s,
        ).apply_space_motion(time)
    column, row = wcs.world_to_pixel(coords)
    margin = CATALOG_MATCH_RADIUS
    on_roi = np.zeros(len(row), bool)
    for row0, column0 in corners:
        on_roi |= (
            (row > row0 - margin)
            & (row < row0 + size + margin)
            & (column > column0 - margin)
            & (column < column0 + size + margin)
        )
    return np.column_stack(
        [
            row,
            column,
            coords.ra.deg,
            coords.dec.deg,
            np.asarray(gaia["phot_g_mean_mag"], float),
        ]
    )[on_roi]


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "VISDA")
            & ("FRMPCOAD" in h[0].header)
            & ("PFCLASS" not in h[0].header)
        )
    )
)
class VISDALevel0HDUList(ReportMixins, PandoraHDUList):
    filename = FORMATSDIR + "visda/level0_visda.xlsx"
    reference = VISDAReference
    prf = VISDAPRF
    level = 0
    instrument = "VISDA"

    def fix(self):
        for hdu in ["TIME", "EXPTIME"]:
            if hdu in self:
                self.pop(hdu)

        self.append(
            fits.ImageHDU(
                self.time.jd,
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
                self.exptime.value,
                name="EXPTIME",
                header=fits.Header([("UNIT", "second", "Exposure time unit")]),
            )
        )
        self["SCIENCE"].header["UNIT"] = "ct"
        self[0].header["FIXED"] = True
        logger.info("Rearranged VISDA file.")
        return self

    @property
    def nframes(self):
        return self[0].header["NUMPCOAD"]

    @property
    def ncoadds(self):
        return self[0].header["FRMPCOAD"]

    @property
    def frame_time(self):
        return self.read_time * self.ncoadds

    @property
    def time(self):
        if "TIME" not in self:
            dt = timedelta(seconds=self.frame_time.to(u.second).value)
            # Middle of each co-add.
            return self.start_time + ((np.arange(self.nframes) + 0.5) * dt)
        else:
            return Time(self["TIME"].data, format="jd")

    @property
    def exptime(self):
        if "EXPTIME" not in self:
            return np.ones(self.nframes) * self.frame_time.to(u.second)
        else:
            return u.Quantity(
                self["EXPTIME"].data, unit=self["EXPTIME"].header["UNIT"]
            )

    def split(self, idxs=None):
        if idxs is None:
            idxs = np.arange(0, self.nROI)
        ndim = np.ndim(idxs)
        idxs = np.atleast_1d(idxs)
        # if self[0].header["NUMSTARS"] == 1:
        #     raise ValueError("Can not split, contains only one ROI.")
        pri = self[0].copy()
        pri.header["NUMSTARS"] = 1
        hdulists = []
        for tdx in idxs:
            im1 = fits.ImageHDU(
                self.data_list[:, tdx, :, :], header=self[1].header[10:]
            )
            tab1 = fits.TableHDU(self[2].data[[tdx]], header=self[2].header)
            hdulist = fits.HDUList([pri, im1, tab1, *self[3:]])
            hdulist = self.__class__(hdulist, validate=False, warn=False)
            hdulists.append(hdulist)
        if ndim == 0:
            return hdulists[0]
        return hdulists

    def split_target(self):
        return self.split(self._central_target_index)

    @property
    def border(self):
        numSubFrms = int(np.ceil(np.sqrt(self.nROI)))
        dims = (numSubFrms * self.ROI_size[0], numSubFrms * self.ROI_size[1])
        shape = (self[1].header["NAXIS2"], self[1].header["NAXIS1"])
        return shape[1] != dims[0]

    @property
    def ROI_corners(self):
        roistrtx = self[0].header["ROISTRTX"]
        roistrty = self[0].header["ROISTRTY"]
        return [
            (y + roistrty, x + roistrtx)
            for x, y in Table(self["ROI_TABLE"].data).to_pandas().values
        ]

    @property
    def ROI_size(self):
        return (self[0].header["STARDIMS"], self[0].header["STARDIMS"])

    @property
    def nROI(self):
        return self[0].header["NUMSTARS"]

    @property
    def frmpcoad(self):
        return self[0].header["FRMPCOAD"]

    @property
    def data_cube(self):
        return panels_to_cube(
            self[1].data, nROI=self.nROI, ROI_size=self.ROI_size
        )

    @property
    def data_list(self):
        return panels_to_array(
            self[1].data, nROI=self.nROI, ROI_size=self.ROI_size
        )

    @property
    def list_row(self):
        row = np.asarray(
            [r + np.arange(self.ROI_size[0]) for r, _ in self.ROI_corners]
        )
        row = row[:, :, None] * np.ones((1, *self.ROI_size), dtype=int)
        return row

    @property
    def list_column(self):
        column = np.asarray(
            [c + np.arange(self.ROI_size[1]) for _, c in self.ROI_corners]
        )
        column = column[:, None, :] * np.ones((1, *self.ROI_size), dtype=int)
        return column

    @property
    def panel_row(self):
        if "ROI_TABLE" in self:
            R = array_to_panels(
                self.list_row.astype(float), border=self.border
            )
            R[self.border_mask] = np.nan
            return R
        return np.arange(
            self[0].header["ROISTRTY"],
            self[0].header["ROISTRTY"] + self[0].header["ROISIZEY"],
        )[:, None] * np.ones(self[0].header["ROISIZEX"], dtype=int)

    @property
    def panel_column(self):
        if "ROI_TABLE" in self:
            C = array_to_panels(
                self.list_column.astype(float), border=self.border
            )
            C[self.border_mask] = np.nan
            return C
        return (
            np.arange(
                self[0].header["ROISTRTX"],
                self[0].header["ROISTRTX"] + self[0].header["ROISIZEX"],
            )[None, :]
            * np.ones(self[0].header["ROISIZEY"], dtype=int)[:, None]
        )

    @property
    def _central_target_index(self):
        if self.wcs is not None:
            x, y = self.wcs.world_to_pixel(self.coord)
        else:
            x, y = 1024, 1024
        idx = np.argmin(
            np.hypot(
                np.asarray(self.ROI_corners)[:, 0] + self.ROI_size[0] / 2 - y,
                np.asarray(self.ROI_corners)[:, 1] + self.ROI_size[0] / 2 - x,
            )
        )
        if self.wcs is not None:
            yc, xc = self.ROI_corners[idx]
            if not (
                (x > (xc - 5))
                & (x < (xc + self.ROI_size[0] + 5))
                & (y > (yc - 5))
                & (y < (yc + self.ROI_size[1] + 5))
            ):
                # In the May to July 2026 files the onboard ROIs often
                # sit on brighter field stars and leave out the target.
                raise ValueError(
                    "Can not find target ROI: no ROI holds the target's WCS "
                    f"position, column {float(x):.1f}, row {float(y):.1f}."
                )
        return idx

    @property
    def border_mask(self):
        ex = int(self.border)
        num_stars = self.nROI
        num_sub_frames = int(np.ceil(np.sqrt(num_stars)))
        shape = self.ROI_size[0]
        mask = np.ones(
            (
                num_sub_frames * (shape + ex) + ex,
                num_sub_frames * (shape + ex) + ex,
            ),
            dtype=bool,
        )

        star = 0
        while star < num_stars:
            for i in range(num_sub_frames):
                yStrt = (num_sub_frames - (i + 1)) * (shape + ex) + ex
                for j in range(num_sub_frames):
                    xStrt = j * (shape + ex) + ex
                    mask[yStrt : yStrt + shape, xStrt : xStrt + shape] = False
                    star += 1
        return mask

    def plot_data(self, ax=None, idx=0, **kwargs):
        if ax is None:
            _, ax = plt.subplots(dpi=250, facecolor="white")
        d = self["science"].data[idx]
        k = d != 0
        vmin = kwargs.pop("vmin", np.nanpercentile(d[k], 1))
        vmax = kwargs.pop("vmax", np.nanpercentile(d[k], 1) + 100)
        im = ax.pcolormesh(d, vmin=vmin, vmax=vmax, **kwargs)
        ax.set(
            aspect="equal",
            title=f"{self[0].header['targ_id']} {self.start_time.isot}",
            xlabel="Panel Column",
            ylabel="Panel Row",
        )
        plt.colorbar(im, ax=ax)
        # ax.margins(0)
        return ax

    def describe(self):
        keys = [
            "NUMSTARS",
            "TARG_ID",
            "TARG_RA",
            "TARG_DEC",
            "FRMSREQD",
            "FRMSCLCT",
            "NUMSTARS",
            "STARDIMS",
            "NUMPCOAD",
            "FRMPCOAD",
        ]

        hdr = self[0].header
        df = pd.DataFrame(
            np.asarray([hdr.cards[key] for key in keys]),
            columns=["Key", "Value", "Comment"],
        ).set_index("Key")
        return df

    def get_report_materials(self):
        return [
            lambda ax=None: self.plot_data(ax=ax),
            lambda ax=None: self.plot_astrometry(ax=ax),
            None,
            lambda ax=None: self.plot_description(ax=ax),
        ]

    def __to_l1__(self):
        return VISDALevel1HDUList(self)


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "VISDA")
            & (h[0].header.get("PFCLASS") == "VISDALevel1HDUList")
        )
    )
)
class VISDALevel1HDUList(VISDALevel0HDUList):
    filename = FORMATSDIR + "visda/level1_visda.xlsx"
    level = 1

    # def get_scene(self):
    #     hdr = self[0].header
    #     return get_VISDA_scene(
    #         time_jd=self.sequence_start_time.jd,
    #         ra=hdr["TARG_RA"],
    #         dec=hdr["TARG_DEC"],
    #         roll=hdr["TARG_RLL"],
    #         ROI_corners=tuple(self.ROI_corners),
    #         ROI_size=self.ROI_size,
    #     )

    # def _get_aperture_and_catalog(self, scene):
    #     cataloghdu = scene.get_catalog_hdu()
    #     df = Table(cataloghdu.data).to_pandas()
    #     (
    #         aper,
    #         df["contamination"],
    #         df["completeness"],
    #         df["total_in_aperture"],
    #     ) = scene.get_all_apertures()
    #     hdr = fits.Header(
    #         [
    #             fits.Card(*c)
    #             for c in [
    #                 (
    #                     "IMSIZE0",
    #                     scene.prf.imshape[0],
    #                     "Size of the full detector image in ROW",
    #                 ),
    #                 (
    #                     "IMCRNR0",
    #                     scene.prf.imcorner[0],
    #                     "Corner of the image in ROW.",
    #                 ),
    #                 (
    #                     "IMSIZE1",
    #                     scene.prf.imshape[1],
    #                     "Size of the full detector image in COLUMN",
    #                 ),
    #                 (
    #                     "IMCRNR1",
    #                     scene.prf.imcorner[1],
    #                     "Corner of the image in COLUMN.",
    #                 ),
    #             ]
    #         ]
    #     )
    #     aperturehdu = fits.CompImageHDU(
    #         data=array_to_panels(
    #             aper if aper.ndim == 4 else aper[:, None, :, :],
    #             border=self.border,
    #         ).astype(np.int16),
    #         name="APERTURE",
    #         header=hdr,
    #     )
    #     cataloghdu = fits.convenience.table_to_hdu(Table.from_pandas(df))
    #     cataloghdu.header["EXTNAME"] = "CATALOG"
    #     return aperturehdu, cataloghdu

    # def _append_scene_extensions(self):
    #     scene = self.get_scene()
    #     self.append(fits.ImageHDU(self.panel_row, name="PIXEL_ROW"))
    #     self.append(fits.ImageHDU(self.panel_column, name="PIXEL_COLUMN"))
    #     aperturehdu, cataloghdu = self._get_aperture_and_catalog(scene)
    #     self.append(cataloghdu)
    #     self.append(scene.get_prf_hdu())
    #     modelhdu = scene.get_model_hdu()
    #     self.append(
    #         fits.ImageHDU(
    #             array_to_panels(
    #                 (
    #                     modelhdu.data
    #                     if modelhdu.data.ndim == 3
    #                     else modelhdu.data[None, :, :]
    #                 ),
    #                 border=self.border,
    #             ),
    #             header=modelhdu.header[8:],
    #             name="MODEL_IMAGE",
    #         )
    #     )
    #     self.append(aperturehdu)
    #     logger.info("Appended scene extensions")

    @property
    def aperture(self):
        if "APERTURE" not in self:
            raise KeyError("No APERTURE extension available")
        aper = self["APERTURE"].data & 2 == 2
        bkg = self["APERTURE"].data & 4 == 0
        return aper & bkg

    @property
    def bkg_aperture(self):
        if "APERTURE" not in self:
            raise KeyError("No APERTURE extension available")
        return (self["APERTURE"].data == 0) & (self["QUALITY"].data == 0)

    def get_bkg(self):
        d = self["SCIENCE"].data
        thumb = np.median(d, axis=0)
        thumb -= np.ma.median(np.ma.masked_array(thumb, self.aperture))
        thumb /= 1.486 * np.ma.median(
            np.ma.masked_array(
                np.hypot(*np.gradient(thumb * np.sqrt(2))), self.aperture
            )
        )
        bkgaper = (thumb < 5) & (self.bkg_aperture)
        return np.nanmedian(self["SCIENCE"].data[:, bkgaper], axis=1)

    def field_hdus(self, target_index):
        """Level 2 extensions of the field ROIs (all but the target's) that
        hold a detected star, calibrated like the target ROI.

        Each ROI is bias subtracted (times FRMPCOAD) and divided by EXPTIME;
        QUALITY is the pandoraref bad-pixel map. The star is the brightest
        source of the median image (`detect_star`); the sky of each frame is
        measured away from it (`sky_background`). The brightest star of the
        field catalog (`field_catalog`) within ``CATALOG_MATCH_RADIUS`` of
        the star gives its catalog position and magnitude; the FIELD_TABLE
        card ``CATSRC`` names the catalog.

        Parameters
        ----------
        target_index : int
            ROI of the target, left out.

        Returns
        -------
        list of astropy.io.fits HDUs
            FIELD_SCIENCE (roi, frame, row, column) [ct/s], FIELD_QUALITY
            (roi, row, column), FIELD_BACKGROUND (roi, frame) [ct/s/pixel]
            and FIELD_TABLE (one row per ROI); empty without a field star.
        """
        size = self.ROI_size[0]
        counts = self.data_list
        exptime = self.exptime.to(u.s).value[:, None, None]
        bias = full_reference_image(self.reference, "bias") * self.frmpcoad
        bad_pixel = full_reference_image(self.reference, "bad_pixel")
        catalog, catalog_source = self.field_catalog()

        science, quality, background, table = [], [], [], []
        for roi, (row0, column0) in enumerate(self.ROI_corners):
            if roi == target_index:
                continue
            window = (slice(row0, row0 + size), slice(column0, column0 + size))
            rate = (counts[:, roi].astype(float) - bias[window]) / exptime
            bad = bad_pixel[window] != 0
            median = np.median(rate, axis=0)
            median -= np.median(median[~bad])
            star = detect_star(np.where(bad, 0.0, median))
            if star is None:
                logger.info(f"No star detected in field ROI {roi}.")
                continue
            row, column, significance = star
            distance = np.hypot(
                catalog[:, 0] - (row0 + row),
                catalog[:, 1] - (column0 + column),
            )
            # RA, Dec, magnitude and distance of the matched catalog star:
            # the brightest one near the star, which is the brightest source
            # of its ROI.
            matched = np.full(4, np.nan)
            near = np.flatnonzero(distance <= CATALOG_MATCH_RADIUS)
            if len(near):
                best = near[np.argmin(catalog[near, 4])]
                matched = (*catalog[best, 2:], distance[best])
            science.append(rate)
            quality.append(bad_pixel[window])
            background.append(sky_background(rate, bad, row, column))
            table.append(
                (
                    roi,
                    row0,
                    column0,
                    row0 + row,
                    column0 + column,
                    min(row, column, size - 1 - row, size - 1 - column),
                    significance,
                    *matched,
                )
            )
        if not table:
            return []

        field_science = fits.CompImageHDU(
            np.asarray(science), name="FIELD_SCIENCE"
        )
        field_science.header["UNIT"] = "ct / s"
        field_quality = fits.CompImageHDU(
            np.asarray(quality), name="FIELD_QUALITY"
        )
        field_background = fits.CompImageHDU(
            np.asarray(background), name="FIELD_BACKGROUND"
        )
        field_background.header["UNIT"] = "ct / s"
        # Name, format and unit of each FIELD_TABLE column, in the order of
        # the rows above.
        columns = [
            ("ROI", "K", None),
            ("ROISTRTY", "K", "pix"),
            ("ROISTRTX", "K", "pix"),
            ("STARROW", "D", "pix"),
            ("STARCOL", "D", "pix"),
            ("EDGEDIST", "D", "pix"),
            ("DETSIG", "D", None),
            ("CATRA", "D", "deg"),
            ("CATDEC", "D", "deg"),
            ("CATMAG", "D", None),
            ("CATDIST", "D", "pix"),
        ]
        field_table = fits.BinTableHDU.from_columns(
            [
                fits.Column(name=name, format=form, unit=unit, array=value)
                for (name, form, unit), value in zip(columns, zip(*table))
            ],
            name="FIELD_TABLE",
        )
        field_table.header["TARGROI"] = (target_index, "ROI of the target")
        field_table.header["CATSRC"] = (
            catalog_source,
            "catalog of CATRA, CATDEC, CATMAG",
        )
        return [field_science, field_quality, field_background, field_table]

    def field_catalog(self):
        """Catalog stars of the field ROIs, to identify the field stars.

        The onboard STAR_TABLE lists the stars the flight software found,
        with their measured detector position and onboard catalog RA, Dec
        and magnitude (about Gaia G + 0.13). The March 2026 files have no
        STAR_TABLE; their catalog is Gaia DR3 (`gaia_field_catalog`, from
        the offline Gaia catalog), placed on the detector with the file's
        WCS, with G magnitudes. Where both exist, the matched stars agree
        within 0.3 arcsec and the WCS positions lie 2 to 3 pixels rms from
        the onboard ones.

        Returns
        -------
        catalog : np.ndarray
            (stars, 5): detector row and column, RA and Dec [deg],
            magnitude.
        source : str
            ``STAR_TABLE`` or ``GAIA_DR3``.
        """
        hdr = self[0].header
        if "STAR_TABLE" in self:
            # STAR_TABLE is an ASCII table, whose columns cannot be read
            # from an empty selection, so the columns are read first.
            stars = self["STAR_TABLE"].data
            catalog = np.column_stack(
                [
                    np.asarray(stars[name], float)
                    for name in (
                        "yCen",
                        "xCen",
                        "CatalogRA",
                        "CatalogDec",
                        "CatalogMag",
                    )
                ]
            )[np.asarray(stars["CatalogStar"]) == 1]
            catalog[:, 0] += hdr["ROISTRTY"]
            catalog[:, 1] += hdr["ROISTRTX"]
            return catalog, "STAR_TABLE"

        wcs = self.wcs
        if wcs is None:
            raise ValueError(
                "VISDA file without STAR_TABLE: the Gaia field catalog needs "
                "the WCS (`_append_wcs`)."
            )
        logger.info("No STAR_TABLE: field stars are matched to Gaia DR3.")
        size = self.ROI_size[0]
        # The cone holds every ROI corner, CATALOG_MATCH_RADIUS beyond.
        margin = CATALOG_MATCH_RADIUS
        corners = np.asarray(self.ROI_corners, float)
        rows, columns = [], []
        for row0, column0 in corners:
            for row in (row0 - margin, row0 + size + margin):
                for column in (column0 - margin, column0 + size + margin):
                    rows.append(row)
                    columns.append(column)
        center = wcs.pixel_to_world(np.mean(columns), np.mean(rows))
        radius = np.max(
            wcs.pixel_to_world(columns, rows).separation(center).deg
        )
        with gaiaoffline.Gaia(photometry_output="magnitude") as gaia:
            stars = gaia.conesearch(center.ra.deg, center.dec.deg, radius)
        catalog = gaia_field_catalog(
            stars.reset_index(drop=True),
            wcs,
            self.start_time,
            self.ROI_corners,
            size,
        )
        return catalog, "GAIA_DR3"

    def __to_l2__(self):
        return VISDALevel2HDUList(self)


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "VISDA")
            & (h[0].header.get("PFCLASS") == "VISDALevel2HDUList")
        )
    )
)
class VISDALevel2HDUList(VISDALevel1HDUList):
    filename = FORMATSDIR + "visda/level2_visda.xlsx"
    level = 2

    def aperture_photometry(self, radii=APERTURE_RADII):
        """Flux of the target in circles around its median position, in
        every frame.

        The star is found in the median of SCIENCE minus BACKGROUND near
        the VECTORS position (`locate_star`); the circles (`circle_weights`)
        are centered on the median of its per-frame centroids
        (`windowed_centroids`; `circle_photometry`). Each radius gives two
        fluxes: ``r`` leaves out QUALITY-flagged pixels farther than
        ``MASK_BAD_BEYOND`` from the star, with their 8 neighbors; ``u``
        keeps every pixel. ``a`` is the
        flux in the APERTURE target pixels (`aperture`, from the scene
        model) grown by ``APERTURE_GROW`` pixels, every pixel kept; NaN if
        that aperture is empty.

        Parameters
        ----------
        radii : sequence of int
            Circle radii [pix].

        Returns
        -------
        dict
            ``flux_r<radius>``, ``flux_u<radius>`` and ``flux_a`` per frame
            [ct/s]; the per-frame centroids and shape of
            `circle_photometry`; ``row`` and ``column``, the position of the
            circles; ``aperture_pixels``, the size of the ``a`` aperture.
            Positions are detector pixels.
        """
        hdr = self[0].header
        cube = (
            self["SCIENCE"].data.astype(float)
            - self["BACKGROUND"].data[:, None, None]
        )
        shape = cube.shape[1:]
        predicted = (shape[0] / 2, shape[1] / 2)
        if "VECTORS" in self:
            vectors = self["VECTORS"].data
            predicted = (
                np.nanmedian(vectors["posy"]) - hdr["ROISTRTY"],
                np.nanmedian(vectors["posx"]) - hdr["ROISTRTX"],
            )
        star = locate_star(np.median(cube, axis=0), *predicted)
        bad = np.zeros(shape, bool)
        if "QUALITY" in self:
            bad = self["QUALITY"].data != 0
        photometry = circle_photometry(cube, bad, star, radii)
        aperture = grow_mask(self.aperture, APERTURE_GROW)
        photometry["flux_a"] = (
            cube[:, aperture].sum(axis=1)
            if aperture.any()
            else np.full(len(cube), np.nan)
        )
        photometry["aperture_pixels"] = int(aperture.sum())
        for key in ("row", "centroid_row"):
            photometry[key] += hdr["ROISTRTY"]
        for key in ("column", "centroid_column"):
            photometry[key] += hdr["ROISTRTX"]
        return photometry

    def target_stamp(self, row, column, half=STAMP_HALF):
        """Pixels of SCIENCE minus BACKGROUND, and their QUALITY, in a
        square about the pixel nearest a detector position (for
        pixel-level decorrelation).

        Parameters
        ----------
        row, column : float
            Detector position, e.g. the circle center of
            `aperture_photometry`.
        half : int
            Half size of the square [pix].

        Returns
        -------
        dict
            ``stamp`` (frames, 2 half + 1, 2 half + 1) [ct/s], NaN beyond
            the ROI; ``quality`` (2 half + 1, 2 half + 1), 0 beyond the
            ROI; ``row`` and ``column``, the detector position of the
            first pixel.
        """
        hdr = self[0].header
        cube = (
            self["SCIENCE"].data.astype(float)
            - self["BACKGROUND"].data[:, None, None]
        )
        roi_row, roi_column = row - hdr["ROISTRTY"], column - hdr["ROISTRTX"]
        stamp, (row0, column0) = cutout(
            cube, roi_row, roi_column, half, np.nan
        )
        quality = np.zeros(cube.shape[1:], np.uint16)
        if "QUALITY" in self:
            quality = np.asarray(self["QUALITY"].data, np.uint16)
        quality, _ = cutout(quality, roi_row, roi_column, half, 0)
        return dict(
            stamp=stamp,
            quality=quality,
            row=row0 + hdr["ROISTRTY"],
            column=column0 + hdr["ROISTRTX"],
        )

    def field_photometry(self, radii=APERTURE_RADII):
        """Flux of each field star (FIELD_TABLE) in circles around its
        median position, in every frame, measured like the target's
        circles (`circle_photometry` on FIELD_SCIENCE minus
        FIELD_BACKGROUND, starting at the FIELD_TABLE position).

        Parameters
        ----------
        radii : sequence of int
            Circle radii [pix].

        Returns
        -------
        dict or None
            The per-frame values of `circle_photometry` (frames, field
            ROIs), fluxes in ct/s; ``row`` and ``column``, the position of
            each ROI's circles; positions in detector pixels. None without
            field ROIs.
        """
        if "FIELD_TABLE" not in self:
            return None
        table = self["FIELD_TABLE"].data
        cubes = (
            self["FIELD_SCIENCE"].data.astype(float)
            - self["FIELD_BACKGROUND"].data[:, :, None, None]
        )
        measured = []
        for cube, quality, entry in zip(
            cubes, self["FIELD_QUALITY"].data, table
        ):
            star = (
                entry["STARROW"] - entry["ROISTRTY"],
                entry["STARCOL"] - entry["ROISTRTX"],
            )
            photometry = circle_photometry(cube, quality != 0, star, radii)
            for key in ("row", "centroid_row"):
                photometry[key] += entry["ROISTRTY"]
            for key in ("column", "centroid_column"):
                photometry[key] += entry["ROISTRTX"]
            measured.append(photometry)
        return {
            key: np.stack([m[key] for m in measured], axis=-1)
            for key in measured[0]
        }


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "VISDA")
            & ("FRMPCOAD" not in h[0].header)
            & ("PFCLASS" not in h[0].header)
        )
    )
)
class VISDAFFILevel0HDUList(ReportMixins, PandoraHDUList):
    filename = FORMATSDIR + "visda/level0-ffi_visda.xlsx"
    reference = VISDAReference
    prf = VISDAPRF
    level = 0
    instrument = "VISDA"

    def fix(self):
        for hdu in ["TIME", "EXPTIME"]:
            if hdu in self:
                self.pop(hdu)

        self.append(
            fits.ImageHDU(
                self.time.jd,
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
                self.exptime.value,
                name="EXPTIME",
                header=fits.Header([("UNIT", "second", "Exposure time unit")]),
            )
        )
        self["SCIENCE"].header["UNIT"] = "COUNTS"
        self[0].header["FIXED"] = True
        logger.info("Rearranged VISDA file.")
        return self

    def to_level1(self, upcast=True, **kwargs):
        if self.level >= 1:
            raise ValueError("This is a Level 1 Product.")
        new = self.copy()
        new = new.fix()

        new[0].header["PFSOFTV"] = __version__
        new[0].header["PRSOFTV"] = prversion
        new[0].header["PFCLASS"] = new.__class__.__name__.replace(
            f"{self.level}", f"{self.level + 1}"
        )
        new[0].header["PFTIME"] = (
            Time.now().isot,
            "Pandora DPC Processing Time",
        )
        if upcast:
            new = new.__to_l1__()
        return new

    def to_level2(self, upcast=True, **kwargs):
        if self.level == 0:
            raise ValueError(
                "This is a Level 0 Product, convert to Level 1 first."
            )

        if self.level >= 2:
            raise ValueError("This is a Level 2 Product.")
        new = self.copy()
        new._append_quality()
        new._subtract_bias()
        new[0].header["PFSOFTV"] = __version__
        new[0].header["PRSOFTV"] = prversion
        new[0].header["PFCLASS"] = new.__class__.__name__.replace(
            f"{self.level}", f"{self.level + 1}"
        )
        new[0].header["PFTIME"] = (
            Time.now().isot,
            "Pandora DPC Processing Time",
        )
        if upcast:
            new = new.__to_l2__()
        return new

    @property
    def nframes(self):
        return self[0].header["FRMSCLCT"]

    @property
    def frame_time(self):
        return self.read_time * self.ncoadds

    @property
    def time(self):
        if "TIME" not in self:
            dt = timedelta(seconds=self.frame_time.to(u.second).value)
            # Middle of each co-add.
            return self.start_time + ((np.arange(self.nframes) + 0.5) * dt)
        else:
            return Time(self["TIME"].data, format="jd")

    @property
    def exptime(self):
        if "EXPTIME" not in self:
            return np.ones(self.nframes) * self.frame_time.to(u.second)
        else:
            return u.Quantity(
                self["EXPTIME"].data, unit=self["EXPTIME"].header["UNIT"]
            )

    def plot_data(self, ax=None, **kwargs):
        if ax is None:
            _, ax = plt.subplots()
        d = self["science"].data[0]
        k = d != 0
        vmin = kwargs.pop("vmin", np.nanpercentile(d[k], 1))
        vmax = kwargs.pop("vmax", np.nanpercentile(d[k], 1) + 100)
        im = ax.pcolormesh(d, vmin=vmin, vmax=vmax, **kwargs)
        ax.set(
            aspect="equal",
            title=f"{self[0].header['targ_id']} {self.start_time.isot}",
            xlabel="Column",
            ylabel="Row",
        )
        plt.colorbar(im, ax=ax)
        # ax.margins(0)
        return ax

    def describe(self):
        keys = [
            "TARG_ID",
        ]

        hdr = self[0].header
        df = pd.DataFrame(
            np.asarray([hdr.cards[key] for key in keys]),
            columns=["Key", "Value", "Comment"],
        ).set_index("Key")
        return df

    def get_report_materials(self):
        return [
            lambda ax=None: self.plot_data(ax=ax),
            None,
            None,
            lambda ax=None: self.plot_description(ax=ax),
        ]

    def __to_l1__(self):
        return VISDAFFILevel1HDUList(self)

    @property
    def ncoadds(self):
        return 1


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "VISDA")
            & (h[0].header.get("PFCLASS") == "VISDAFFILevel1HDUList")
        )
    )
)
class VISDAFFILevel1HDUList(VISDAFFILevel0HDUList):
    filename = FORMATSDIR + "visda/level1-ffi_visda.xlsx"
    level = 1

    # def get_scene(self):
    #     hdr = self[0].header
    #     imcorner = (hdr["ROISTRTY"], hdr["ROISTRTX"])
    #     imshape = (hdr["ROISIZEY"], hdr["ROISIZEX"])
    #     return get_VISDAFFI_scene(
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
    #     self.append(
    #         scene.get_aperture_hdu(
    #             SkyCoord(hdr["targ_ra"], hdr["targ_dec"], unit="deg"),
    #             relative_threshold=0.005,
    #             absolute_threshold=50,
    #         )
    #     )
    #     self[0].header["GAIA_ID"] = self["APERTURE"].header["GAIA_ID"]
    #     logger.info("Appended scene extensions")

    def __to_l2__(self):
        return VISDAFFILevel2HDUList(self)


@register_hdulist(
    lambda h: (
        h
        and (
            (h[0].header.get("TELESCOP") == "NASA Pandora")
            & (h[0].header.get("INSTRMNT") == "VISDA")
            & (h[0].header.get("PFCLASS") == "VISDAFFILevel2HDUList")
        )
    )
)
class VISDAFFILevel2HDUList(VISDAFFILevel1HDUList):
    filename = FORMATSDIR + "visda/level2-ffi_visda.xlsx"
    level = 2
