# Third-party
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.time import Time

from . import FORMATSDIR, NIRDAPRF, NIRDAReference, logger
from .fits import PandoraHDUList
from .io import register_hdulist

# from .scene import get_NIRDA_scene
from .utils import convert_time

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
        indexes * hdr["FRMTIME"] * u.millisecond
    )


def get_nirda_read_mid_times(hdr):
    """Middle of each read: its frame start time plus half a frame."""
    return get_nirda_frame_times(hdr) + hdr["FRMTIME"] * u.millisecond / 2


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
            drop_time = hdr["DROPS1"] * hdr["FRMTIME"] / 1000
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
        exptime = get_nirda_ramp_times(hdr).reshape(shape[:-2]) * (
            hdr["FRMTIME"] * u.millisecond
        ).to(u.second)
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
            t = self["TIME"].data[:, :, 0]
            i = self["INTEGRATION"].data[:, :, 0]
            if hdr["GRPSAVGD"] == 1:
                exptime = self["EXPTIME"].data[:, :, 0]
                d = self["SCIENCE"].data[:, :, 0].astype(float)
            elif hdr["GRPSAVGD"] == 0:
                exptime = self["EXPTIME"].data.mean(axis=2)
                d = self["SCIENCE"].data.astype(float).mean(axis=2)
        elif hdr["READS"] > 1:
            if hdr["GRPSAVGD"] == 1:
                # Can not fowler sample
                raise ValueError("No groups or reads to fowler sample.")
            elif hdr["GRPSAVGD"] == 0:
                i = self["INTEGRATION"].data[:, 0, :]
                exptime = self["EXPTIME"].data[:, 0, :]
                t = self["TIME"].data[:, 0, :]
                d = self["SCIENCE"].data.astype(float)[:, 0, :]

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

    def difference_sample(self, linearize=True):
        """Rates from each pair of consecutive resultants.

        Parameters
        ----------
        linearize : bool
            Correct the classical nonlinearity (`_linearize`).
        """
        if self.collapsed:
            return self
        if not self.fixed:
            self = self.fix()
        logger.info("Difference sampling data.")
        hdr = self[0].header
        shape = self["SCIENCE"].data.shape
        # Each difference is stamped at the midpoint of its two resultants.
        resultant_time = self["TIME"].data
        if (hdr["READS"] > 1) & (hdr["GRPSAVGD"] == 0):
            a = np.ones((shape[0], shape[1], shape[2] - 1), bool)
            d = np.diff(self["SCIENCE"].data.astype(float), axis=2)[a]
            t = ((resultant_time[:, :, :-1] + resultant_time[:, :, 1:]) / 2)[a]
            exptime = np.diff(self["EXPTIME"].data, axis=2)[a]
            ramp = self["EXPTIME"].data
            ramp_sum = (ramp[:, :, :-1] + ramp[:, :, 1:])[a]
            i = self["INTEGRATION"].data[:, :, 1:][a]
        elif hdr["GRPS"] > 1:
            a = np.ones((shape[0], shape[1] - 1, shape[2]), bool)
            d = np.diff(self["SCIENCE"].data.astype(float), axis=1)[a]
            t = ((resultant_time[:, :-1, :] + resultant_time[:, 1:, :]) / 2)[a]
            exptime = np.diff(self["EXPTIME"].data, axis=1)[a]
            ramp = self["EXPTIME"].data
            ramp_sum = (ramp[:, :-1, :] + ramp[:, 1:, :])[a]
            i = self["INTEGRATION"].data[:, 1:, :][a]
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
            return get_nirda_ramp_times(hdr).reshape(shape[:-2]) * (
                hdr["FRMTIME"] * u.millisecond
            ).to(u.second)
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
        noise); every row keeps background pixels.
        """
        d = self["SCIENCE"].data
        sky = self.bkg_aperture.copy()
        sky[:, :2] = False
        sky[:, -2:] = False
        thumb = np.median(d, axis=0)
        row_residual = thumb - np.nanmedian(
            np.where(sky, thumb, np.nan), axis=1, keepdims=True
        )
        sigma = 1.4826 * np.nanmedian(
            np.abs(np.where(sky, row_residual, np.nan))
        )
        bkgaper = sky & (row_residual < 5 * sigma)
        return np.nanmedian(np.where(bkgaper, d, np.nan), axis=2)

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
        background = np.zeros(science.shape[:2])
        if "BACKGROUND" in self:
            background = self["BACKGROUND"].data
        background = np.broadcast_to(background[:, :, None], science.shape)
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
