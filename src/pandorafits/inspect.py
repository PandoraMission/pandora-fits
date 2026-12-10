"""Submodule for scoring files for SOC

This file should contain hdulist contained functions that run on Level 1 files only, as the last step in processing to level 2.
If you need to use significant compute to calculate these metrics, talk with Christina first before adding them..!

Here "score" is used to mean any single value metric that describes something about the file. Your function might return multiple scores.

"""

# Standard library
import warnings
from abc import ABC, abstractmethod

# Third-party
import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table

# First-party/Local
from . import logger

__all__ = [
    "BackgroundInspector",
    "PositionOnTargetInspector",
    "TimeOnTargetInspector",
    "DetectorTemperatureInspector",
    "SNRInspector",
    "cadence_durations",
    "typical_spacing",
    "time_within_fraction",
]


def typical_spacing(jd, integration=None):
    """Typical time between cadences, by place within an integration.

    A NIRDA integration with more than 2 groups gives several differences,
    spaced unevenly: the differences within an integration follow each
    other closely, and the reset comes before the next integration. The
    typical spacing after a cadence is therefore the median over the
    cadences at the same place within their integration (one place without
    ``integration``).

    Parameters
    ----------
    jd : np.ndarray
        Cadence times [JD], at least 2.
    integration : np.ndarray, optional
        Integration of each cadence (the NIRDA ``INTEGRATION`` extension).

    Returns
    -------
    place : np.ndarray of int
        Place of each cadence within its integration.
    typical : np.ndarray
        Median spacing after the cadences of each place [minutes].
    """
    jd = np.asarray(jd, float)
    place = np.zeros(len(jd), int)
    if integration is not None and len(integration) == len(jd):
        integration = np.asarray(integration)
        start = np.r_[True, integration[1:] != integration[:-1]]
        first = np.maximum.accumulate(np.where(start, np.arange(len(jd)), 0))
        place = np.arange(len(jd)) - first
    spacing = np.diff(jd) * (24 * 60)
    typical = np.full(place.max() + 1, np.median(spacing))
    for index in range(len(typical)):
        here = spacing[place[:-1] == index]
        if len(here):
            typical[index] = np.median(here)
    return place, typical


def cadence_durations(jd, integration=None):
    """Duration that each cadence stands for [minutes]: the time until the
    next cadence, capped at the typical spacing of its place
    (`typical_spacing`) so that gaps from dropped frames do not count. The
    last cadence gets the typical spacing of its place.

    Parameters
    ----------
    jd : np.ndarray
        Cadence times [JD], at least 2.
    integration : np.ndarray, optional
        Integration of each cadence (NIRDA).

    Returns
    -------
    np.ndarray
        Minutes per cadence.
    """
    place, typical = typical_spacing(jd, integration)
    cap = typical[place]
    spacing = np.diff(np.asarray(jd, float)) * (24 * 60)
    return np.append(np.minimum(spacing, cap[:-1]), cap[-1])


def time_within_fraction(
    jd, distance, threshold, total_minutes, integration=None
):
    """Fraction of an observation that `distance` is below `threshold`.

    Each cadence is weighted by its duration (`cadence_durations`): the
    time until the next cadence, capped at the typical spacing so that gaps
    from dropped frames count against the fraction. NaN distances (e.g. no
    valid pointing) never count as within `threshold`.

    Parameters
    ----------
    jd : np.ndarray
        Cadence times [JD].
    distance : np.ndarray
        Distance at each cadence, in the same units as `threshold`.
    threshold : float
        Maximum distance to count a cadence as within.
    total_minutes : float
        Duration of the observation [minutes].
    integration : np.ndarray, optional
        Integration of each cadence (NIRDA).

    Returns
    -------
    float
        Fraction between 0 and 1.
    """
    if (len(jd) == 0) or (total_minutes <= 0):
        return 0.0
    durations = np.array([total_minutes])
    if len(jd) > 1:
        durations = cadence_durations(jd, integration)
    within_minutes = durations[distance < threshold].sum()
    # The last cadence's assumed duration can overrun the file end time.
    return float(min(within_minutes / total_minutes, 1.0))


class Inspector(ABC):
    """This Abstract Base Class enforces the rules for designing new types of scores.
    You can subclass it to write your own, see below."""

    def __init__(self, hdulist):
        if not isinstance(hdulist, fits.HDUList):
            raise TypeError("You can only score a FITS file")
        if "PFCLASS" not in hdulist[0].header:
            raise TypeError("You can only score a Pandora FITS file")
        if ("level1" not in hdulist[0].header["PFCLASS"].lower()) & (
            "level2" not in hdulist[0].header["PFCLASS"].lower()
        ):
            raise TypeError("You can only score a low level Pandora FITS file")

        self.hdulist = hdulist

    def __call__(self) -> None:
        self.score()

    def score(self) -> None:
        """Add the cards of `calculate` to the primary header. Entries
        that are None (values left out by `card`) are skipped."""

        cards = self.calculate()

        if not isinstance(cards, list):
            raise TypeError(
                "The calculate() method for this score class must return a list"
            )
        cards = [card for card in cards if card is not None]

        if not all(isinstance(card, fits.Card) for card in cards):
            raise TypeError(
                "The calculate() method for this score class must return a list of fits.Card objects"
            )

        self.hdulist[0].header.extend(cards)

    def card(self, keyword, value, comment):
        """A header card, or None when `value` is a NaN or infinite float.

        FITS headers cannot hold such values (astropy refuses them), so the
        card is left out and the value stays missing; a warning names it.

        Parameters
        ----------
        keyword, comment : str
        value : object

        Returns
        -------
        astropy.io.fits.Card or None
        """
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            logger.warning(
                f"{type(self).__name__}: {keyword} is {value}; "
                "the card is left out."
            )
            return None
        return fits.Card(keyword, value, comment)

    @property
    def integration(self):
        """Integration of each cadence (NIRDA ``INTEGRATION``), or None
        when the file has no such per-frame array."""
        if "INTEGRATION" not in self.hdulist:
            return None
        integration = np.asarray(self.hdulist["INTEGRATION"].data).ravel()
        if "VECTORS" in self.hdulist and len(integration) != len(
            self.hdulist["VECTORS"].data
        ):
            return None
        return integration

    @abstractmethod
    def calculate(self) -> list[fits.Card]:
        """Calculate and return FITS header cards."""
        raise NotImplementedError


class BackgroundInspector(Inspector):
    """Scores the background in the file.
    Provides the 10th, 50th, and 90th percentile of the background
    """

    def calculate(self):
        background = np.asarray(self.hdulist["BACKGROUND"].data).ravel()
        background = background[np.isfinite(background)]
        # Without a finite background the cards are left out.
        if len(background) == 0:
            return []
        bkg10, bkg50, bkg90 = np.percentile(background, [10, 50, 90])
        return [
            self.card("BKG10", bkg10, "10th percentile of Background"),
            self.card("BKG50", bkg50, "50th percentile of Background"),
            self.card("BKG90", bkg90, "90th percentile of Background"),
        ]


class PositionOnTargetInspector(Inspector):
    """Scores how on target the file is.

    TCENT10/20/30 are the fraction of the observation that the target was
    within 10/20/30 pixels of the subarray center, using the per-cadence
    target position in the VECTORS extension. Cadences without valid VITL
    pointing count as not centered.

    APCOMP1 is the percentage of target aperture pixels (APERTURE bit 2)
    that the instrument's `aperture` property keeps (0 for an empty
    aperture), and TARGCOMP is whether that exceeds 70%. NIRDA keeps target
    pixels that are good in QUALITY; VISDA keeps target pixels that are not
    contaminated.
    """

    def calculate(self):
        vectors = self.hdulist["VECTORS"].data
        # VECTORS fills posx/posy with the static WCS position when pointing
        # is missing, so mask those cadences out.
        has_pointing = (
            np.isfinite(vectors["avg_ra"])
            & np.isfinite(vectors["avg_dec"])
            & np.isfinite(vectors["avg_rot"])
        )
        center_distance = np.where(
            has_pointing,
            np.hypot(
                vectors["posx"] - self.hdulist.column.mean(),
                vectors["posy"] - self.hdulist.row.mean(),
            ),
            np.nan,
        )
        file_minutes = (
            (self.hdulist.end_time - self.hdulist.start_time)
            .to(u.minute)
            .value
        )
        centered_cards = [
            self.card(
                f"TCENT{threshold}",
                time_within_fraction(
                    vectors["jd"],
                    center_distance,
                    threshold,
                    file_minutes,
                    self.integration,
                ),
                f"Fraction of time target within {threshold} px of center",
            )
            for threshold in [10, 20, 30]
        ]

        apcomp = np.nan_to_num(
            self.hdulist.aperture.sum()
            / (self.hdulist["APERTURE"].data & 2 == 2).sum()
        )
        return [
            self.card(
                "APCOMP1",
                100 * apcomp,
                "Aperture Completeness Metric 1",
            ),
            *centered_cards,
            fits.Card(
                "TARGCOMP",
                apcomp > 0.7,
                "Over 70% of target aperture pixels usable",
            ),
        ]


class TimeOnTargetInspector(Inspector):
    """Scores the amount of time the file was taking data."""

    def calculate(self):
        useable = (
            np.isfinite(self.hdulist["VECTORS"].data["avg_ra"])
            & (
                self.hdulist["VECTORS"].data["jd"]
                > (self.hdulist["VECTORS"].data["jd"][0] + (5 / (24 * 60)))
            )
            & self.hdulist["VECTORS"].data["visda_keepout"]
            & self.hdulist["VECTORS"].data["nirda_keepout"]
            & (self.hdulist["VECTORS"].data["target_sep"] < (10 / 3600))
            & (
                np.abs(
                    (
                        self.hdulist["VECTORS"].data["target_sep"]
                        - np.nanmedian(
                            self.hdulist["VECTORS"].data["target_sep"]
                        )
                    )
                )
                < (10 / 3600)
            )
        )

        k = np.isfinite(self.hdulist["VECTORS"].data["avg_ra"]) & np.isfinite(
            self.hdulist["VECTORS"].data["avg_dec"]
        )
        # Each frame stands for one cadence (e.g. 6.16 s for a 4.74 s NIRDA
        # exposure), so usable time counts cadences. With more than 2
        # groups, the differences of an integration share its cadence.
        jd = self.hdulist["VECTORS"].data["jd"]
        cadence = np.median(self.hdulist["VECTORS"].data["exptime"])
        if len(jd) > 1:
            cadence = typical_spacing(jd, self.integration)[1].mean() * 60
        vitl_jd = jd[k]
        vitl_minutes = 0.0
        if len(vitl_jd):
            vitl_minutes = (vitl_jd[-1] - vitl_jd[0]) * (24 * 60)
        vitl_frames = self.hdulist["VECTORS"].data["vitl_frames_count"].sum()
        vitl_missing = np.nan
        if vitl_frames > 0:
            vitl_missing = (
                self.hdulist["VECTORS"].data["vitl_missing_frames"].sum()
                / vitl_frames
            )

        return [
            fits.Card(
                "SRT_DATE", self.hdulist.start_time.isot, "File Start Date"
            ),
            fits.Card("END_DATE", self.hdulist.end_time.isot, "File End Date"),
            self.card(
                "FILETIME",
                (self.hdulist.end_time - self.hdulist.start_time)
                .to(u.minute)
                .value,
                "Time the file is observed for in minutes",
            ),
            self.card("VITLTIME", vitl_minutes, "Time VITL was on in minutes"),
            self.card(
                "ONTARG",
                100
                * (
                    self.hdulist["VECTORS"].data["target_sep"] < (10 / 3600)
                ).sum()
                / self.hdulist["VECTORS"].header["NAXIS2"],
                "Percentage On Target",
            ),
            self.card(
                "NKEEPOUT",
                100
                * (
                    self.hdulist["VECTORS"].data["nirda_keepout"].sum()
                    / self.hdulist["VECTORS"].header["NAXIS2"]
                ),
                "Percentage of time NIRDA keepout obeyed",
            ),
            self.card(
                "VKEEPOUT",
                100
                * (
                    self.hdulist["VECTORS"].data["visda_keepout"].sum()
                    / self.hdulist["VECTORS"].header["NAXIS2"]
                ),
                "Percentage of time VISDA keepout obeyed",
            ),
            self.card(
                "VITLMISS", vitl_missing, "Fraction of VITL samples missing"
            ),
            fits.Card(
                "TARGTIME",
                cadence / 60 * useable.sum() > 10,
                "Usable Target Time is over 10 minutes",
            ),
        ]


class DetectorTemperatureInspector(Inspector):
    def calculate(self):
        cards = []
        if "TCLDTIP1" in self.hdulist[0].header:
            cards.append(
                fits.Card(
                    "DETTEMP1",
                    self.hdulist[0].header["TCLDTIP1"] < 140,
                    "Cold Tip 1 temperature less than 140K",
                )
            )
        if "TCLDTIP2" in self.hdulist[0].header:
            cards.append(
                fits.Card(
                    "DETTEMP2",
                    self.hdulist[0].header["TCLDTIP2"] < 140,
                    "Cold Tip 2 temperature less than 140K",
                )
            )
        return cards


class SNRInspector(Inspector):
    def calculate(self):
        df = Table(self.hdulist["VECTORS"].data).to_pandas()
        k = np.abs(
            (
                self.hdulist["VECTORS"].data["target_sep"]
                - np.nanmedian(self.hdulist["VECTORS"].data["target_sep"])
            )
        ) < (10 / 3600)
        k &= self.hdulist["VECTORS"].data["target_sep"] < (10 / 3600)
        k &= np.isfinite(self.hdulist["VECTORS"].data["avg_ra"]) & np.isfinite(
            self.hdulist["VECTORS"].data["avg_dec"]
        )
        aperture = self.hdulist.aperture
        if self.hdulist.instrument == "VISDA":
            f = (
                self.hdulist["SCIENCE"].data
                - self.hdulist["BACKGROUND"].data[:, None, None]
            )
            bkg_mad = np.median(
                np.abs(
                    np.diff(f[:, self.hdulist.bkg_aperture], axis=0)
                    / np.sqrt(2)
                )
            )
            a = aperture & (np.median(f, axis=0) > bkg_mad * 10)
            lc = f[:, a].sum(axis=1)
        else:
            f = (
                self.hdulist["SCIENCE"].data
                - self.hdulist["BACKGROUND"].data[:, :, None]
            )

            # One value per frame, as `k`: with more than 2 groups an
            # integration gives several frames (differences).
            lc = (f * aperture[None, :, :]).sum(axis=(1, 2))
            k &= self.hdulist.time.jd > (
                self.hdulist.time.jd[0] + (5 / (24 * 60))
            )

        error = np.hypot(
            df.err_ra.values * np.cos(np.radians(df.avg_dec.values)),
            df.err_dec.values,
        )
        error = error[k & np.isfinite(error)]
        precision = np.median(error) * 3600 if len(error) else 0
        # Without usable cadences, finite flux or target pixels the flux
        # scores are 0.
        valid = k & np.isfinite(lc)
        if not (valid.any() and aperture.any()):
            lc_med = 0
            lc_mad = 0
            max_pix_val = 0
        else:
            lc_med = np.median(lc[valid])
            lc_mad = 0
            if valid.sum() > 1:
                lc_mad = (
                    np.median(np.abs(np.diff(lc[valid]) / np.sqrt(2))) * 1.486
                )
            with warnings.catch_warnings():
                # Pixels that are NaN in every valid frame.
                warnings.simplefilter("ignore", RuntimeWarning)
                pixels = np.nanmedian(f[valid][:, aperture], axis=0)
            pixels = pixels[np.isfinite(pixels)]
            max_pix_val = pixels.max() if len(pixels) else 0

        return [
            self.card("lc_med", lc_med, "Median light curve flux value"),
            self.card("lc_mad", lc_mad, "MAD light curve flux value"),
            self.card(
                "max_pix", max_pix_val, "Maximum pixel flux value in aperture"
            ),
            self.card("PRECSN", precision, "Pointing precision [arcsecond]"),
            self.card(
                "exptime0", self.hdulist.exptime[0].value, "Exposure time [s]"
            ),
        ]


def inspect_file(hdulist):
    """Convenience function applies all of the above Inspectors"""
    BackgroundInspector(hdulist).score()
    TimeOnTargetInspector(hdulist).score()
    PositionOnTargetInspector(hdulist).score()
    DetectorTemperatureInspector(hdulist).score()
    SNRInspector(hdulist).score()
