"""Functions for processing data"""

# Standard library
import warnings
from copy import deepcopy
from dataclasses import dataclass

# Third-party
import astropy.units as u
import numpy as np
import pandas as pd
import pandoraaperture as pa
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from pandoraref import __version__ as prversion

from . import __version__, logger
from .database import AstrometryDataBase, Level0DataBase
from .utils import circular_median_deg

# Catalog column of the magnitude named by the MAG_SRC keyword of a pandoraref
# magnitude conversion product.
MAG_SRC_COLUMNS = {"B": "phot_bp_mean_mag", "J_M": "j_m"}


def get_scene_flux(cat, reference):
    """Expected flux of each catalog star on a detector.

    The band and zero point come from the detector's pandoraref magnitude
    conversion product (its ``MAG_SRC`` keyword and ``magnitude_to_flux``),
    so each detector is scaled by its own band: Gaia BP for VISDA, 2MASS J
    for NIRDA.

    Parameters
    ----------
    cat : pandas.DataFrame
        Scene catalog, as built by `pandoraaperture.SkyScene`.
    reference : pandoraref.VISDAReference or pandoraref.NIRDAReference
        Reference of the detector.

    Returns
    -------
    flux : astropy.units.Quantity
        Flux of each star [count / s]. Stars without the magnitude get zero.
    column : str
        Catalog column used.
    n_missing : int
        Number of stars without the magnitude.
    """
    mag_src = fits.getheader(reference.magnitude_conversion_file)["MAG_SRC"]
    mag_src = mag_src.strip().upper()
    if mag_src not in MAG_SRC_COLUMNS:
        raise ValueError(f"Unknown magnitude source `{mag_src}`.")
    column = MAG_SRC_COLUMNS[mag_src]
    # Catalog columns can have object dtype, where NaN checks do not work.
    magnitude = pd.to_numeric(cat[column], errors="coerce").to_numpy(float)
    flux = np.asarray(reference.magnitude_to_flux(magnitude), dtype=float)
    missing = ~np.isfinite(flux)
    flux[missing] = 0
    return u.Quantity(flux, "count / s"), column, int(missing.sum())


@dataclass
class DetectorSkyScene(pa.SkyScene):
    """`pandoraaperture.SkyScene` with star fluxes in the detector's band.

    `pandoraaperture.SkyScene.flux` converts Gaia BP magnitudes with the
    VISDA zero point for every detector, which is wrong for NIRDA. Here the
    fluxes come from `get_scene_flux` with the detector's `reference`.
    """

    reference: object = None

    def __post_init__(self):
        super().__post_init__()
        (
            self._flux,
            self.magnitude_column,
            self.n_missing_magnitude,
        ) = get_scene_flux(self.cat, self.reference)

    @property
    def flux(self):
        return self._flux


def full_reference_image(reference, name):
    """Full-detector (2048 x 2048) pandoraref image ``name`` (``bias``,
    ``bad_pixel``, ...), without units; scalars fill the detector."""
    ref = getattr(reference, f"get_{name}")()
    if isinstance(ref, u.Quantity):
        ref = ref.value
    if isinstance(ref, (int, float)):
        ref = np.ones((2048, 2048)) * ref
    return ref


class ProcessingMixins:
    def _get_reference_detector_image(self, name):
        ref = full_reference_image(self.reference, name)
        if hasattr(self, "panel_row"):
            # value = np.asarray(
            #     [ref[r, :][:, c] for r, c in zip(self.star_row, self.star_column)]
            # )[None, :, :]
            # value = self.star_list_to_panels(value)
            value = ref[
                np.nan_to_num(self.panel_row).astype(int),
                np.nan_to_num(self.panel_column).astype(int),
            ] * (~self.border_mask).astype(ref.dtype)
        else:
            value = ref[self.row, :][:, self.column]
        return value

    def _apply_detector_image(self, name, func):
        # The COMMENT card records each applied reference image, so a step
        # is never applied twice to the same data.
        applied_comment = f"Applied {name}."
        if applied_comment in self[0].header.get("COMMENT", []):
            logger.warning(
                f"Attempted {name} application a second time. Ignoring {name} application."
            )
            return
        value = self._get_reference_detector_image(name)
        self["SCIENCE"].data = func(self["SCIENCE"].data, value)
        self[0].header["COMMENT"] = applied_comment

    def _cast_to_float(self):
        logger.info("Casting data to float.")
        self[1] = fits.CompImageHDU(
            self[1].data.astype(float), header=self[1].header
        )
        self[0].header["COMMENT"] = "Cast data to float."

    def _subtract_stripes(self):
        logger.info("Subtracting stripes")
        if "FRMPCOAD" in self[0].header:
            self._apply_detector_image(
                "stripes", lambda x, y: x - (y * self.frmpcoad)
            )
        else:
            self._apply_detector_image("stripes", lambda x, y: x - y)

    def _subtract_bias(self):
        logger.info("Subtracting bias")
        if "FRMPCOAD" in self[0].header:
            self._apply_detector_image(
                "bias", lambda x, y: x - (y * self.frmpcoad)
            )
        else:
            self._apply_detector_image("bias", lambda x, y: x - y)

    def _subtract_dark(self):
        logger.info("Subtracting dark")
        self._apply_detector_image("dark", lambda x, y: x - y)

    def _divide_flat(self):
        logger.info("Dividing flat")

        def apply_flat(x, y):
            # Pixels with data, and a nonzero flat in every frame.
            k = (x != 0).any(axis=0)
            x2 = deepcopy(x)
            if y.ndim == 2:
                k &= y != 0
                x2[:, k] /= y[k]
            else:
                k &= (y != 0).all(axis=0)
                x2[:, k] /= y[:, k]
            return x2

        self._apply_detector_image("flat", apply_flat)

    def _multiply_gain(self):
        logger.info("Multiplying gain")
        self._apply_detector_image("gain", lambda x, y: x * y)
        self[1].header.set(
            "UNIT",
            "electrons/pixel  ",
            "data units: electrons/pixel",
        )

    def _append_quality(self):
        logger.info("Appending quality")
        quality = self._get_reference_detector_image("bad_pixel")
        self.append(fits.CompImageHDU(quality, name="QUALITY"))

    def _append_background(self):
        """Append BACKGROUND (`get_bkg`) and, for classes with
        `get_bkg_shape` (NIRDA), BACKGROUND_SHAPE: the static sky correction
        across the subarray. The sky of a pixel is `sky_model`."""
        logger.info("Appending background")
        bkg = self.get_bkg()
        unit = self["SCIENCE"].header.cards["UNIT"]
        self.append(
            fits.CompImageHDU(
                bkg,
                name="BACKGROUND",
                header=fits.Header([unit]),
            ),
        )
        if hasattr(self, "get_bkg_shape"):
            shape, cards = self.get_bkg_shape()
            header = fits.Header([unit])
            for card in cards:
                header[card[0]] = card[1:]
            self.append(
                fits.CompImageHDU(
                    shape, name="BACKGROUND_SHAPE", header=header
                ),
            )

    def sky_model(self):
        """Sky of every SCIENCE pixel and frame [ct/s/pix]: BACKGROUND
        broadcast over the subarray, plus BACKGROUND_SHAPE when present."""
        science_shape = self["SCIENCE"].data.shape
        level = np.asarray(self["BACKGROUND"].data, float)
        level = level.reshape(
            level.shape + (1,) * (len(science_shape) - level.ndim)
        )
        sky = np.broadcast_to(level, science_shape)
        if "BACKGROUND_SHAPE" in self:
            shape = np.asarray(self["BACKGROUND_SHAPE"].data, float)
            sky = sky + shape[None]
        return sky

    def _append_wavelength(self, max_edge_offset=6.0):
        """Append WAVELENGTH_SOLUTION: wavelength per row from the target
        row.

        The target row comes from the red filter edge of the data (NIRDA,
        `red_edge_posy`) when it is found within ``max_edge_offset`` rows of
        the WCS prediction, otherwise from the WCS. On 439 files of 2026-08
        and 09 the edge sat a median 1.8 to 2.9 rows below the WCS row,
        depending on the target; 11% of files fell back (no edge, a
        neighbor's trace, a faint target such as TRAPPIST-1, or a target far
        from its usual row).
        """
        logger.info("Appending wavelength")
        if "VECTORS" in self:
            wcs_posy = np.nanmedian(self["VECTORS"].data["posy"])
        else:
            wcs_posy = self[0].header["POSY"]
        posy, source = np.nan, "EDGE"
        if hasattr(self, "red_edge_posy"):
            posy = self.red_edge_posy()
        if np.abs(posy - wcs_posy) <= max_edge_offset:
            logger.info(
                f"Red filter edge puts the target {posy - wcs_posy:+.2f} "
                "rows from the WCS prediction."
            )
        else:
            if np.isfinite(posy):
                logger.warning(
                    f"Red filter edge {posy - wcs_posy:+.1f} rows from the "
                    "WCS prediction (another trace, or a faint target); "
                    "using the WCS."
                )
            posy, source = wcs_posy, "WCS"
        dy = self.row - posy
        wav = self.reference.get_wavelength_from_position(dy)
        sens = self.reference.get_spectrum_normalization_per_pixel(dy)
        tab = Table(
            data=[self.row * u.pixel, dy * u.pixel, wav, sens],
            names=["row", "drow", "wavelength", "sensitivity"],
        )
        hdu = fits.convenience.table_to_hdu(tab)
        hdu.header["EXTNAME"] = "WAVELENGTH_SOLUTION"
        hdu.header["WAVSRC"] = (source, "target row from red EDGE or WCS")
        hdu.header["WAVPOSY"] = (posy, "[pix] target row, drow = 0")
        self.append(hdu)

    def _append_wcs(self):
        logger.info("Applying WCS")
        k = np.zeros(0, bool)
        if "ASTROMETRY" in self:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, ra, dec, rot = self.astrometry
                k = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(rot)
                k &= (ra != 0) & (dec != 0) & (rot != 0)
            if not k.any():
                # The median of no samples is NaN, which a header refuses.
                logger.warning(
                    "No valid astrometry samples; the WCS uses the pointing "
                    "in the header."
                )
        if k.any():
            logger.info("Applying WCS from astrometry extension")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # RA and roll wrap at 360 deg.
                wcs = self.reference.get_wcs_from_VITL(
                    circular_median_deg(ra[k]),
                    np.median(dec[k]),
                    circular_median_deg(rot[k]),
                )
        else:
            with warnings.catch_warnings():
                logger.info("Applying WCS from position information in header")
                warnings.simplefilter("ignore")
                hdr = self[0].header
                wcs = self.reference.get_wcs_from_VITL(
                    hdr["RA"] if "RA" in hdr else 0,
                    hdr["Dec"] if "Dec" in hdr else 0,
                    hdr["Roll"] if "Roll" in hdr else 0,
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs_hdr = wcs.to_header(relax=True)
            # Replace any earlier WCS: duplicated cards are read last-wins
            # by astropy.wcs but first-wins on write.
            self[1].header.update(wcs_hdr)
        x, y = wcs.world_to_pixel(self.coord)
        if not (np.isfinite(x) and np.isfinite(y)):
            # The target is far from the pointing (another target's
            # attitude samples), where the projection has no pixel.
            center = SkyCoord(*wcs.wcs.crval, unit="deg")
            raise ValueError(
                "Target not on the detector: the WCS center (RA "
                f"{wcs.wcs.crval[0]:.3f}, Dec {wcs.wcs.crval[1]:.3f} deg) is "
                f"{center.separation(self.coord).deg:.1f} deg from it."
            )
        self[0].header["POSX"], self[0].header["POSY"] = (
            (float(x), "X [column] Pixel position of target"),
            (float(y), "Y [row] Pixel position of target"),
        )

        self[0].header["COMMENT"] = "Appended WCS."

    # def _append_wcs(self):
    #     df = self.get_position_data()
    #     k = df.visda_keepout.values
    #     wcs = self.reference.get_wcs_from_VITL(
    #         np.nanmedian(df.avg_ra.values[k]),
    #         np.nanmedian(df.avg_dec.values[k]),
    #         np.nanmedian(df.avg_rot.values[k]),
    #     )
    #     wcs_hdr = wcs.to_header(relax=True)
    #     self[1].header.extend(wcs_hdr)
    #     self[0].header["COMMENT"] = "Appended WCS."
    #     if "TEMP_TIME" in self:
    #         Table(self["TEMP_TIME"].data)

    def _append_vectors(self):
        df = self.get_position_data()

        # These need to be replaced with the instantaneous WCS
        # df["posx"], df["posy"] = self.wcs.world_to_pixel(
        #     SkyCoord(df.avg_ra.values, df.avg_dec.values, unit="deg")
        # )
        df["posx"] = np.nan
        df["posy"] = np.nan

        for tdx in range(len(df)):
            if (
                not np.isfinite(df.avg_ra[tdx])
                & np.isfinite(df.avg_dec[tdx])
                & np.isfinite(df.avg_rot[tdx])
            ):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wcs = self.reference.get_wcs_from_VITL(
                    df.avg_ra[tdx], df.avg_dec[tdx], df.avg_rot[tdx]
                )
            df.loc[tdx, ["posx", "posy"]] = wcs.world_to_pixel(self.coord)

        posx, posy = self.wcs.world_to_pixel(self.coord)
        df["posx"] = df["posx"].fillna(posx)
        df["posy"] = df["posy"].fillna(posy)

        tab = fits.convenience.table_to_hdu(
            Table.from_pandas(df.fillna(np.nan))
        )
        tab.header.extend(fits.Header([("EXTNAME", "VECTORS", "")]))
        self.append(tab)
        self[0].header["COMMENT"] = "Appended Vectors."
        logger.info("Appended vectors.")

    def _append_error_extension(self):
        """Procedure to make error extension, specific to VISDALevel1HDUList."""
        # This is a silly estimate of photon noise, we're going to do better than this once we commission
        error = np.abs(self["science"].data) ** 0.5
        # This is one possible noise. Again, we'll do better after commissioning
        readnoise = (
            (
                (self.reference.get_readnoise() ** 2 * self.ncoadds) ** 0.5
                * u.pixel
            )
            .to(u.electron)
            .value
        )
        hdr = fits.Header([self["science"].header.cards["UNIT"]])
        errorhdu = fits.ImageHDU(error + readnoise, hdr, name="ERROR")
        self.append(errorhdu)

        logger.info("Appended error extension")
        return

    def _update_pointing_params(self):
        def update_attr(name, value, comment=None):
            if value is not None:
                if name in self[0].header:
                    if self[0].header[name] not in [None, ""]:
                        # Do not overwrite existing keywords
                        return
                self[0].header[name] = (value, comment)
            elif (value is None) & (name not in self[0].header):
                self[0].header[name] = (0, comment)

        time_range = (self.start_time.jd - 0.00001, self.end_time.jd + 0.00001)
        with Level0DataBase() as db:
            df = db.to_pandas(
                time_range=time_range,
                instrmnt=self.instrument,
                targ_id=self.targ_id,
            )
        if len(df) != 0:
            k = ~df["targ_ra"].isin([None])
            if k.any():
                targ_ra = df.loc[k, "targ_ra"].mode()[0]
            else:
                raise ValueError("No pointing information available")
                targ_ra = 0
            k = ~df["targ_dec"].isin([None])
            if k.any():
                targ_dec = df.loc[k, "targ_dec"].mode()[0]
            else:
                raise ValueError("No pointing information available")
                targ_dec = 0
            k = ~df["ra"].isin([None])
            if k.any():
                ra = df.loc[k, "ra"].mode()[0]
            else:
                raise ValueError("No pointing information available")

                ra = 0
            k = ~df["dec"].isin([None])
            if k.any():
                dec = df.loc[k, "dec"].mode()[0]
            else:
                raise ValueError("No pointing information available")

                dec = 0
            k = ~df["roll"].isin([None])
            if k.any():
                roll = df.loc[k, "roll"].mode()[0]
            else:
                raise ValueError("No pointing information available")
                roll = 0
        else:
            raise ValueError("No pointing information available")
            targ_ra, targ_dec, ra, dec, roll = 0, 0, 0, 0, 0

        if len(df) > 0:
            if len(df.targ_id.unique()) != 1:
                logger.warning(
                    "This file seems to cover multiple targets/pointings."
                )
            # This should select the most common target ID in the case of many target IDs
            targ_id = df.targ_id.mode()[0]
            # dpc_seq_id = df.dpc_seq_id.mode()[0]
            # start = df.start.mode()[0]
        else:
            targ_id = "unknown"
            # dpc_seq_id = "unknown"
            # start = 2454833
        update_attr(
            "TARG_RA",
            targ_ra,
            "Target right ascension [deg]",
        )
        update_attr(
            "TARG_DEC",
            targ_dec,
            "Target declination [deg]",
        )
        update_attr(
            "ra",
            ra,
            "Executed RA [deg]",
        )
        update_attr(
            "dec",
            dec,
            "Executed DEC [deg]",
        )
        update_attr(
            "roll",
            roll,
            "Executed roll [deg]",
        )
        update_attr(
            "TARG_ID",
            targ_id,
            "Target ID/keyword",
        )
        # update_attr(
        #     "DPCSEQID",
        #     dpc_seq_id,
        #     "DPC Obseravation Sequence ID",
        # )
        # update_attr(
        #     "SEQSTART",
        #     start,
        #     "DPC Observation Sequence Start",
        # )

    def _update_astrometry_extension(self):
        # For finding targets we tolerate any files that are taken during the same observation or within 30s of the observation.
        if "ASTROMETRY" in self:
            hdr = self["ASTROMETRY"].header
            self.pop("ASTROMETRY")
        else:
            hdr = None
        if "TEMP_TIME" in self:
            self.pop("TEMP_TIME")
        time_buffer = 30.0 / 86400.0
        time_range = (
            self.start_time.jd - time_buffer,
            self.end_time.jd + time_buffer,
        )
        with AstrometryDataBase() as db:
            df = db.to_pandas(
                time_range=time_range,
                columns=["jd", "ra", "dec", "roll", "temp"],
            )

        # Here we add the astrometry information to any file that can have it, but we won't overwrite it if it exists.
        ast_tab = df.rename(
            {
                "jd": "JD",
                "ra": "RightAscension",
                "dec": "Declination",
                "roll": "Rotation",
                "temp": "PCOTemp",
            },
            axis="columns",
        )
        ast_tab = fits.convenience.table_to_hdu(
            Table.from_pandas(ast_tab.fillna(np.nan))
        )
        ast_tab.header.extend(fits.Header([("EXTNAME", "ASTROMETRY", "")]))
        if hdr is not None:
            # Keep the onboard astrometric solution cards (e.g. ASCAL, AROT),
            # but not the old name or its checksums, which no longer apply.
            ast_tab.header.extend(
                [
                    card
                    for card in hdr.cards
                    if card.keyword not in ["EXTNAME", "CHECKSUM", "DATASUM"]
                ]
            )
        self.append(ast_tab)

    def _update_catalog_params(self):
        logger.info("Adding catalog header kwargs")
        cat = self.catalog_params
        self[0].header.extend(
            [
                (
                    "GAIADR3",
                    f"Gaia DR3 {cat['source_id']}",
                    "Gaia DR3 source ID",
                ),
                ("GAIARA", cat["ra"], "Gaia DR3 RA in J2016"),
                ("GAIADEC", cat["dec"], "Gaia DR3 DEC in J2016"),
                ("parallax", cat["parallax"], "Gaia DR3 parallax"),
                ("pmra", cat["pmra"], "Gaia DR3 pmra"),
                ("pmdec", cat["pmdec"], "Gaia DR3 pmdec"),
                (
                    "2MASSID",
                    f"2MASS J{cat['tmass_source_id']}",
                    "2MASS source ID",
                ),
                (
                    "j_m",
                    np.nan_to_num(cat["j_m"], nan=-99),
                    "2MASS j magnitude",
                ),
                (
                    "h_m",
                    np.nan_to_num(cat["h_m"], nan=-99),
                    "2MASS h magnitude",
                ),
                (
                    "k_m",
                    np.nan_to_num(cat["k_m"], nan=-99),
                    "2MASS k magnitude",
                ),
                (
                    "g_m",
                    np.nan_to_num(cat["phot_g_mean_mag"], nan=-99),
                    "Gaia DR3 g magnitude",
                ),
                (
                    "bp_m",
                    np.nan_to_num(cat["phot_bp_mean_mag"], nan=-99),
                    "Gaia DR3 bp magnitude",
                ),
                (
                    "rp_m",
                    np.nan_to_num(cat["phot_rp_mean_mag"], nan=-99),
                    "Gaia DR3 rp magnitude",
                ),
                (
                    "teff",
                    np.nan_to_num(cat["teff_gspphot"], nan=-1),
                    "Gaia DR3 Teff",
                ),
                (
                    "logg",
                    np.nan_to_num(cat["logg_gspphot"], nan=-1),
                    "Gaia DR3 logg",
                ),
            ]
        )

    def _append_aperture_extension(self):
        logger.info("Applying aperture extension")
        self.prf.imshape = (self[1].header["NAXIS2"], self[1].header["NAXIS1"])
        self.prf.imcorner = (
            self[0].header["ROISTRTY"],
            self[0].header["ROISTRTX"],
        )
        if self.instrument == "NIRDA":
            pixel_buffer = (230, 30)
        else:
            pixel_buffer = (30, 30)
        scene = DetectorSkyScene(
            self.prf,
            self.wcs,
            self.start_time,
            pixel_buffer=pixel_buffer,
            reference=self.reference,
        )

        if len(scene.cat) == 0:
            raise ValueError("Can not find catalog stars")
        if scene.n_missing_magnitude > 0:
            logger.warning(
                f"{scene.n_missing_magnitude} catalog stars have no "
                f"`{scene.magnitude_column}` magnitude. They are given zero "
                "flux, so their light is not flagged as contamination."
            )
        # Delta pos is a bit of a hack, it seems like input PSF model is OBO
        hdu = scene.get_aperture_hdu(self.coord, delta_pos=(0, 0))
        hdu.header["MAGSRC"] = (
            scene.magnitude_column,
            "Catalog magnitude used for scene fluxes",
        )
        hdu.header["NOMAG"] = (
            scene.n_missing_magnitude,
            "Catalog stars without MAGSRC, given zero flux",
        )
        if not (hdu.data & 2).any():
            logger.warning(
                "The target aperture is empty. The target may be fainter "
                "than the aperture thresholds or off the subarray."
            )
        self.append(hdu)
        hdu = scene.get_model_hdu(delta_pos=(0, 0))
        self.append(hdu)

    def to_level1(self, upcast=True, **kwargs):
        if self.level >= 1:
            raise ValueError("This is a Level 1 Product.")
        new = self.copy()
        new = new.fix()

        new[0].header["PFSOFTV"] = __version__
        new[0].header["PRSOFTV"] = prversion

        # This header keyword set isn't fitting in FITS conventions so we're renaming them if present.
        # We switch it out to "UNIT"
        for key in ["TTYPE1", "TFORM1", "TUNIT1"]:
            if key in new[1].header:
                new[1].header.remove(key)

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
        new._update_pointing_params()
        new._append_wcs()
        new._update_astrometry_extension()
        new._update_catalog_params()

        field_hdus = []
        if "VISDALevel1HDUList" in new.__class__.__name__:
            # Field ROIs with a star are kept in FIELD_* extensions.
            field_hdus = new.field_hdus(new._central_target_index)
            new = new.split_target()
            # The March 2026 files have no STAR_TABLE (`field_catalog`).
            if "STAR_TABLE" in new:
                new.pop("STAR_TABLE")
            new[0].header["ROISTRTX"] = (
                new["ROI_TABLE"].data["StarROI_StartX"][0]
                + new[0].header["ROISTRTX"]
            )
            new[0].header["ROISTRTY"] = (
                new["ROI_TABLE"].data["StarROI_StartY"][0]
                + new[0].header["ROISTRTY"]
            )
            new[0].header["ROISIZEX"] = new[0].header["STARDIMS"]
            new[0].header["ROISIZEY"] = new[0].header["STARDIMS"]
            new.pop("ROI_TABLE")
            new._append_wcs()
            new._subtract_bias()
            new["SCIENCE"] = fits.CompImageHDU(
                new["SCIENCE"].data / new.exptime[:, None, None].value,
                name="SCIENCE",
                header=new["SCIENCE"].header,
            )
            new["SCIENCE"].header["UNIT"] = "ct / s"
            new._append_vectors()
            # vectors update wcs
            new._append_wcs()
            new._append_quality()

        elif "NIRDALevel1HDUList" in new.__class__.__name__:
            new = new.difference_sample()
            # The sky and the star are both flat fielded, so the flat comes
            # before BACKGROUND.
            new._divide_flat()
            new._append_vectors()
            new._check_target_in_window()
            # vectors update wcs
            new._append_wcs()
            new._append_quality()
            new._append_wavelength()
            # A window corner taken from the files around the file must be
            # confirmed by the target's red filter edge.
            from .nirda import RECOVERED_CORNER_COMMENT

            source = new["WAVELENGTH_SOLUTION"].header["WAVSRC"]
            comments = [str(c) for c in new[0].header.get("COMMENT", [])]
            recovered = RECOVERED_CORNER_COMMENT in comments
            if recovered and source != "EDGE":
                raise ValueError(
                    "NIRDA window corner taken from the files around it, "
                    "but the red filter edge does not confirm the target "
                    "row (WAVSRC = 'WCS'); the file cannot be placed on "
                    "the detector."
                )

        new._append_aperture_extension()
        new._append_background()
        for hdu in field_hdus:
            new.append(hdu)
        if "NIRDALevel1HDUList" in new.__class__.__name__:
            new._replace_temporal_outliers()
        new._inspect_file()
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

    def to_level3(self, partner=None):
        """Level 3 file of the observation this Level 2 file belongs to.

        Parameters
        ----------
        partner : PandoraHDUList, optional
            Level 2 file of the other detector in the same observation.
            Without it the observation is incomplete.

        Returns
        -------
        Level3HDUList
        """
        if self.level != 2:
            raise ValueError("Level 3 is made from Level 2 files.")
        # Imported here: level3 imports this module through fits.
        from .level3 import Level3HDUList

        return Level3HDUList.from_level2(self, partner)

    # def to_level2(self, upcast=True, **kwargs):
    #     if self.level >= 2:
    #         raise ValueError("This is a Level 2 Product.")
    #     new = self.copy()
    #     new._cast_to_float()
    #     new._subtract_bias()
    #     new._subtract_dark()
    #     new._divide_flat()
    #     new._multiply_gain()
    #     new._append_quality()
    #     new._append_wcs()
    #     new._append_scene_extensions()
    #     new._append_error_extension()

    #     if self.instrument == "NIRDA":
    #         pix = new.row - new["catalog"].data["row"][0]
    #         wav = NIRDAReference.get_wavelength_position(pix)
    #         sens = NIRDAReference.get_spectrum_normalization_per_pixel(pix)

    #         wavtab = fits.TableHDU.from_columns(
    #             [
    #                 fits.Column(
    #                     "wavelength",
    #                     "D",
    #                     array=wav.value,
    #                     unit=wav.unit.to_string(),
    #                 ),
    #                 fits.Column(
    #                     "sensitivity",
    #                     "D",
    #                     array=sens.value,
    #                     unit=sens.unit.to_string(),
    #                 ),
    #             ],
    #             name="WAVELENGTH",
    #         )
    #         new.append(wavtab)

    #     new[0].header["PFCLASS"] = new.__class__.__name__.replace(
    #         f"{self.level}", f"{self.level + 1}"
    #     )
    #     new[0].header["PFTIME"] = (
    #         Time.now().isot,
    #         "Pandora DPC Processing Time",
    #     )

    #     if upcast:
    #         new = new.__to_l2__()
    #     return new
