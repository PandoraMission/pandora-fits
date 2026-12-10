"""Level 3: one file per observation, with both detectors when available."""

# Standard library
import os

# Third-party
import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.time import Time
from pandoraref import __version__ as prversion

from . import FORMATSDIR, __version__
from .fits import PandoraHDUList
from .io import register_hdulist
from .nirda import BOX_WIDTH
from .visda import APERTURE_GROW, CORE_RADII, MASK_BAD_BEYOND

__all__ = ["Level3HDUList"]

# Primary cards copied from the Level 2 files: the target, its catalog
# values and the executed pointing.
TARGET_CARDS = [
    "TARG_ID",
    "TARG_RA",
    "TARG_DEC",
    "RA",
    "DEC",
    "ROLL",
    "GAIADR3",
    "GAIARA",
    "GAIADEC",
    "PARALLAX",
    "PMRA",
    "PMDEC",
    "2MASSID",
    "J_M",
    "H_M",
    "K_M",
    "G_M",
    "BP_M",
    "RP_M",
    "TEFF",
    "LOGG",
]

INSTRUMENTS = ["NIRDA", "VISDA"]


# Per-frame star measurements of `visda.circle_photometry`: key, column
# name and unit.
SHAPE_COLUMNS = [
    ("centroid_row", "ROW", "pix"),
    ("centroid_column", "COLUMN", "pix"),
    ("width", "WIDTH", "pix"),
    ("elongation", "ELONG", None),
    ("skew", "SKEW", None),
    *[(f"core{radius}", f"CORE{radius}", None) for radius in CORE_RADII],
]


def frames_hdu(hdulist, columns=()):
    """Per-frame table of a Level 2 file: mid-exposure time, exposure time,
    the frame's index in the file, and ``columns``."""
    instrument = hdulist[0].header["INSTRMNT"]
    start, end = hdulist.exposure_windows
    exptime = u.Quantity(hdulist.exptime).to(u.s).value
    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="TIME",
                format="D",
                unit="d",
                array=(start + (end - start) / 2).jd,
            ),
            fits.Column(name="EXPTIME", format="D", unit="s", array=exptime),
            fits.Column(name="FRAME", format="K", array=np.arange(len(start))),
            *columns,
        ],
        name=f"{instrument}_FRAMES",
    )
    # PandoraHDUList.filename is the format file, so ask HDUList for the
    # path the file was opened from.
    path = fits.HDUList.filename(hdulist)
    hdu.header["INSTRMNT"] = instrument
    hdu.header["L2FILE"] = os.path.basename(path) if path else ""
    hdu.header["TIMESYS"] = "UTC"
    hdu.header["TIMEPIXR"] = 0.5
    return hdu, start.min(), end.max()


def pointing_columns(hdulist):
    """POSX and POSY: the target's detector position predicted from the
    attitude in each frame (VECTORS), NaN without VECTORS."""
    n_frames = len(hdulist["TIME"].data)
    columns = []
    for name in ("POSX", "POSY"):
        values = np.full(n_frames, np.nan)
        if "VECTORS" in hdulist:
            values = hdulist["VECTORS"].data[name.lower()]
        columns.append(
            fits.Column(name=name, format="D", unit="pix", array=values)
        )
    return columns


def nirda_frame_columns(hdulist, spectra):
    """Per-frame NIRDA columns: trace centroid and width
    (`NIRDALevel2HDUList.extract_spectra`), median row background, and the
    predicted target position."""
    return [
        fits.Column(
            name="COLUMN",
            format="D",
            unit="pix",
            array=spectra["centroid_column"],
        ),
        fits.Column(
            name="WIDTH", format="D", unit="pix", array=spectra["width"]
        ),
        fits.Column(
            name="BACKGROUND",
            format="D",
            unit="ct / s",
            array=np.median(hdulist["BACKGROUND"].data, axis=1),
        ),
        *pointing_columns(hdulist),
    ]


def visda_frame_columns(hdulist, photometry):
    """Per-frame VISDA columns: the target's centroid and shape
    (`VISDALevel2HDUList.aperture_photometry`), background, and the
    predicted target position."""
    return [
        *[
            fits.Column(
                name=name, format="D", unit=unit, array=photometry[key]
            )
            for key, name, unit in SHAPE_COLUMNS
        ],
        fits.Column(
            name="BACKGROUND",
            format="D",
            unit="ct / s",
            array=hdulist["BACKGROUND"].data,
        ),
        *pointing_columns(hdulist),
    ]


def nirda_spectra_hdus(spectra, box_width=BOX_WIDTH):
    """NIRDA_FLUX (box flux per frame and row) and NIRDA_TRACE (wavelength,
    trace column and filled fraction per row) from
    `NIRDALevel2HDUList.extract_spectra`."""
    flux = fits.ImageHDU(spectra["flux"], name="NIRDA_FLUX")
    flux.header["UNIT"] = ("ct / s", "box flux per frame and row")
    flux.header["BOXWIDTH"] = (box_width, "[pix] box width")
    trace = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="ROW", format="K", unit="pix", array=spectra["row"]
            ),
            fits.Column(
                name="WAVELENGTH",
                format="D",
                unit="um",
                array=spectra["wavelength"],
            ),
            fits.Column(
                name="COLUMN", format="D", unit="pix", array=spectra["column"]
            ),
            fits.Column(name="FILLED", format="D", array=spectra["filled"]),
        ],
        name="NIRDA_TRACE",
    )
    return [flux, trace]


def visda_flux_hdu(photometry):
    """VISDA_FLUX: the target's flux per frame in circles, with (``R``) and
    without (``U``) the far bad pixels, and in the grown scene aperture
    (``A``), from `VISDALevel2HDUList.aperture_photometry`."""
    columns = [
        fits.Column(
            name=f"FLUX_{name[5:].upper()}",
            format="D",
            unit="ct / s",
            array=values,
        )
        for name, values in photometry.items()
        if name.startswith("flux_")
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="VISDA_FLUX")
    hdu.header["STARROW"] = (photometry["row"], "[pix] circle center row")
    hdu.header["STARCOL"] = (
        photometry["column"],
        "[pix] circle center column",
    )
    hdu.header["MASKDIST"] = (
        MASK_BAD_BEYOND,
        "[pix] R circles leave out bad pixels beyond",
    )
    hdu.header["APERGROW"] = (
        APERTURE_GROW,
        "[pix] A: APERTURE target pixels grown by",
    )
    hdu.header["APERPIX"] = (
        photometry["aperture_pixels"],
        "pixels in the A aperture",
    )
    return hdu


def visda_field_hdus(hdulist):
    """VISDA_FIELDS (one row per field star) and VISDA_FIELD_FLUX (circle
    fluxes, centroids and shape per frame, one value per field star) of a
    VISDA Level 2 file with field ROIs
    (`VISDALevel2HDUList.field_photometry`); empty without them."""
    photometry = hdulist.field_photometry()
    if photometry is None:
        return []
    table = hdulist["FIELD_TABLE"].data
    fields = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="ROI", format="K", array=table["ROI"]),
            fits.Column(
                name="STARROW", format="D", unit="pix", array=photometry["row"]
            ),
            fits.Column(
                name="STARCOL",
                format="D",
                unit="pix",
                array=photometry["column"],
            ),
            *[
                fits.Column(
                    name=name,
                    format="D",
                    unit=unit,
                    array=table[name],
                )
                for name, unit in [
                    ("EDGEDIST", "pix"),
                    ("CATRA", "deg"),
                    ("CATDEC", "deg"),
                    ("CATMAG", None),
                ]
            ],
        ],
        name="VISDA_FIELDS",
    )
    form = f"{len(table)}D"
    flux = fits.BinTableHDU.from_columns(
        [
            *[
                fits.Column(
                    name=f"FLUX_{name[5:].upper()}",
                    format=form,
                    unit="ct / s",
                    array=values,
                )
                for name, values in photometry.items()
                if name.startswith("flux_")
            ],
            *[
                fits.Column(
                    name=name, format=form, unit=unit, array=photometry[key]
                )
                for key, name, unit in SHAPE_COLUMNS
            ],
        ],
        name="VISDA_FIELD_FLUX",
    )
    flux.header["MASKDIST"] = (
        MASK_BAD_BEYOND,
        "[pix] R circles leave out bad pixels beyond",
    )
    return [fields, flux]


@register_hdulist(
    lambda h: (
        h
        and (h[0].header.get("TELESCOP") == "NASA Pandora")
        & (h[0].header.get("PFCLASS") == "Level3HDUList")
    )
)
class Level3HDUList(PandoraHDUList):
    """One observation: the NIRDA and VISDA files that were taken together.

    Each detector has a FRAMES table: time, exposure time, and the
    per-frame centroid, width, background and predicted target position
    (VISDA also the PSF elongation, skew and core fractions). NIRDA also
    has its box spectra (NIRDA_FLUX, frames by rows) and their wavelengths
    and trace (NIRDA_TRACE); VISDA has the target's aperture fluxes
    (VISDA_FLUX) and, with field ROIs, the field stars (VISDA_FIELDS) and
    their fluxes and shapes per frame (VISDA_FIELD_FLUX). An incomplete
    observation has only one of the two detectors, and only that
    detector's extensions.
    """

    filename = FORMATSDIR + "level3/level3.xlsx"
    level = 3

    @classmethod
    def from_level2(cls, *hdulists):
        """Level 3 file from the Level 2 files of one observation.

        Parameters
        ----------
        *hdulists : PandoraHDUList or None
            At most one NIRDA and one VISDA Level 2 file of the same target.
            None entries are ignored.

        Returns
        -------
        Level3HDUList
        """
        by_instrument = {}
        for hdulist in hdulists:
            if hdulist is None:
                continue
            if getattr(hdulist, "level", None) != 2:
                raise ValueError("Level 3 is made from Level 2 files.")
            instrument = hdulist[0].header["INSTRMNT"]
            if instrument in by_instrument:
                raise ValueError(
                    f"Two {instrument} files given; an observation has one "
                    "file per detector."
                )
            by_instrument[instrument] = hdulist
        if not by_instrument:
            raise ValueError("No Level 2 file given.")
        targets = {h[0].header["TARG_ID"] for h in by_instrument.values()}
        if len(targets) > 1:
            raise ValueError(f"Files of different targets: {sorted(targets)}.")

        # The VISDA header holds the target coordinates and the onboard
        # attitude; the NIRDA values are copied from VISDA files.
        anchor = by_instrument.get("VISDA", by_instrument.get("NIRDA"))
        primary = fits.PrimaryHDU()
        primary.header["EXTNAME"] = "PRIMARY"
        for key in TARGET_CARDS:
            if key in anchor[0].header:
                primary.header[key] = (
                    anchor[0].header[key],
                    anchor[0].header.comments[key],
                )
        primary.header["TELESCOP"] = "NASA Pandora"
        primary.header["PFSOFTV"] = __version__
        primary.header["PRSOFTV"] = prversion
        primary.header["PFCLASS"] = cls.__name__
        primary.header["PFTIME"] = (
            Time.now().isot,
            "Pandora DPC Processing Time",
        )
        hdus, begins, ends = [primary], [], []
        for instrument in INSTRUMENTS:
            primary.header[f"HAS{instrument}"] = instrument in by_instrument
            if instrument in by_instrument:
                hdulist = by_instrument[instrument]
                if instrument == "NIRDA":
                    spectra = hdulist.extract_spectra(BOX_WIDTH)
                    columns = nirda_frame_columns(hdulist, spectra)
                    extensions = nirda_spectra_hdus(spectra, BOX_WIDTH)
                else:
                    photometry = hdulist.aperture_photometry()
                    columns = visda_frame_columns(hdulist, photometry)
                    extensions = [
                        visda_flux_hdu(photometry),
                        *visda_field_hdus(hdulist),
                    ]
                hdu, begin, end = frames_hdu(hdulist, columns)
                hdus.extend([hdu, *extensions])
                begins.append(begin)
                ends.append(end)
        primary.header["DATE-BEG"] = min(begins).utc.isot
        primary.header["DATE-END"] = max(ends).utc.isot
        primary.header["NEXTEND"] = len(hdus) - 1
        return cls(fits.HDUList(hdus))

    @property
    def instruments(self):
        """Detectors in this observation."""
        return [i for i in INSTRUMENTS if self[0].header.get(f"HAS{i}")]
