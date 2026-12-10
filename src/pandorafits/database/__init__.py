"""Submodule for working with file database."""

# Standard library
import re
from pathlib import Path

from .. import DATA_DIR

# This strings ban files from being processed.
# If a filename contains these strings it will be automatically skipped everywhere.
BANSTRINGS = [
    "PENGUIN",
    "2025-",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
    "2026-07-0",
    "2026-07-1",
]
# Files in folders whose names contain these strings are skipped too.
BANFOLDERS = [
    "engineering_data",
    "staging",
]


# pandorafits products: Level 1 to 3 (``..._l2.fits``) and Level E
# (``..._eng.fits``) files, with or without a version in the name.
PRODUCT_NAME = re.compile(r"_(l\d|eng)\.fits$")


def is_product(filename):
    """Whether a file is a pandorafits product, by its name.

    Crawls for raw files (Level 0, astrometry) skip products, which may sit
    next to the raw files in the data folders.
    """
    return PRODUCT_NAME.search(Path(filename).name) is not None


def is_banned(filename):
    """Whether a file is skipped by `BANSTRINGS` or `BANFOLDERS`.

    `BANSTRINGS` are matched against the file name. `BANFOLDERS` are matched
    against the folder names below `DATA_DIR` (all folders of a path outside
    it), so that a ban cannot match the data directory's own path.
    """
    path = Path(filename)
    if any(ban in path.name for ban in BANSTRINGS):
        return True
    try:
        folders = path.parent.relative_to(DATA_DIR).parts
    except ValueError:
        folders = path.parent.parts
    return any(ban in folder for folder in folders for ban in BANFOLDERS)


DPC_KEYS = {
    "filename": "TEXT PRIMARY KEY",
    "lvlfilename": "TEXT",
    "dir": "TEXT",
    "lvldir": "TEXT",
    "crsoftver": "TEXT",
    "pfsoftver": "TEXT",
    "finetime": "INT",
    "corstime": "INT",
    "jd": "FLOAT",
    "date": "STR",
    "exptime": "FLOAT",
    "dpc_hash_key": "TEXT",
    "start": "FLOAT",
    "instrmnt": "TEXT",
    "roisizex": "INT",
    "roisizey": "INT",
    "roistrtx": "INT",
    "roistrty": "INT",
    "next": "INT",
    "astrometry": "BOOL",
    "targ_id": "STR",
    "targ_ra": "FLOAT",
    "targ_dec": "FLOAT",
    "targ_rll": "FLOAT",
    "targ_rll_type": "TEXT",
    "ra": "FLOAT",
    "dec": "FLOAT",
    "roll": "FLOAT",
    "naxis1": "INT",
    "naxis2": "INT",
    "naxis3": "INT",
    "naxis4": "INT",
    "badchecksum": "INT",
    "baddatasum": "INT",
    "filesize": "FLOAT",
}


try:
    import fitsio  # noqa
except ImportError as exc:
    raise ImportError(
        "The database functionality requires the optional 'database' "
        "dependencies. Install them with:\n\n"
        "    pip install 'pandorafits[database]'\n\n"
        "or if you have your local install managed with poetry\n\n"
        "   poetry install --extras database"
    ) from exc

from ..roll import get_roll  # noqa
from .targets import TargetDataBase  # noqa
from .astrometry import AstrometryDataBase  # noqa
from .engineering import EngineeringDataBase, PayloadDataBase  # noqa
from .level0 import Level0DataBase  # noqa
from .levele import LevelEDataBase  # noqa
from .level1 import Level1DataBase  # noqa
from .level2 import Level2DataBase  # noqa
from .level3 import Level3DataBase  # noqa
from .convenience import *  # noqa
