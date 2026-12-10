# Standard library
import logging
import os
import shutil
from pathlib import Path

# Third-party
import fitsio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .. import (
    CRSOFTVER,
    DATA_DIR,
    LEVEL0_DIR,
    LEVEL1_DIR,
    LEVEL2_DIR,
    LEVEL3_DIR,
    LEVELE_DIR,
    LOG_DIR,
    PREVIEW_DIR,
    __version__,
    logger,
    open,
)
from . import Level1DataBase  # noqa
from . import Level2DataBase  # noqa
from . import Level3DataBase  # noqa
from . import LevelEDataBase  # noqa
from . import (
    AstrometryDataBase,
    EngineeringDataBase,
    Level0DataBase,
    PayloadDataBase,
    TargetDataBase,
)

__all__ = [
    "delete_engineeringdatabase",
    "delete_payloaddatabase",
    "update_engineeringdatabase",
    "update_payloaddatabase",
    "delete_targetdatabase",
    "update_targetdatabase",
    "delete_astrometrydatabase",
    "update_astrometrydatabase",
    "update_level0database",
    "update_leveledatabase",
    "update_level1database",
    "update_level2database",
    "update_level3database",
    "delete_level0database",
    "delete_leveledatabase",
    "delete_level1database",
    "delete_level2database",
    "delete_level3database",
    "delete_levelefilestorage",
    "delete_level1filestorage",
    "delete_level2filestorage",
    "delete_level3filestorage",
    "delete_logs",
    "delete_all",
    "get_status",
    "get_sizes",
    "get_level_database",
    "get_level_archive_manifest",
    "get_astrometry_database",
    "get_target_database",
    "get_level_paths",
    "get_soc_report",
    "make_previews",
    "delete_previews",
]


def delete_targetdatabase() -> None:
    """
    Deletes the SQLite database file for targets.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL0_DIR, "targets.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Target Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete TargetDataBase. No database found at {db_path}."
        )


def update_targetdatabase() -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with TargetDataBase() as db:
        db.crawl_and_add()


def delete_astrometrydatabase() -> None:
    """
    Deletes the SQLite database file for astrometry.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL0_DIR, "astrometry.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Astrometry Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete AstrometryDataBase. No database found at {db_path}."
        )


def delete_engineeringdatabase() -> None:
    """
    Deletes the SQLite database file for engineering data.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL0_DIR, "engineering.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Engineering Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete EngineeringDataBase. No database found at {db_path}."
        )


def delete_payloaddatabase() -> None:
    """
    Deletes the SQLite database file for payload engineering data.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL0_DIR, "payload.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Payload Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete PayloadDataBase. No database found at {db_path}."
        )


def update_engineeringdatabase() -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with EngineeringDataBase() as db:
        db.crawl_and_add()


def update_payloaddatabase() -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with PayloadDataBase() as db:
        db.crawl_and_add()


def update_astrometrydatabase(match_str="") -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with AstrometryDataBase() as db:
        db.crawl_and_add(match_str=match_str)


def update_level0database(match_str="") -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with Level0DataBase() as db:
        db.crawl_and_add(match_str=match_str)


def update_leveledatabase() -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with LevelEDataBase() as db:
        db.crawl_and_process()


def update_level1database() -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with Level1DataBase() as db:
        db.crawl_and_process()


def update_level2database() -> None:
    """
    Creates and updates to the SQLite database file.
    """
    with Level2DataBase() as db:
        db.crawl_and_process()


def update_level3database() -> None:
    """
    Creates and updates the Level 3 database: one file per observation.
    """
    with Level3DataBase() as db:
        db.crawl_and_process()


def delete_level0database() -> None:
    """
    Deletes the SQLite database file.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL0_DIR, "level0.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete Level0DataBase. No database found at {db_path}."
        )


def delete_leveledatabase() -> None:
    """
    Deletes the SQLite database file.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVELE_DIR, "levele.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete LevelEDataBase. No database found at {db_path}."
        )


def delete_level1database() -> None:
    """
    Deletes the SQLite database file.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL1_DIR, "level1.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete Level1DataBase. No database found at {db_path}."
        )


def delete_level1filestorage():
    logger.info("Running `delete_level1filestorage`")
    if os.path.exists(LEVEL1_DIR):
        shutil.rmtree(LEVEL1_DIR)
    if not os.path.exists(LEVEL1_DIR):
        os.makedirs(LEVEL1_DIR, exist_ok=True)
        try:
            os.chmod(LEVEL1_DIR, 0o750)
        except (AttributeError, NotImplementedError, OSError):
            pass
    logger.info("Finished `delete_level1filestorage`")


def delete_levelefilestorage():
    logger.info("Running `delete_levelefilestorage`")
    if os.path.exists(LEVELE_DIR):
        shutil.rmtree(LEVELE_DIR)
    if not os.path.exists(LEVELE_DIR):
        os.makedirs(LEVELE_DIR, exist_ok=True)
        try:
            os.chmod(LEVELE_DIR, 0o750)
        except (AttributeError, NotImplementedError, OSError):
            pass
    logger.info("Finished `delete_levelefilestorage`")


def delete_level2database() -> None:
    """
    Deletes the SQLite database file.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL2_DIR, "level2.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete Level2DataBase. No database found at {db_path}."
        )


def delete_level2filestorage():
    logger.info("Running `delete_level2filestorage`")
    if os.path.exists(LEVEL2_DIR):
        shutil.rmtree(LEVEL2_DIR)
    if not os.path.exists(LEVEL2_DIR):
        os.makedirs(LEVEL2_DIR, exist_ok=True)
        try:
            os.chmod(LEVEL2_DIR, 0o750)
        except (AttributeError, NotImplementedError, OSError):
            pass
    logger.info("Finished `delete_level2filestorage`")


def delete_level3database() -> None:
    """
    Deletes the SQLite database file.

    Raises
    ------
    FileNotFoundError
        If the database file does not exist.
    """
    db_path = os.path.join(LEVEL3_DIR, "level3.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.warning(f"Database at {db_path} has been deleted.")
    else:
        logger.warning(
            f"Tried to delete Level3DataBase. No database found at {db_path}."
        )


def delete_level3filestorage():
    logger.info("Running `delete_level3filestorage`")
    if os.path.exists(LEVEL3_DIR):
        shutil.rmtree(LEVEL3_DIR)
    if not os.path.exists(LEVEL3_DIR):
        os.makedirs(LEVEL3_DIR, exist_ok=True)
        try:
            os.chmod(LEVEL3_DIR, 0o750)
        except (AttributeError, NotImplementedError, OSError):
            pass
    logger.info("Finished `delete_level3filestorage`")


def delete_logs():
    logger.info("Running `delete_logs`")
    current_logfile = next(
        h.baseFilename
        for h in logger.handlers
        if isinstance(h, logging.FileHandler)
    )
    # Ensure directory exists
    os.makedirs(LOG_DIR, exist_ok=True)

    # Iterate over all files in the log directory
    for fname in os.listdir(LOG_DIR):
        fpath = os.path.join(LOG_DIR, fname)

        # Skip subdirs and skip the current logfile
        if not os.path.isfile(fpath):
            continue
        if os.path.abspath(fpath) == os.path.abspath(current_logfile):
            continue

        # Delete everything else
        os.remove(fpath)
    logger.info("Finished `delete_logs`")


def delete_all():
    """Clear all processing data"""
    delete_logs()
    delete_astrometrydatabase()
    delete_level0database()
    delete_leveledatabase()
    delete_levelefilestorage()
    delete_level1database()
    delete_level1filestorage()
    delete_level2database()
    delete_level2filestorage()
    delete_level3database()
    delete_level3filestorage()


def get_status():
    def get_nrows(name):
        with globals()[name]() as self:
            self.cur.execute(f"""SELECT COUNT() FROM {self.table_name}""")
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_ntargets(name):
        with globals()[name]() as self:
            self.cur.execute(
                f"""SELECT COUNT(DISTINCT targ_id) FROM {self.table_name}"""
            )
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_npointings(name):
        with globals()[name]() as self:
            self.cur.execute(
                f"""SELECT COUNT(DISTINCT start) FROM {self.table_name}"""
            )
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_nbadcrsoftver(name):
        if name in ["AstrometryDataBase"]:
            return None
        with globals()[name]() as self:
            self.cur.execute(
                f"""SELECT COUNT() FROM {self.table_name} WHERE crsoftver != ?""",
                (CRSOFTVER,),
            )
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_nbadpfsoftver(name):
        if name in ["AstrometryDataBase"]:
            return None
        with globals()[name]() as self:
            self.cur.execute(
                f"""SELECT COUNT() FROM {self.table_name} WHERE pfsoftver != ?""",
                (__version__,),
            )
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_nbadchecksum(name):
        if name in ["AstrometryDataBase"]:
            return None
        with globals()[name]() as self:
            self.cur.execute(
                f"""SELECT COUNT() FROM {self.table_name} WHERE badchecksum != ?""",
                (0,),
            )
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_nbaddatasum(name):
        if name in ["AstrometryDataBase"]:
            return None
        with globals()[name]() as self:
            self.cur.execute(
                f"""SELECT COUNT() FROM {self.table_name} WHERE baddatasum != ?""",
                (0,),
            )
            nrows = self.cur.fetchone()[0]
        return nrows

    def get_size(name):
        with globals()[name]() as self:
            size = self.size
        return np.round(size, 1)

    names = [
        "AstrometryDataBase",
        *[f"Level{level}DataBase" for level in np.arange(4)],
    ]
    r = {
        "n_row_s": [get_nrows(name) for name in names],
        "n_bad_crsoftver": [get_nbadcrsoftver(name) for name in names],
        "n_bad_pfsoftver": [get_nbadpfsoftver(name) for name in names],
        "n_bad_checksum": [get_nbadchecksum(name) for name in names],
        "n_bad_datasum": [get_nbaddatasum(name) for name in names],
        "n_unique_targets": [get_ntargets(name) for name in names],
        "n_unique_pointings": [get_npointings(name) for name in names],
        "db_size": [get_size(name) for name in names],
    }
    status = pd.DataFrame.from_dict(r).T
    status.columns = names
    return status


def get_sizes():
    def get_dir_size(path):
        if os.path.isdir(path):
            size_bytes = sum(
                p.stat().st_size for p in Path(path).rglob("*") if p.is_file()
            )
            size_gb = size_bytes / 1024**3
            return size_gb
        return 0

    def get_file_size(path):
        if os.path.isfile(path):
            return os.path.getsize(path) / (1024**3)
        return 0

    res = {
        "raw_data": get_dir_size(DATA_DIR),
        "level1_data": get_dir_size(LEVEL1_DIR),
        "level2_data": get_dir_size(LEVEL2_DIR),
        "level3_data": get_dir_size(LEVEL3_DIR),
        "astrometry_database": get_file_size(
            os.path.join(LEVEL0_DIR, "astrometry.db")
        ),
        "level0_database": get_file_size(
            os.path.join(LEVEL0_DIR, "level0.db")
        ),
        "level1_database": get_file_size(
            os.path.join(LEVEL1_DIR, "level1.db")
        ),
        "level2_database": get_file_size(
            os.path.join(LEVEL2_DIR, "level2.db")
        ),
        "level3_database": get_file_size(
            os.path.join(LEVEL3_DIR, "level3.db")
        ),
    }

    res["level1_data"] -= res["level1_database"]
    res["level2_data"] -= res["level2_database"]
    res["level2_data"] -= res["level3_database"]
    return (
        pd.DataFrame(res.items())
        .rename({0: "object", 1: "size_gb"}, axis="columns")
        .set_index("object")
        .round(1)
    )


def get_level_database(level, **kwargs):
    with globals()[f"Level{level}DataBase"]() as self:
        df = self.to_pandas(**kwargs)
    return df


def get_level_archive_manifest(level, **kwargs):
    with globals()[f"Level{level}DataBase"]() as self:
        df = self.to_archive_manifest(**kwargs)
    return df


def get_astrometry_database(**kwargs):
    with AstrometryDataBase() as self:
        df = self.to_pandas(**kwargs)
    return df


def get_target_database(**kwargs):
    with TargetDataBase() as self:
        df = self.to_pandas(**kwargs)
    return df


def get_level_paths(level=0):
    df = get_level_database(level)
    return (df.lvldir + "/" + df.lvlfilename).values


def get_soc_report():
    keys = [
        "INSTRMNT",
        "CRSOFTV",
        "TARG_ID",
        "TARG_RA",
        "TARG_DEC",
        "RA",
        "DEC",
        "ROLL",
        "POSX",
        "POSY",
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
        "COLLAPS",
        "SRT_DATE",
        "END_DATE",
        "FILETIME",
        "VITLTIME",
        "ONTARG",
        "NKEEPOUT",
        "VKEEPOUT",
        "VITLMISS",
        "APCOMP1",
        "TCENT10",
        "TCENT20",
        "TCENT30",
        "TARGCOMP",
        "TARGTIME",
        "BKG10",
        "BKG50",
        "BKG90",
        "DETTEMP1",
        "DETTEMP2",
        "LC_MED",
        "LC_MAD",
        "MAX_PIX",
        "PRECSN",
        "EXPTIME0",
    ]

    df = get_level_database(2)
    ss = []
    for ofname, fname in zip(
        df.filename, (df.lvldir + "/" + df.lvlfilename).values
    ):
        hdr = fitsio.read_header(fname, ext=0)
        r = {k: (hdr[k] if k in hdr else np.nan) for k in keys}
        r["lvlfilename"] = fname.split("/")[-1]
        ss.append(
            pd.Series(
                r,
                name=ofname,
            )
        )

    ss = pd.DataFrame(ss)
    df = get_level_database(0)
    ss = pd.concat(
        [ss, df.set_index("filename")[["jd", "date"]]], axis=1
    ).sort_values("jd")
    ss.to_csv(f"{LEVEL0_DIR}/soc_report.csv")
    return ss


def make_previews():
    df = get_level_database(2)
    with logging_redirect_tqdm():
        for fname in tqdm(
            (df.lvldir + "/" + df.lvlfilename).values, desc="Files"
        ):
            if os.path.isfile(
                fname.replace(LEVEL2_DIR, PREVIEW_DIR)[:-4] + "png"
            ):
                continue
            if os.path.isfile(fname):
                os.makedirs(
                    "/".join(
                        fname.replace(LEVEL2_DIR, PREVIEW_DIR).split("/")[:-1]
                    ),
                    exist_ok=True,
                )
                ax = open(fname).plot_data(cmap="Greys_r")  # noqa: F841
                fig = plt.gcf()
                fig.savefig(
                    fname.replace(LEVEL2_DIR, PREVIEW_DIR)[:-4] + "png",
                    dpi=250,
                    bbox_inches="tight",
                )
                plt.clf()
                plt.close()


def delete_previews():
    logger.info("Running `delete_previews`")
    if os.path.exists(PREVIEW_DIR):
        shutil.rmtree(PREVIEW_DIR)
    if not os.path.exists(PREVIEW_DIR):
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        try:
            os.chmod(PREVIEW_DIR, 0o750)
        except (AttributeError, NotImplementedError, OSError):
            pass
    logger.info("Finished `delete_previews`")
