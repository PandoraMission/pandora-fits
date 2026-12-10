# flake8: noqa W291
"""Database tools for MOC files database"""

# Standard library
import os
import sqlite3
import stat
import warnings
from datetime import timedelta
from pathlib import Path

try:
    # Third-party
    import fitsio
except ImportError:  # pragma: no cover - exercised only when fitsio is absent
    fitsio = None
# Third-party
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .. import DATA_DIR, LEVEL0_DIR, __version__, logger
from ..roll import get_roll
from ..utils import (
    CircularMeanAggregate,
    convert_time,
    get_dpc_hashkey,
    get_exposure_time,
    split_path,
    unique_by_name,
)
from . import DPC_KEYS
from .astrometry import AstrometryDataBase
from .mixins import DataBaseMixins
from .targets import TargetDataBase


def get_entry(filename, checksums=False):
    if fitsio is None:
        raise ModuleNotFoundError(
            "fitsio is required for database file parsing but is not available on this platform."
        )

    filesize = os.path.getsize(filename) / (1024 * 1024)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")  # capture all warnings

        with fitsio.FITS(filename) as hdulist:
            if len(hdulist) <= 1:
                return

            badchecksum, baddatasum = 0, 0
            if checksums:
                try:
                    hdulist[1].verify_checksum()
                except ValueError as e:
                    if "data" in str(e):
                        baddatasum += 1
                    elif "hdu" in str(e):
                        badchecksum += 1
                    else:
                        raise e

            hdr = hdulist[0].read_header()
            time = convert_time(hdr["CORSTIME"], hdr["FINETIME"])
            hdr1 = hdulist[1].read_header()
            if hdr["INSTRMNT"] == "NIRDA":
                # Imported here: nirda imports the databases.
                from ..nirda import get_nirda_acquired_duration

                exptime = get_nirda_acquired_duration(
                    hdr, hdr1["NAXIS3"] if "NAXIS3" in hdr1 else None
                )
            else:
                exptime = get_exposure_time(hdr).value

            # elif "EXPTIMEU" in hdr:
            #     if "NAXIS3" in hdr1:
            #         frame_time = (
            #             hdr["EXPTIMEU"] * hdr["FRMSCLCT"] / hdr1["NAXIS3"]
            #         ) / 1.0e6
            #     else:
            #         frame_time = (hdr["EXPTIMEU"] * hdr["FRMSCLCT"]) / 1.0e6
            # elif "EXPTIME" in hdr:
            #     if "NAXIS3" in hdr1:
            #         frame_time = (
            #             hdr["EXPTIME"] * hdr["FRMSCLCT"] / hdr1["NAXIS3"]
            #         ) / 1.0e6
            #     else:
            #         frame_time = (hdr["EXPTIME"] * hdr["FRMSCLCT"]) / 1.0e6

            # nframes = hdr1[f"NAXIS{hdr1['NAXIS']}"]
            # exptime = nframes * frame_time
            for key in ["FINETIME", "CORSTIME", "INSTRMNT"]:
                if key not in hdr:
                    return
            name, directory = split_path(filename)
            return (
                name,
                name,
                directory,
                directory,
                hdr["CRSOFTV"],
                __version__,
                hdr["FINETIME"],
                hdr["CORSTIME"],
                np.round(time.jd, 6),
                time.isot,
                exptime,
                None,
                np.round(time.jd, 6),
                hdr["INSTRMNT"],
                hdr["ROISIZEX"],
                hdr["ROISIZEY"],
                hdr["ROISTRTX"],
                hdr["ROISTRTY"],
                len(hdulist),
                "ASTROMETRY"
                in np.asarray([hdu.get_extname() for hdu in hdulist]),
                hdr["TARG_ID"] if "TARG_ID" in hdr else None,
                hdr["TARG_RA"] if "TARG_RA" in hdr else None,
                hdr["TARG_DEC"] if "TARG_DEC" in hdr else None,
                None,
                None,
                None,
                None,
                None,
                hdr1["NAXIS1"] if "NAXIS1" in hdr1 else None,
                hdr1["NAXIS2"] if "NAXIS2" in hdr1 else None,
                hdr1["NAXIS3"] if "NAXIS3" in hdr1 else None,
                hdr1["NAXIS4"] if "NAXIS4" in hdr1 else None,
                badchecksum,
                baddatasum,
                filesize,
            )


class Level0DataBase(DataBaseMixins):
    """Database for managing files that have been delivered by MOC."""

    table_name = "pointings"
    db_path = f"{LEVEL0_DIR}/level0.db"
    level = 0
    _sql_key_dict = DPC_KEYS

    # def __init__(self):
    #     self.conn = sqlite3.connect(self.db_path)
    #     self.cur = self.conn.cursor()

    #     key_string = ", ".join(
    #         [f"{key} {item}" for key, item in self._sql_key_dict.items()]
    #     )
    #     self.cur.execute(
    #         f"""
    #     CREATE TABLE IF NOT EXISTS {self.table_name} ({key_string})
    #     """
    #     )

    #     key_string = ", ".join([f"{key}" for key, item in self._sql_key_dict.items()])
    #     value_string = ", ".join(["?"] * len(self._sql_key_dict))
    #     self.update_str = f"""INSERT INTO {self.table_name}
    #     ({key_string})
    #     VALUES ({value_string})"""
    #     self.conn.commit()

    #     os.chmod(
    #         self.db_path,
    #         stat.S_IRUSR
    #         | stat.S_IWUSR  # owner: read/write
    #         | stat.S_IRGRP
    #         | stat.S_IWGRP,  # group: read/write
    #     )

    def __repr__(self):
        return f"Pandora Level{self.level}DataBase"

    # def get_entry(self, filename):
    #     filesize = os.path.getsize(filename) / (1024 * 1024)
    #     with warnings.catch_warnings(record=True) as w:
    #         warnings.simplefilter("always")  # capture all warnings

    #         with fits.open(filename, lazy_load_hdus=True) as hdulist:
    #             if len(hdulist) <= 1:
    #                 return
    #             badchecksum = len(
    #                 [warn for warn in w if "Checksum" in str(warn.message)]
    #             )
    #             baddatasum = len(
    #                 [warn for warn in w if "Datasum" in str(warn.message)]
    #             )

    #             hdr = hdulist[0].header
    #             time = (
    #                 Time("2000-01-01 12:00:00", scale="tai")
    #                 + timedelta(
    #                     seconds=hdr["CORSTIME"],
    #                     milliseconds=hdr["FINETIME"] / 1e6,
    #                 )
    #             ).utc
    #             hdr1 = hdulist[1].header

    #             if "FRMTIME" in hdr:
    #                 frame_time = hdr["FRMTIME"] / 1000
    #             elif "EXPTIMEU" in hdr:
    #                 frame_time = (
    #                     hdr["EXPTIMEU"] * hdr["FRMSCLCT"] / hdr1["NAXIS3"]
    #                 ) / 1.0e6
    #             elif "EXPTIME" in hdr:
    #                 frame_time = (
    #                     hdr["EXPTIME"] * hdr["FRMSCLCT"] / hdr1["NAXIS3"]
    #                 ) / 1.0e6

    #             nframes = hdr1[f"NAXIS{hdr1['NAXIS']}"]
    #             exptime = nframes * frame_time
    #             for key in ["FINETIME", "CORSTIME", "INSTRMNT"]:
    #                 if key not in hdr:
    #                     return
    #             return (
    #                 filename.split("/")[-1],
    #                 filename.split("/")[-1],
    #                 "/".join(filename.split("/")[:-1]),
    #                 "/".join(filename.split("/")[:-1]),
    #                 hdr["CRSOFTV"],
    #                 __version__,
    #                 hdr["FINETIME"],
    #                 hdr["CORSTIME"],
    #                 time.jd,
    #                 time.isot,
    #                 exptime,
    #                 None,
    #                 None,
    #                 None,
    #                 hdr["INSTRMNT"],
    #                 hdr["ROISIZEX"],
    #                 hdr["ROISIZEY"],
    #                 hdr["ROISTRTX"],
    #                 hdr["ROISTRTY"],
    #                 len(hdulist),
    #                 "ASTROMETRY"
    #                 in np.asarray([hdu.header["extname"] for hdu in hdulist]),
    #                 hdr["TARG_ID"] if "TARG_ID" in hdr else None,
    #                 hdr["TARG_RA"] if "TARG_RA" in hdr else None,
    #                 hdr["TARG_DEC"] if "TARG_DEC" in hdr else None,
    #                 None,
    #                 None,
    #                 None,
    #                 None,
    #                 None,
    #                 hdr1["NAXIS1"] if "NAXIS1" in hdr1 else None,
    #                 hdr1["NAXIS2"] if "NAXIS2" in hdr1 else None,
    #                 hdr1["NAXIS3"] if "NAXIS3" in hdr1 else None,
    #                 hdr1["NAXIS4"] if "NAXIS4" in hdr1 else None,
    #                 badchecksum,
    #                 baddatasum,
    #                 filesize,
    #             )

    def crawl_and_add(self, match_str=""):
        root = DATA_DIR
        for image_type in ["InfImg", "VisSci"]:
            # for path in Path(root).rglob(f"*{image_type}*.fits"):
            #     self.add_entry(self.get_entry(str(path)))
            paths = np.sort(
                [
                    str(path)
                    for path in Path(root).rglob(
                        f"*{match_str}*{image_type}*.fits"
                        if match_str != ""
                        else f"*{image_type}*.fits"
                    )
                    if self.check_filename_needs_processing(str(path))
                ]
            )
            paths = unique_by_name(paths)
            rows = []
            with logging_redirect_tqdm():
                for path in tqdm(paths, desc=f"{image_type} files"):
                    values = get_entry(path)
                    if values is not None:
                        rows.append(values)
            self.add_entries(rows)
        self.update_pointings()

    # def _update_dpc_seq_id(self):
    #     sql = f"""
    #     WITH changes AS (
    #     SELECT
    #         targ_id,
    #         CASE
    #         WHEN targ_id = LAG(targ_id) OVER (ORDER BY jd, targ_id)
    #         THEN 0          -- same target as previous row → same sequence
    #         ELSE 1          -- target changed (or first row) → new sequence
    #         END AS is_new_sequence
    #     FROM {self.table_name}
    #     ),
    #     sequences AS (
    #     SELECT
    #         targ_id,
    #         SUM(is_new_sequence) OVER (ORDER BY jd, targ_id) AS dpc_seq_id
    #     FROM changes
    #     )
    #     UPDATE {self.table_name}
    #     SET dpc_seq_id = (
    #     SELECT dpc_seq_id FROM sequences WHERE sequences.targ_id = {self.table_name}.targ_id
    #     );

    #     """
    #     self.conn.execute(sql)

    def _update_start(self):
        """Pair the NIRDA and VISDA files of each observation.

        A NIRDA file belongs to the VISDA file of the same target whose time
        span (``jd`` to ``jd + exptime``) overlaps its own the most; NIRDA
        can start up to ~17 min earlier. Both get ``start``, the VISDA
        ``jd``. A file without a partner is an incomplete observation, whose
        ``start`` is its own ``jd``. Several NIRDA files (repeat downlinks)
        can share one VISDA file.
        """
        sql = f"""
            UPDATE {self.table_name} AS n
            SET start = COALESCE(
                (
                    SELECT v.jd
                    FROM (
                        SELECT
                            jd,
                            MIN(
                                n.jd + n.exptime / 86400.0,
                                jd + exptime / 86400.0
                            ) - MAX(n.jd, jd) AS overlap
                        FROM {self.table_name}
                        WHERE instrmnt = 'VISDA'
                        AND targ_id = n.targ_id
                    ) AS v
                    WHERE v.overlap > 0
                    ORDER BY v.overlap DESC, v.jd
                    LIMIT 1
                ),
                n.jd
            )
            WHERE n.instrmnt = 'NIRDA';
            """
        self.conn.execute(sql)
        self.conn.execute(
            f"UPDATE {self.table_name} SET start = jd "
            "WHERE instrmnt != 'NIRDA';"
        )
        self.conn.commit()
        unpaired = self.conn.execute(
            f"""SELECT COUNT(*) FROM {self.table_name}
            WHERE instrmnt = 'NIRDA' AND start = jd"""
        ).fetchone()[0]
        logger.info(f"Paired observations; {unpaired} NIRDA files unpaired.")

    def _update_target(self):
        """Target coordinates of NIRDA files, whose headers lack them.

        Copied from the paired VISDA file, or for an unpaired file from the
        VISDA file of the same target nearest in time.
        """
        sql = f"""
        UPDATE {self.table_name} AS n
        SET (targ_ra, targ_dec) = (
            SELECT v.targ_ra, v.targ_dec
            FROM (
                SELECT targ_ra, targ_dec, ABS(jd - n.start) AS distance
                FROM {self.table_name}
                WHERE instrmnt = 'VISDA'
                AND targ_id = n.targ_id
                AND targ_ra IS NOT NULL
                AND targ_dec IS NOT NULL
            ) AS v
            ORDER BY v.distance
            LIMIT 1
        )
        WHERE n.instrmnt = 'NIRDA'
        AND (
            n.targ_ra IS NULL OR n.targ_ra != n.targ_ra
            OR n.targ_dec IS NULL OR n.targ_dec != n.targ_dec
        );
        """
        logger.info("Filling in NIRDA targets from VISDA files.")
        self.conn.execute(sql)
        self.conn.commit()

    def _update_pointing(self, max_gap=1.0):
        """Executed pointing (RA, Dec, roll) of every file.

        The mean onboard attitude of the target's samples within the file's
        own time span. Attitude comes from the VISDA files, so a file
        without samples (an unpaired NIRDA file) takes the pointing of the
        nearest file of the same target within ``max_gap`` days; otherwise
        its pointing is NULL.

        Parameters
        ----------
        max_gap : float
            Largest time [d] to the file whose pointing is borrowed.
        """
        self.cur.execute(
            f"ATTACH DATABASE '{LEVEL0_DIR}/astrometry.db' AS astrometry"
        )
        # RA and roll wrap at 360 deg, so they are averaged on the circle.
        self.conn.create_aggregate("CIRCULAR_AVG", 1, CircularMeanAggregate)
        # CROSS JOIN keeps the files as the outer loop and the unary + stops
        # an index on targ_id, so each file is a range search on the jd
        # index of the large astrometry table.
        self.cur.execute("DROP TABLE IF EXISTS temp.sampled")
        self.cur.execute(
            f"""CREATE TEMP TABLE sampled AS
            SELECT
                p.rowid AS p_rowid,
                p.targ_id AS targ_id,
                p.jd AS jd,
                CIRCULAR_AVG(a.ra) AS ra,
                AVG(a.dec) AS dec,
                CIRCULAR_AVG(a.roll) AS roll
            FROM {self.table_name} AS p
            CROSS JOIN astrometry.astrometry AS a
            ON +a.targ_id = p.targ_id
            AND a.jd BETWEEN p.jd AND p.jd + p.exptime / 86400.0
            GROUP BY p.rowid;"""
        )
        self.cur.execute(
            f"""UPDATE {self.table_name} AS p
            SET (ra, dec, roll) = (
                SELECT s.ra, s.dec, s.roll
                FROM (
                    SELECT
                        ra,
                        dec,
                        roll,
                        p_rowid != p.rowid AS borrowed,
                        ABS(jd - p.jd) AS distance
                    FROM sampled
                    WHERE targ_id = p.targ_id
                ) AS s
                WHERE s.distance <= ?
                ORDER BY s.borrowed, s.distance
                LIMIT 1
            );""",
            (max_gap,),
        )
        self.conn.commit()
        sampled, missing = self.cur.execute(
            f"""SELECT
                (SELECT COUNT(*) FROM sampled),
                (SELECT COUNT(*) FROM {self.table_name} WHERE ra IS NULL)"""
        ).fetchone()
        self.cur.execute("DROP TABLE temp.sampled")
        self.cur.execute("DETACH DATABASE astrometry;")
        self.conn.commit()
        logger.info(
            f"Pointing from attitude samples for {sampled} files; "
            f"{missing} files without pointing."
        )

    # def _update_roll(self):
    #     df = pd.read_sql_query(
    #         f"SELECT start, targ_ra, targ_dec FROM {self.table_name} WHERE start = jd",
    #         self.conn,
    #     )
    #     df["targ_rll"] = [
    #         get_roll(Time(start, format="jd"), SkyCoord(ra, dec, unit="deg"))[0].value
    #         for start, ra, dec in df.values
    #     ]

    #     # 1) write df to a temp table
    #     df.to_sql("roll_map", self.conn, if_exists="replace", index=False)

    #     # 2) (optional but strongly recommended) index the join keys in both tables
    #     self.cur.execute(
    #         f"CREATE INDEX IF NOT EXISTS idx_main_keys ON {self.table_name}(start, targ_ra, targ_dec)"
    #     )
    #     self.cur.execute(
    #         "CREATE INDEX IF NOT EXISTS idx_map_keys  ON roll_map(start, targ_ra, targ_dec)"
    #     )
    #     self.conn.commit()

    #     # 3) update matching rows (fills duplicates in main table too)
    #     self.cur.execute(
    #         f"""
    #     UPDATE {self.table_name}
    #     SET targ_rll = (
    #     SELECT m.targ_rll
    #     FROM roll_map m
    #     WHERE m.start = {self.table_name}.start
    #         AND m.targ_ra    = {self.table_name}.targ_ra
    #         AND m.targ_dec   = {self.table_name}.targ_dec
    #     )
    #     WHERE EXISTS (
    #     SELECT 1
    #     FROM roll_map m
    #     WHERE m.start = {self.table_name}.start
    #         AND m.targ_ra    = {self.table_name}.targ_ra
    #         AND m.targ_dec   = {self.table_name}.targ_dec
    #     );
    #     """
    #     )
    #     self.conn.commit()
    #     self.cur.execute("DROP TABLE IF EXISTS roll_map")
    #     self.conn.commit()

    # def _update_target_from_SOC(self):
    #     # This makes sure the database exists
    #     TargetDataBase()
    #     self.cur.execute(f"ATTACH DATABASE '{LEVEL0_DIR}/targets.db' AS targets")

    #     # If there are nans in the targ_ra, targ_dec, fill them in with the most recent values from the SOC before the data.
    #     sql = """UPDATE pointings
    #             SET
    #             targ_ra = (
    #                 SELECT e.targ_ra
    #                 FROM targets e
    #                 WHERE e.targ_id = pointings.targ_id
    #                 AND e.created <= pointings.start
    #                 db_path = os.path.join(LEVEL0_DIR, "level0.db")
    #                 AND e.targ_ra = e.targ_ra
    #                 ORDER BY e.created DESC
    #                 LIMIT 1
    #             ),
    #             targ_dec = (
    #                 SELECT e.targ_dec
    #                         basename = os.path.basename(filename)
    #                         dirname = os.path.dirname(filename)
    #                 FROM targets e
    #                             basename,
    #                             basename,
    #                             dirname,
    #                             dirname,
    #                 ORDER BY e.created DESC
    #                 LIMIT 1
    #             )
    #             WHERE
    #             (
    #                 pointings.targ_ra IS NULL OR pointings.targ_ra != pointings.targ_ra
    #                 OR pointings.targ_dec IS NULL OR pointings.targ_dec != pointings.targ_dec
    #             )
    #             AND EXISTS (
    #                 SELECT 1
    #                 FROM targets e
    #                 WHERE e.targ_id = pointings.targ_id
    #                 AND e.created <= pointings.start
    #             );"""

    #     logger.info("Filling in nan targets with recent SOC data.")

    #     self.conn.execute(sql)
    #     self.conn.commit()

    #     # If that doesn't work select any matching target ID
    #     sql = """
    #         UPDATE pointings
    #         SET
    #         targ_ra = (
    #             SELECT t.targ_ra
    #             FROM targets.targets t
    #             WHERE t.targ_id = pointings.targ_id
    #             AND t.targ_ra IS NOT NULL
    #             AND t.targ_ra = t.targ_ra
    #             ORDER BY t.created ASC
    #             LIMIT 1
    #         ),
    #         targ_dec = (
    #             SELECT t.targ_dec
    #             FROM targets.targets t
    #                         f"ATTACH DATABASE '{os.path.join(LEVEL0_DIR, 'targets.db')}' AS targets"
    #             AND t.targ_dec IS NOT NULL
    #             AND t.targ_dec = t.targ_dec
    #                         f"ATTACH DATABASE '{os.path.join(LEVEL0_DIR, 'astrometry.db')}' AS astrometry"
    #             LIMIT 1
    #         )
    #         WHERE
    #         (pointings.targ_ra IS NULL OR pointings.targ_ra != pointings.targ_ra
    #         OR pointings.targ_dec IS NULL OR pointings.targ_dec != pointings.targ_dec)
    #         AND EXISTS (
    #             SELECT 1
    #             FROM targets.targets t
    #             WHERE t.targ_id = pointings.targ_id
    #         );
    #         """

    #     self.conn.execute(sql)
    #     self.conn.commit()
    #     logger.info("Filling in remaining nan targets with any SOC data.")

    #     self.cur.execute("DETACH DATABASE targets;")

    #     def _update_roll_from_SOC(self):
    #         # This makes sure the database exists
    #         TargetDataBase()
    #         self.cur.execute(f"ATTACH DATABASE '{LEVEL0_DIR}/targets.db' AS targets")

    #         sql = """UPDATE pointings
    # SET
    #   targ_rll = (
    #     SELECT t.boresight_roll
    #     FROM targets.targets AS t
    #     WHERE t.targ_id = pointings.targ_id
    #       AND pointings.start BETWEEN t.visit_start AND t.visit_end
    #     LIMIT 1
    #   ),
    #   targ_rll_type = 'SOC'
    # WHERE targ_rll IS NULL OR targ_rll != targ_rll
    #   AND EXISTS (
    #     SELECT 1
    #     FROM targets.targets AS t
    #     WHERE t.targ_id = pointings.targ_id
    #       AND pointings.start BETWEEN t.visit_start AND t.visit_end
    #   );"""

    # self.conn.execute(sql)
    # self.conn.commit()
    # logger.info("Filling in targ_rll with SOC data.")
    # self.cur.execute("DETACH DATABASE targets;")

    # def _update_roll_from_SOC(self):
    #     df = pd.read_sql_query(
    #         f"SELECT start, targ_id, targ_ra, targ_dec, targ_rll FROM {self.table_name} WHERE start = jd and (targ_rll is NULL OR targ_rll != targ_rll)",
    #         self.conn,
    #     )
    #     with TargetDataBase() as db:
    #         for idx in df.index:
    #             query = f"SELECT visit_start, visit_end, targ_id, targ_ra, targ_dec, boresight_roll FROM {db.table_name} WHERE visit_start <= {df.iloc[idx]['start']} AND visit_end >= {df.iloc[idx]['start']} AND targ_id = '{df.iloc[idx]['targ_id']}'"
    #             targets = pd.read_sql_query(
    #                 query,
    #                 db.conn,
    #             )
    #             if len(targets) >= 1:
    #                 df.loc[idx, "targ_rll"] = targets.iloc[0]["boresight_roll"]
    #                 df.loc[idx, "targ_rll_type"] = "SOC"
    #             else:
    #                 df.loc[idx, "targ_rll"] = get_roll(
    #                     Time(df.loc[idx, "start"], format="jd"),
    #                     SkyCoord(
    #                         df.loc[idx, "targ_ra"],
    #                         df.loc[idx, "targ_dec"],
    #                         unit="deg",
    #                     ),
    #                 )[0].value
    #                 df.loc[idx, "targ_rll_type"] = "DPC PREDICT"

    #     # 1) write df to a temp table
    #     df.to_sql("roll_map", self.conn, if_exists="replace", index=False)

    #     # 2) (optional but strongly recommended) index the join keys in both tables
    #     self.cur.execute(
    #         f"CREATE INDEX IF NOT EXISTS idx_main_keys ON {self.table_name}(start, targ_ra, targ_dec)"
    #     )
    #     self.cur.execute(
    #         "CREATE INDEX IF NOT EXISTS idx_map_keys  ON roll_map(start, targ_ra, targ_dec)"
    #     )
    #     self.conn.commit()

    #     # 3) update matching rows (fills duplicates in main table too)
    #     for attr in ["targ_rll", "targ_rll_type"]:
    #         self.cur.execute(
    #             f"""
    #         UPDATE {self.table_name}
    #         SET {attr} = (
    #         SELECT m.{attr}
    #         FROM roll_map m
    #         WHERE m.start = {self.table_name}.start
    #             AND m.targ_ra    = {self.table_name}.targ_ra
    #             AND m.targ_dec   = {self.table_name}.targ_dec
    #         )
    #         WHERE EXISTS (
    #         SELECT 1
    #         FROM roll_map m
    #         WHERE m.start = {self.table_name}.start
    #             AND m.targ_ra    = {self.table_name}.targ_ra
    #             AND m.targ_dec   = {self.table_name}.targ_dec
    #         );
    #         """
    #         )
    #         self.conn.commit()

    #     self.cur.execute("DROP TABLE IF EXISTS roll_map")
    #     self.conn.commit()

    # def _update_pointing_from_payload(self):
    #     # This makes sure the database exists
    #     AstrometryDataBase()
    #     self.cur.execute(f"ATTACH DATABASE '{LEVEL0_DIR}/astrometry.db' AS astrometry")

    #     # If there are nans in the targ_ra, targ_dec, fill them in with the most recent values from the SOC before the data.
    #     for attr in ["ra", "dec", "roll"]:
    #         sql = f"""UPDATE pointings AS p
    #                 SET {attr} = (
    #                     SELECT AVG(a.{attr})
    #                     FROM astrometry.astrometry AS a
    #                     WHERE a.jd >= (p.start - 30/86400)
    #                     AND a.jd <  p.start + (p.exptime / 86400.0) + (30/86400)
    #                 );"""

    #         self.conn.execute(sql)
    #         self.conn.commit()

    #     logger.info("Filled in on board pointing result for exact matches.")
    #     self.cur.execute("DETACH DATABASE astrometry;")

    def _update_dpc_hash_key(self):
        # Every key is recomputed, since the target of a NIRDA file can be
        # filled in after its key was first made.
        self.cur = self.conn.cursor()

        self.cur.execute(
            """
            SELECT DISTINCT targ_id, targ_ra, targ_dec
            FROM pointings
        """
        )

        rows = self.cur.fetchall()
        hash_rows = []
        for targ_id, ra, dec in rows:
            hk = get_dpc_hashkey(targ_id, ra, dec)
            hash_rows.append((hk, targ_id, ra, dec))
        self.cur.executemany(
            """
            UPDATE pointings
            SET dpc_hash_key = ?
            WHERE targ_id = ?
            AND targ_ra IS ?
            AND targ_dec IS ?
        """,
            hash_rows,
        )
        self.conn.commit()
        logger.info("Filled in DPC hash keys.")

    def update_pointings(self):
        self._update_start()
        self._update_target()
        self._update_pointing()
        self._update_dpc_hash_key()
        # self._update_pointing_from_payload()
        # self._update_dpc_seq_id()
        # self._update_target_from_SOC()
        # self._update_roll_from_SOC()
        # self._update_pointing_from_payload()
        # self._update_dpc_hash_key()
        # self._update_roll()
