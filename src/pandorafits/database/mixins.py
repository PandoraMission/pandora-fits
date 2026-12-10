"""Mixins for databases"""

# Standard library
import os
import sqlite3
import stat
import zlib
from datetime import datetime, timezone
from pathlib import Path

# Third-party
import numpy as np
import pandas as pd
from astropy.time import Time

from .. import logger  # noqa
from .. import LEVEL0_DIR, LEVEL1_DIR, LEVEL2_DIR, LEVEL3_DIR  # noqa
from . import is_banned, is_product


def _process_time(time):
    if isinstance(time, Time):
        time = time.jd
    elif not isinstance(time, float):
        try:
            time = Time(time).jd
        except ValueError:
            raise ValueError("`time_range` must be in JD.")
    return time


def file_chunk(filename, nchunks):
    """Chunk (0 to `nchunks` - 1) that a file belongs to.

    From a stable hash of the file name, so a file stays in its chunk
    however many other files are still waiting to be processed.
    """
    return zlib.crc32(Path(filename).name.encode()) % nchunks


class ProcessingQueueMixins:
    """Selection of the files a processing database still has to process.

    Classes define `_to_process_sql`, the ``FROM ... WHERE ...`` part of a
    query over the source table ``src`` (joined with this database's table
    ``dst``) that selects the files to process.
    """

    @property
    def n_files_to_process(self):
        self.cur.execute(f"SELECT COUNT() {self._to_process_sql}")
        return self.cur.fetchone()[0]

    def get_x_to_process(self, x, nchunks=None, chunk=None):
        """Columns `x` of the files to process, in file name order.

        With `nchunks` and `chunk`, only the files of that chunk (see
        `file_chunk`), so separate runs share the files without overlap.
        """
        self.cur.execute(
            f"SELECT src.filename, {x} {self._to_process_sql} "
            "ORDER BY src.filename"
        )
        rows = self.cur.fetchall()
        if nchunks is not None and chunk is not None:
            rows = [
                row for row in rows if file_chunk(row[0], nchunks) == chunk
            ]
        return [row[1:] for row in rows]


class DataBaseMixins:
    def __init__(self):
        self.conn = sqlite3.connect(self.db_path)
        self.cur = self.conn.cursor()

        key_string = ", ".join(
            [f"{key} {item}" for key, item in self._sql_key_dict.items()]
        )
        self.cur.execute(
            f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} ({key_string})
        """
        )
        key_string = ", ".join(
            [f"{key}" for key, item in self._sql_key_dict.items()]
        )
        value_string = ", ".join(["?"] * len(self._sql_key_dict))
        self.update_str = f"""INSERT INTO {self.table_name} ({key_string}) VALUES ({value_string})"""
        if "filename" in self._sql_key_dict.keys():
            self.cur.execute(
                f"""CREATE INDEX IF NOT EXISTS  idx_filename ON {self.table_name}(filename);"""
            )
        if "jd" in self._sql_key_dict.keys():
            self.cur.execute(
                f"""CREATE INDEX IF NOT EXISTS  idx_jd ON {self.table_name}(jd);"""
            )
        if "start" in self._sql_key_dict.keys():
            self.cur.execute(
                f"""CREATE INDEX IF NOT EXISTS  idx_start ON {self.table_name}(start);"""
            )

        self.conn.commit()

        try:
            os.chmod(
                self.db_path,
                stat.S_IRUSR
                | stat.S_IWUSR  # owner: read/write
                | stat.S_IRGRP
                | stat.S_IWGRP,  # group: read/write
            )
        except (AttributeError, NotImplementedError, OSError):
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Closes the database connection."""
        if self.conn:
            self.conn.close()

    @property
    def size(self):
        return os.path.getsize(self.db_path) / (1024**2)

    def add_entry(self, values):
        if values is not None:
            self.cur.execute(
                self.update_str,
                values,
            )
            self.conn.commit()

    def add_entries(self, values):
        self.cur.executemany(
            self.update_str,
            [v for v in values if v is not None],
        )
        self.conn.commit()

    def to_pandas(self, time_range=None, columns=None, **kwargs):
        if columns is None:
            columns = "*"
        elif isinstance(columns, list):
            columns = ", ".join(columns)
        elif isinstance(columns, str):
            pass
        else:
            raise ValueError(
                "Can not parse `columns`, select the columns you need."
            )
        sql = f"SELECT {columns} FROM {self.table_name}"
        params = []

        where_clauses = []

        if time_range is not None:
            start, end = _process_time(time_range[0]), _process_time(
                time_range[1]
            )
            start, end = np.sort([start, end])
            where_clauses.append("jd BETWEEN ? AND ?")
            params.extend([start, end])

        for kwarg in kwargs.items():
            if kwarg[1] is not None:
                where_clauses.append(f"{kwarg[0]} = ?")
                params.append(kwarg[1])

        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)

        return pd.read_sql_query(sql, self.conn, params=params)

    def check_filename_needs_processing(self, filename):
        fname = Path(filename).name
        if is_banned(filename) or is_product(filename):
            # Automatically skip
            return False
        self.cur.execute(
            f"SELECT 1 FROM {self.table_name} WHERE filename=?",
            (fname,),
        )
        return self.cur.fetchone() is None

    def get_status(self):
        sql = f"""SELECT jd FROM {self.table_name} ORDER BY jd LIMIT 1;"""
        try:
            start = Time(pd.read_sql_query(sql, self.conn).jd[0], format="jd")
        except KeyError:
            start = np.nan
        sql = f"""SELECT jd FROM {self.table_name} ORDER BY jd DESC LIMIT 1;"""
        try:
            end = Time(pd.read_sql_query(sql, self.conn).jd[0], format="jd")
        except KeyError:
            end = np.nan
        return pd.DataFrame(
            np.asarray(
                [
                    start.isot if isinstance(start, Time) else np.nan,
                    end.isot if isinstance(end, Time) else np.nan,
                ]
            )[None, :],
            columns=["start", "end"],
            index=[self.__class__.__name__],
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


# adding Roll
# adding Comment
# adding Hashkey comment

# email aurora meca mike emily the example L1 manifest.
# email same about the directory structure expectations on the supercomputer
# run the database on supercomputer to give correct directory structure
# set up a DPC-DAC meeting each week for data delivery hand off


class ArchiveDataBaseMixins:
    def to_archive_manifest(self):
        logger.info(f"Creating Level {self.level} archive manifest.")
        manifest_path = os.path.join(
            globals()[f"LEVEL{self.level}_DIR"],
            f"level{self.level}_manifest.csv",
        )
        columns = [
            "Target Name",
            "RA",
            "Dec",
            "Roll",
            "Obs. Date Start UT",
            "Obs. Date Start",
            "Obs. Date End UT",
            "Obs. Date End",
            "Level of file",
            "Detector",
            "Processing version",
            "Full file path",
            "Filename",
            "Processing Date",
            "Delivery Date",
            "DPC Hashkey",
        ]
        df = self.to_pandas()
        df["lvlfilepath"] = df.lvldir + "/" + df.lvlfilename
        k = np.asarray(
            [os.path.isfile(path) for path in df.lvlfilepath.values]
        )
        if not k.any():
            logger.info(
                f"No files found for level {self.level} archive manifest. Storing at {manifest_path}"
            )
            return pd.DataFrame(columns=columns)
        adf = (
            df[k][
                [
                    "targ_id",
                    "targ_ra",
                    "targ_dec",
                    "roll",
                    "dpc_hash_key",
                    "jd",
                    "instrmnt",
                    "pfsoftver",
                    "lvlfilepath",
                    "exptime",
                ]
            ]
            .copy()
            .reset_index(drop=True)
        )
        adf.loc[:, "Obs. Date Start UT"] = Time(
            adf.jd.values, format="jd"
        ).isot
        adf.loc[:, "Obs. Date End"] = (
            adf["jd"].values.copy() + adf.exptime.values.copy() / 86400.0
        )
        adf.loc[:, "Obs. Date End UT"] = Time(
            adf["Obs. Date End"].values.copy(), format="jd"
        ).isot
        adf["Level of file"] = self.level
        adf["Processing Date"] = [
            datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
            .replace(tzinfo=None)
            .isoformat(timespec="milliseconds")
            for path in adf["lvlfilepath"]
        ]
        adf["Delivery Date"] = Time.now().isot
        adf["Filename"] = [Path(path).name for path in adf.lvlfilepath.values]
        adf = adf.rename(
            {
                "targ_id": "Target Name",
                "targ_ra": "RA",
                "targ_dec": "Dec",
                "roll": "Roll",
                "jd": "Obs. Date Start",
                "instrmnt": "Detector",
                "pfsoftver": "Processing version",
                "lvlfilepath": "Full file path",
                "dpc_hash_key": "DPC Hashkey",
            },
            axis="columns",
        )
        adf = adf[columns]
        adf["Comment"] = ""
        logger.info(f"Archive manifest stored at {manifest_path}")
        adf.to_csv(manifest_path, index=False)
        return adf
