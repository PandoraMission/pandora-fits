# flake8: noqa W291
"""Tools for keeping a database of pandora files"""

# Standard library
import os
import sqlite3
import stat

# Third-party
import astropy.units as u
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from .. import LEVEL0_DIR, LEVELE_DIR, __version__, logger
from ..utils import get_dpc_hashkey
from .engineering import EngineeringDataBase, PayloadDataBase
from .mixins import DataBaseMixins, ProcessingQueueMixins


def get_engineering_fits(time_range):
    """Level E file: engineering and payload telemetry within ``time_range``.

    ``jd`` in both tables is a TAI JD (the packet times), marked by
    ``TIMESYS = 'TAI'``; science files are in UTC, 37 s behind TAI.
    ``time_range`` is passed to the databases: ``Time`` objects in any scale,
    or TAI JDs.
    """
    pri = fits.PrimaryHDU()
    pri.header["PFTIME"] = (
        Time.now().isot,
        "Pandora DPC Processing Time",
    )
    hdulist = [pri]
    for database, name in [
        (EngineeringDataBase, "ENGINEERING"),
        (PayloadDataBase, "PAYLOAD"),
    ]:
        with database() as self:
            df = self.to_pandas(time_range=time_range)
        hdu = fits.BinTableHDU(Table.from_pandas(df), name=name)
        hdu.header["TIMESYS"] = ("TAI", "time scale of jd")
        hdulist.append(hdu)
    return fits.HDUList(hdulist)


class LevelEDataBase(ProcessingQueueMixins, DataBaseMixins):
    """Database for managing Level E (engineering) files."""

    table_name = "pointings"
    db_path = os.path.join(LEVELE_DIR, "levele.db")
    level = "E"
    level_dir = LEVELE_DIR
    # Telemetry can arrive after the science data, so an engineering file
    # made within this many days of its observation is made again.
    stale_days = 15

    _sql_key_dict = {
        "filename": "TEXT PRIMARY KEY",
        "lvlfilename": "TEXT",
        "dir": "TEXT",
        "lvldir": "TEXT",
        "jd": "FLOAT",
        "create_time": "FLOAT",
    }

    def __init__(self):
        super().__init__()
        self.cur.execute(
            f"ATTACH DATABASE '{os.path.join(LEVEL0_DIR, 'level0.db')}' AS level0"
        )
        # A remade engineering file replaces its earlier entry.
        self.update_str = self.update_str.replace(
            "INSERT INTO", "INSERT OR REPLACE INTO", 1
        )

    def __repr__(self):
        return f"Pandora Level{self.level}DataBase"

    @property
    def _to_process_sql(self):
        # Files with valid checksums that have no engineering file yet, or
        # whose engineering file was made too soon after the observation.
        return f"""
            FROM level0.pointings AS src
            LEFT JOIN pointings AS dst
                 ON src.filename = dst.filename
            WHERE (src.badchecksum = 0 AND src.baddatasum = 0)
              AND (
                  dst.filename IS NULL
                  OR (dst.create_time - dst.jd) < {self.stale_days}
              )
        """

    def get_files_to_process(self, nchunks=None, chunk=None):
        files = self.get_x_to_process(
            x="src.lvldir, src.lvlfilename",
            nchunks=nchunks,
            chunk=chunk,
        )
        return [os.path.join(f[0], f[1]) for f in files]

    # def n_files_to_process(self):
    #     return self.get_x_to_process(x="COUNT()", nchunks=None, chunk=None)[0]

    # def get_pointings_to_process(self, nchunks=None, chunk=None):
    #     return self.get_x_to_process(
    #         x="src.targ_ra, src.targ_dec, src.targ_rll",
    #         nchunks=nchunks,
    #         chunk=chunk,
    #     )

    def get_entry(self, filename):
        fname = os.path.basename(filename)
        self.cur.execute(
            f"SELECT * FROM level0.pointings WHERE lvlfilename=?",
            (fname,),
        )
        row = self.cur.fetchone()
        output_filename = self.get_output_filename(filename)
        lvldir, lvlfilename = os.path.split(output_filename)
        return (row[0], lvlfilename, row[2], lvldir, row[8], Time.now().jd)

    def get_output_filename(self, filename):
        fname = os.path.basename(filename)
        self.cur.execute(
            f"SELECT filename, start, targ_id, targ_ra, targ_dec FROM level0.pointings WHERE lvlfilename=?",
            (fname,),
        )
        row = self.cur.fetchone()
        if row is None:
            return None
        t = Time(row[1], format="jd").to_datetime()
        targ_id, targ_ra, targ_dec = row[2:]
        fname = row[0]

        fname_no_suffix, suffix = os.path.splitext(fname)
        return os.path.join(
            self.level_dir,
            str(t.year),
            str(t.month),
            str(t.day),
            get_dpc_hashkey(targ_id, targ_ra, targ_dec),
            f"{fname_no_suffix}_v{__version__.replace('.', '-')}_eng{suffix}",
        )

    def process(self, filename, **kwargs):
        logger.info(f"Processing {filename} engineering data.")
        logger.info("Ensuring file directory present.")
        path = self.get_output_filename(filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fname = os.path.basename(filename)
        self.cur.execute(
            f"SELECT jd, exptime FROM level0.pointings WHERE lvlfilename=?",
            (fname,),
        )
        # The file's own start (`start` is the observation's).
        start, exptime = self.cur.fetchone()
        # Level 0 jd is UTC; the telemetry databases convert it to TAI.
        start = Time(start, format="jd", scale="utc")
        hdulist = get_engineering_fits(
            (start - 600 * u.s, start + (exptime + 600) * u.s)
        )

        hdulist.writeto(path, overwrite=True, checksum=True)
        logger.info(f"Wrote {os.path.basename(filename)} to {path}")
        return self.get_entry(filename)

    def crawl_and_process(self, nchunks=None, chunk=None):
        paths = self.get_files_to_process(nchunks=nchunks, chunk=chunk)
        for path in paths:
            try:
                entry = self.process(
                    path,
                )
                self.add_entry(entry)
            except Exception:
                logger.exception(
                    f"Error while creating engineering file. Skipping."
                )
