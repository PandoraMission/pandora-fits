"""Database of Level 3 files, one per observation."""

# Standard library
import os

# Third-party
import pandas as pd
from astropy.time import Time

from .. import LEVEL3_DIR, __version__, logger
from ..utils import get_dpc_hashkey
from . import DPC_KEYS
from .level0 import Level0DataBase
from .level2 import Level2DataBase
from .mixins import ArchiveDataBaseMixins, DataBaseMixins, file_chunk


class Level3DataBase(ArchiveDataBaseMixins, DataBaseMixins):
    """Database for managing Level 3 files.

    An observation is the Level 2 files of one target that share a Level 0
    ``start`` (see `Level0DataBase._update_start`): a NIRDA file, a VISDA
    file, or both. Each row describes one observation, with the Level 0 row
    of its VISDA file (else its NIRDA file) and the names of both Level 0
    files.
    """

    table_name = "pointings"
    db_path = os.path.join(LEVEL3_DIR, "level3.db")
    level = 3
    level_dir = LEVEL3_DIR
    _sql_key_dict = {**DPC_KEYS, "nirda_file": "TEXT", "visda_file": "TEXT"}

    def __init__(self):
        super().__init__()
        for name, database in [
            ("level0", Level0DataBase),
            ("level2", Level2DataBase),
        ]:
            self.cur.execute(
                f"ATTACH DATABASE ? AS {name}", (database.db_path,)
            )

    def __repr__(self):
        return f"Pandora Level{self.level}DataBase"

    @property
    def observations(self):
        """Observations of the Level 2 files, one row each.

        Membership comes from Level 0, which is updated as files arrive. Of
        repeated downlinks of one file, the longest is used.
        """
        files = pd.read_sql_query(
            """
            SELECT l0.filename, l2.lvldir, l2.lvlfilename, l0.instrmnt,
                l0.targ_id, l0.start, l0.exptime
            FROM level2.pointings AS l2
            JOIN level0.pointings AS l0
            ON l0.filename = l2.filename
            WHERE (l0.instrmnt = 'NIRDA' AND l0.filename LIKE '%InfImg%')
            OR (l0.instrmnt = 'VISDA' AND l0.filename LIKE '%VisSci%')
            ORDER BY l0.exptime DESC, l0.filename
            """,
            self.conn,
        )
        files = files.drop_duplicates(["targ_id", "start", "instrmnt"])
        files["path"] = files.lvldir + "/" + files.lvlfilename
        observations = files.pivot(
            index=["targ_id", "start"],
            columns="instrmnt",
            values=["filename", "path"],
        )
        observations.columns = [
            f"{instrument.lower()}_{column.replace('filename', 'file')}"
            for column, instrument in observations.columns
        ]
        for column in ["nirda_file", "visda_file", "nirda_path", "visda_path"]:
            if column not in observations:
                observations[column] = None
        return (
            observations.astype(object)
            .where(observations.notna(), None)
            .reset_index()
        )

    def get_observations_to_process(self, nchunks=None, chunk=None):
        """Observations without a Level 3 file, or whose files changed.

        With `nchunks` and `chunk`, only the observations of that chunk (see
        `file_chunk`).

        Returns
        -------
        pandas.DataFrame
            One row per observation: targ_id, start, and the Level 0 file
            names and Level 2 paths of each detector (None if missing).
        """
        observations = self.observations
        done = pd.read_sql_query(
            f"SELECT targ_id, start, nirda_file, visda_file "
            f"FROM {self.table_name}",
            self.conn,
        )
        merged = observations.merge(
            done,
            on=["targ_id", "start"],
            how="left",
            suffixes=("", "_done"),
            indicator=True,
        )
        changed = merged._merge == "left_only"
        for column in ["nirda_file", "visda_file"]:
            changed |= merged[column].fillna("") != merged[
                f"{column}_done"
            ].fillna("")
        observations = observations[changed.values]
        if nchunks is not None and chunk is not None:
            keys = observations.targ_id + "_" + observations.start.astype(str)
            observations = observations[
                [file_chunk(key, nchunks) == chunk for key in keys]
            ]
        return observations.reset_index(drop=True)

    @property
    def n_files_to_process(self):
        return len(self.get_observations_to_process())

    def get_output_filename(self, targ_id, start, targ_ra, targ_dec):
        t = Time(start, format="jd")
        date = t.to_datetime()
        return os.path.join(
            self.level_dir,
            str(date.year),
            str(date.month),
            str(date.day),
            get_dpc_hashkey(targ_id, targ_ra, targ_dec),
            f"{t.strftime('%Y-%m-%d__%H-%M-%S')}_{targ_id}"
            f"_v{__version__.replace('.', '-')}_l3.fits",
        )

    def process(self, observation):
        """Write the Level 3 file of an observation (a row of
        `get_observations_to_process`) and return its database entry."""
        # Imported here: the HDUList modules import the databases.
        from ..io import open as pandora_open
        from ..level3 import Level3HDUList

        anchor = observation.visda_file or observation.nirda_file
        self.cur.execute(
            "SELECT * FROM level0.pointings WHERE filename = ?", (anchor,)
        )
        entry = dict(zip(DPC_KEYS, self.cur.fetchone()))
        path = self.get_output_filename(
            observation.targ_id,
            observation.start,
            entry["targ_ra"],
            entry["targ_dec"],
        )
        logger.info(f"Processing observation to Level 3: {path}")
        hdulists = [
            pandora_open(level2_path)
            for level2_path in [observation.nirda_path, observation.visda_path]
            if level2_path is not None
        ]
        try:
            level3 = Level3HDUList.from_level2(*hdulists)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            level3.writeto(path, overwrite=True)
        finally:
            for hdulist in hdulists:
                hdulist.close()
        lvldir, lvlfilename = os.path.split(path)
        entry.update(
            filename=lvlfilename,
            lvlfilename=lvlfilename,
            dir=lvldir,
            lvldir=lvldir,
            pfsoftver=__version__,
            instrmnt="+".join(level3.instruments),
            filesize=os.path.getsize(path) / (1024 * 1024),
            nirda_file=observation.nirda_file,
            visda_file=observation.visda_file,
        )
        return tuple(entry.get(key) for key in self._sql_key_dict)

    def add_entry(self, values):
        """Add an observation, replacing an earlier entry for it."""
        entry = dict(zip(self._sql_key_dict, values))
        self.cur.execute(
            f"DELETE FROM {self.table_name} WHERE targ_id = ? AND start = ?",
            (entry["targ_id"], entry["start"]),
        )
        super().add_entry(values)

    def crawl_and_process(self, nchunks=None, chunk=None):
        observations = self.get_observations_to_process(nchunks, chunk)
        for observation in observations.itertuples():
            try:
                self.add_entry(self.process(observation))
            except Exception:
                logger.exception(
                    "Error while making the Level 3 file of "
                    f"{observation.targ_id} at JD {observation.start}. "
                    "Skipping."
                )
