# Standard library
import sqlite3

# Third-party
import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

# First-party/Local
import pandorafits as pf
from pandorafits import __version__
from pandorafits.database import DPC_KEYS
from pandorafits.database import level3 as level3_module
from pandorafits.database.level3 import Level3DataBase
from pandorafits.level3 import Level3HDUList
from pandorafits.nirda import NIRDALevel1HDUList, NIRDALevel2HDUList
from pandorafits.visda import VISDALevel2HDUList

JD0 = 2461300.0
DAY = 86400
VERSION = __version__.replace(".", "-")

LEVEL2_CLASSES = {"NIRDA": NIRDALevel2HDUList, "VISDA": VISDALevel2HDUList}


def level2(instrument, start, nframes, exptime, targ_id="A", ra=100.0):
    """A small Level 2 file: frames of `exptime` seconds from `start`
    seconds after JD0, timed at mid-exposure."""
    middle = JD0 + (start + exptime * (np.arange(nframes) + 0.5)) / DAY
    time = fits.ImageHDU(middle, name="TIME")
    time.header["TIMEPIXR"] = 0.5
    exposure = fits.ImageHDU(np.full(nframes, float(exptime)), name="EXPTIME")
    exposure.header["UNIT"] = "s"
    primary = fits.PrimaryHDU()
    for key, value in [
        ("TELESCOP", "NASA Pandora"),
        ("INSTRMNT", instrument),
        ("PFCLASS", f"{instrument}Level2HDUList"),
        ("TARG_ID", targ_id),
        ("TARG_RA", ra),
        ("TARG_DEC", -5.0),
        ("RA", ra + 0.001),
        ("DEC", -5.0),
        ("ROLL", 10.0),
        ("J_M", 8.0),
    ]:
        primary.header[key] = value
    return LEVEL2_CLASSES[instrument](
        fits.HDUList([primary, time, exposure]), validate=False
    )


def test_level3_from_both_detectors(tmp_path):
    # NIRDA starts 40 s before VISDA; its coordinates differ so the test
    # shows which file the target cards come from.
    nirda = level2("NIRDA", -40, 30, 6.3, ra=101.0)
    visda = level2("VISDA", 0, 20, 10.0)
    path = tmp_path / "level3.fits"
    nirda.to_level3(visda).writeto(path)

    level3 = pf.open(path)
    assert isinstance(level3, Level3HDUList)
    Level3HDUList(level3, warn=False)
    header = level3[0].header
    assert header["TARG_ID"] == "A" and header["TARG_RA"] == 100.0
    assert header["J_M"] == 8.0
    assert header["HASNIRDA"] and header["HASVISDA"]
    assert level3.instruments == ["NIRDA", "VISDA"]
    for instrument, hdulist in [("NIRDA", nirda), ("VISDA", visda)]:
        frames = level3[f"{instrument}_FRAMES"]
        assert frames.header["INSTRMNT"] == instrument
        assert np.allclose(frames.data["TIME"], hdulist["TIME"].data)
        assert np.allclose(frames.data["EXPTIME"], hdulist["EXPTIME"].data)
        assert np.array_equal(
            frames.data["FRAME"], np.arange(len(frames.data))
        )
    begin = Time(JD0 - 40 / DAY, format="jd")
    end = Time(JD0 + 200 / DAY, format="jd")
    assert abs(Time(header["DATE-BEG"]) - begin).sec < 1e-3
    assert abs(Time(header["DATE-END"]) - end).sec < 1e-3


def test_incomplete_observation(tmp_path):
    path = tmp_path / "level3.fits"
    Level3HDUList.from_level2(level2("NIRDA", 0, 10, 6.3), None).writeto(path)
    level3 = Level3HDUList(pf.open(path), warn=False)
    assert level3.instruments == ["NIRDA"]
    assert not level3[0].header["HASVISDA"]
    assert "VISDA_FRAMES" not in level3
    assert len(level3["NIRDA_FRAMES"].data) == 10


def test_level3_times_files_without_timepixr():
    # Files made before TIMEPIXR hold exposure start times.
    nirda = level2("NIRDA", 0, 5, 6.0)
    nirda["TIME"].data = nirda["TIME"].data - 3.0 / DAY
    del nirda["TIME"].header["TIMEPIXR"]
    frames = Level3HDUList.from_level2(nirda)["NIRDA_FRAMES"].data
    assert np.allclose(frames["TIME"], nirda["TIME"].data + 3.0 / DAY)


def test_from_level2_needs_one_observation():
    nirda = level2("NIRDA", 0, 5, 6.0)
    with pytest.raises(ValueError, match="Two NIRDA"):
        Level3HDUList.from_level2(nirda, level2("NIRDA", 0, 5, 6.0))
    with pytest.raises(ValueError, match="different targets"):
        Level3HDUList.from_level2(nirda, level2("VISDA", 0, 5, 6.0, "B"))
    with pytest.raises(ValueError, match="No Level 2"):
        Level3HDUList.from_level2(None)
    level1 = NIRDALevel1HDUList(fits.HDUList(list(nirda)), validate=False)
    with pytest.raises(ValueError, match="Level 2 files"):
        level1.to_level3()


def database_row(filename, instrmnt, start, exptime, folder=None):
    """A Level 0 or Level 2 database row (DPC_KEYS order)."""
    values = dict(
        filename=filename,
        lvlfilename=filename.replace(".fits", "_l2.fits"),
        lvldir=folder,
        instrmnt=instrmnt,
        targ_id="A",
        targ_ra=100.0,
        targ_dec=-5.0,
        jd=JD0 + start / DAY,
        start=JD0 + start / DAY,
        exptime=exptime,
    )
    return tuple(values.get(key) for key in DPC_KEYS)


def write_table(path, rows):
    columns = ", ".join(f"{key} {kind}" for key, kind in DPC_KEYS.items())
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE IF NOT EXISTS pointings ({columns})")
        connection.executemany(
            f"INSERT INTO pointings VALUES ({', '.join('?' * len(DPC_KEYS))})",
            rows,
        )
    connection.close()


@pytest.fixture
def level3_database(tmp_path, monkeypatch):
    monkeypatch.setattr(level3_module, "LEVEL0_DIR", str(tmp_path))
    monkeypatch.setattr(level3_module, "LEVEL2_DIR", str(tmp_path))
    monkeypatch.setattr(Level3DataBase, "level_dir", str(tmp_path / "l3"))
    monkeypatch.setattr(Level3DataBase, "db_path", str(tmp_path / "level3.db"))
    return tmp_path


def add_level2(folder, name, instrument, start, nframes, exptime):
    """Write a Level 2 file and its Level 2 database row."""
    row = database_row(name, instrument, start, exptime, folder.as_posix())
    level2(instrument, start, nframes, exptime).writeto(folder / row[1])
    write_table(folder / "level2.db", [row])


def test_level3_database(level3_database):
    folder = level3_database
    # Observation 1: NIRDA, a shorter repeat downlink of it, and VISDA.
    # Observation 2: NIRDA, with the VISDA Level 2 file still to come.
    # Observation 3: VISDA without a Level 2 file.
    level0 = [
        database_row("n1_InfImg.fits", "NIRDA", 0, 300),
        database_row("n1b_InfImg.fits", "NIRDA", 0, 100),
        database_row("v1_VisSci.fits", "VISDA", 0, 250),
        database_row("n2_InfImg.fits", "NIRDA", 8640, 300),
        database_row("v2_VisSci.fits", "VISDA", 8640, 250),
        database_row("v3_VisSci.fits", "VISDA", 20000, 250),
    ]
    write_table(folder / "level0.db", level0)
    add_level2(folder, "n1_InfImg.fits", "NIRDA", 0, 30, 10.0)
    add_level2(folder, "n1b_InfImg.fits", "NIRDA", 0, 10, 10.0)
    add_level2(folder, "v1_VisSci.fits", "VISDA", 0, 25, 10.0)
    add_level2(folder, "n2_InfImg.fits", "NIRDA", 8640, 30, 10.0)

    with Level3DataBase() as db:
        todo = db.get_observations_to_process()
        assert db.n_files_to_process == 2
        assert list(todo.nirda_file) == ["n1_InfImg.fits", "n2_InfImg.fits"]
        assert list(todo.visda_file) == ["v1_VisSci.fits", None]
        db.crawl_and_process()
        assert db.n_files_to_process == 0
        rows = db.to_pandas().sort_values("start")
    assert list(rows.instrmnt) == ["NIRDA+VISDA", "NIRDA"]
    assert list(rows.visda_file) == ["v1_VisSci.fits", None]
    first = pf.open(f"{rows.lvldir.iloc[0]}/{rows.lvlfilename.iloc[0]}")
    assert first.instruments == ["NIRDA", "VISDA"]
    assert len(first["NIRDA_FRAMES"].data) == 30
    assert first["NIRDA_FRAMES"].header["L2FILE"] == "n1_InfImg_l2.fits"
    first.close()
    assert rows.lvlfilename.iloc[1].endswith("_A_v" + VERSION + "_l3.fits")

    # The VISDA file of observation 2 arrives: its Level 3 file is remade.
    add_level2(folder, "v2_VisSci.fits", "VISDA", 8640, 25, 10.0)
    with Level3DataBase() as db:
        assert db.n_files_to_process == 1
        db.crawl_and_process()
        assert db.n_files_to_process == 0
        rows = db.to_pandas().sort_values("start")
    assert len(rows) == 2
    assert list(rows.visda_file) == ["v1_VisSci.fits", "v2_VisSci.fits"]
    second = pf.open(f"{rows.lvldir.iloc[1]}/{rows.lvlfilename.iloc[1]}")
    assert second.instruments == ["NIRDA", "VISDA"]
    second.close()
