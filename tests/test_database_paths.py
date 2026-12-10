# Standard library
from pathlib import Path

# Third-party
import numpy as np
import pytest
from astropy.io import fits

# First-party/Local
from pandorafits.database import is_banned, is_product
from pandorafits.database.level0 import Level0DataBase, get_entry
from pandorafits.utils import split_path, unique_by_name


def test_split_path_on_any_platform(tmp_path):
    path = tmp_path / "data" / "2026-09-05__22-56-18_InfImg_TEST.fits"
    name, directory = split_path(str(path))
    assert name == path.name
    assert directory == (tmp_path / "data").as_posix()
    assert "\\" not in directory


def test_unique_by_name_keeps_one_path_per_file(tmp_path):
    # The same file downloaded to two folders, and one other file.
    first = str(tmp_path / "a" / "file1.fits")
    second = str(tmp_path / "b" / "file1.fits")
    other = str(tmp_path / "a" / "file2.fits")
    paths = unique_by_name([first, other, second])
    assert sorted(Path(p).name for p in paths) == ["file1.fits", "file2.fits"]
    # The path that sorts last is kept for a repeated name.
    assert second in paths and first not in paths
    assert list(paths) == sorted(paths)


def test_level0_entry_stores_name_and_directory(tmp_path):
    header = fits.Header(
        [
            ("INSTRMNT", "NIRDA"),
            ("CORSTIME", 842115335),
            ("FINETIME", 0),
            ("CRSOFTV", "v3.06"),
            ("FRMTIME", 237),
            ("FRMSTOT", 100),
            ("EXPOSRES", 1),
            ("INTEGRTS", 1),
            ("GRPS", 1),
            ("READS", 2),
            ("GRPSAVGD", 0),
            ("RESETS1", 1),
            ("RESETS2", 1),
            ("DROPS1", 0),
            ("DROPS2", 0),
            ("DROPS3", 0),
            ("FRMSACQ", 2),
            ("ROISIZEX", 4),
            ("ROISIZEY", 3),
            ("ROISTRTX", 1737),
            ("ROISTRTY", 959),
        ]
    )
    folder = tmp_path / "pandora_20260905T225600_TEST"
    folder.mkdir()
    path = folder / "2026-09-05__22-56-18_InfImg_TEST.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(header=header),
            fits.ImageHDU(np.zeros((2, 3, 4), np.int16), name="SCIENCE"),
        ]
    ).writeto(path)

    entry = get_entry(str(path))
    assert entry[0] == entry[1] == path.name
    assert entry[2] == entry[3] == folder.as_posix()
    # NIRDA exptime runs to the end of the last read (a reset frame and
    # two reads), not over the planned FRMSTOT frames.
    assert entry[10] == pytest.approx(3 * 0.237)


def test_banned_files_and_folders(tmp_path, monkeypatch):
    data = tmp_path / "staging_area" / "data"
    monkeypatch.setattr("pandorafits.database.DATA_DIR", str(data))
    good = "2026-09-05__22-56-18_InfImg_TEST.fits"
    assert not is_banned(data / "pandora_20260905" / good)
    # Files of any date are processed, the earliest flight data included.
    for early in (
        "2026-01-29__04-03-50_InfImg_3IATLAS_d0512x1024x0004_b1_e01_i01"
        "_g01_d00_r04.fits",
        "2026-03-12__20-46-11_VisSci_TOI-561b_d050_n009_f09378"
        "_e000200000us.fits",
        "2026-07-01__22-01-18_InfImg_HD_189733b_d0080x0250x0632_b1_e01"
        "_i316_g02_d16_r04.fits",
    ):
        assert not is_banned(data / "pandora_20260312" / early)
    # Project Penguin calibration files, and banned folders below the data
    # directory.
    assert is_banned(
        data
        / "pandora_20260624T224120_penguin02n"
        / "2026-06-24__22-41-20_InfImg_PROJECT_PENGUIN_d0080x0400x0544_b1"
        "_e01_i34_g01_d00_r16.fits"
    )
    assert is_banned(data / "staging" / good)
    assert is_banned(data / "engineering_data" / "2026-09-05" / good)
    # The data directory's own path ("staging_area") and folder names
    # that look like banned file-name strings do not ban a file.
    assert not is_banned(data / "2026-07-01" / good)
    # Outside the data directory every folder is checked.
    assert is_banned(tmp_path / "staging" / good)


def test_products_are_not_raw_files(tmp_path, monkeypatch):
    raw = [
        "2026-09-07__16-54-18_InfImg_K2-141b_d0080x0256x0560_b1_e01_i280"
        "_g02_d16_r04.fits",
        "2026-09-07__16-54-27_VisSci_K2-141b_d050_n009_f08801"
        "_e000200000us.fits",
    ]
    products = [
        # Level 1 to 3 and Level E, with and without a version.
        raw[0].replace(".fits", "_v0-10-0_l1.fits"),
        raw[1].replace(".fits", "_l2.fits"),
        "2026-09-07__16-54-27_K2-141b_v0-10-0_l3.fits",
        raw[0].replace(".fits", "_v0-9-7_eng.fits"),
    ]
    assert not any(is_product(name) for name in raw)
    assert all(is_product(name) for name in products)

    # The Level 0 crawl skips products saved next to the raw files.
    monkeypatch.setattr(Level0DataBase, "db_path", str(tmp_path / "l0.db"))
    with Level0DataBase() as db:
        folder = tmp_path / "reduced"
        assert db.check_filename_needs_processing(str(folder / raw[0]))
        for name in products:
            assert not db.check_filename_needs_processing(str(folder / name))
