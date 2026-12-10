# Third-party
import numpy as np
import pytest

# First-party/Local
from pandorafits.database import DPC_KEYS, level0
from pandorafits.database.astrometry import AstrometryDataBase
from pandorafits.database.level0 import Level0DataBase
from pandorafits.utils import get_dpc_hashkey

JD0 = 2461300.0
DAY = 86400


def jd(seconds):
    return JD0 + seconds / DAY


def level0_row(filename, targ_id, start, exptime, **values):
    """A Level 0 database row starting `start` seconds after JD0, with every
    other column None unless given."""
    values.update(
        filename=filename,
        lvlfilename=filename,
        instrmnt="VISDA" if "VisSci" in filename else "NIRDA",
        targ_id=targ_id,
        jd=jd(start),
        start=jd(start),
        exptime=exptime,
    )
    return tuple(values.get(key) for key in DPC_KEYS)


def drift(seconds):
    """Attitude RA [deg]: it drifts, so averages over different spans
    differ."""
    return 100 + seconds * 1e-4


def attitude_samples(name, targ_id, start, duration, ra=drift):
    """One attitude sample every 10 s of a VISDA file."""
    seconds = start + np.arange(0, duration, 10)
    return [
        (name, jd(start), None, jd(s), targ_id, None, None, ra(s), -5, 0, 0)
        for s in seconds
    ]


@pytest.fixture
def databases(tmp_path, monkeypatch):
    monkeypatch.setattr(level0, "LEVEL0_DIR", tmp_path.as_posix())
    monkeypatch.setattr(Level0DataBase, "db_path", str(tmp_path / "level0.db"))
    monkeypatch.setattr(
        AstrometryDataBase, "db_path", str(tmp_path / "astrometry.db")
    )
    return tmp_path


def test_observation_pairing(databases):
    target_a = dict(targ_ra=100.0, targ_dec=-5.0)
    target_b = dict(targ_ra=200.0, targ_dec=30.0)
    rows = [
        # Observation 1: NIRDA starts 500 s before VISDA (outside the old
        # pairing windows), and a repeat downlink of the same NIRDA file.
        level0_row("v1_VisSci.fits", "A", 0, 2000, **target_a),
        level0_row("n1_InfImg.fits", "A", -500, 2395),
        level0_row("n1b_InfImg.fits", "A", -500, 2395),
        # Observations 2 and 3: a VISDA and a NIRDA file each split in two.
        level0_row("v2_VisSci.fits", "A", 8640, 1600, **target_a),
        level0_row("n2_InfImg.fits", "A", 8620, 1660),
        level0_row("v3_VisSci.fits", "A", 10290, 70, **target_a),
        level0_row("n3_InfImg.fits", "A", 10285, 300, dpc_hash_key="stale"),
        # Unpaired NIRDA files: half a day after target A's attitude
        # samples, and three days after.
        level0_row("n4_InfImg.fits", "A", 43200, 1000),
        level0_row("n5_InfImg.fits", "A", 3 * DAY, 1000),
        # Another target, observed closer in time to n4.
        level0_row("vb_VisSci.fits", "B", 38880, 1000, **target_b),
    ]
    samples = (
        attitude_samples("v1_VisSci.fits", "A", 0, 2000)
        + attitude_samples("v2_VisSci.fits", "A", 8640, 1600)
        + attitude_samples("v3_VisSci.fits", "A", 10290, 70)
        + attitude_samples("vb_VisSci.fits", "B", 38880, 1000, lambda s: 200)
    )
    with AstrometryDataBase() as astrometry:
        astrometry.add_entries(samples)
    with Level0DataBase() as db:
        db.add_entries(rows)
        db.update_pointings()
        df = db.to_pandas().set_index("filename")

    # Pairs share the VISDA start; unpaired files keep their own.
    for nirda, visda in [
        ("n1_InfImg.fits", "v1_VisSci.fits"),
        ("n1b_InfImg.fits", "v1_VisSci.fits"),
        ("n2_InfImg.fits", "v2_VisSci.fits"),
        ("n3_InfImg.fits", "v3_VisSci.fits"),
    ]:
        assert df.loc[nirda, "start"] == df.loc[visda, "jd"]
    for name in ["n4_InfImg.fits", "n5_InfImg.fits"]:
        assert df.loc[name, "start"] == df.loc[name, "jd"]

    # Every NIRDA file gets target A's coordinates, and a matching key.
    nirda = df[df.instrmnt == "NIRDA"]
    assert (nirda.targ_ra == 100.0).all() and (nirda.targ_dec == -5.0).all()
    assert (nirda.dpc_hash_key == get_dpc_hashkey("A", 100.0, -5.0)).all()

    # Pointing: the mean of the samples within each file's own span (n1
    # ends 105 s before v1).
    expected = {
        "v1_VisSci.fits": drift(995),
        "n1_InfImg.fits": drift(945),
        "n2_InfImg.fits": drift(8640 + 795),
    }
    for name, ra in expected.items():
        assert df.loc[name, "ra"] == pytest.approx(ra, abs=1e-6)
    # n4 borrows from the nearest file of its own target (v3), not from
    # target B; n5 is more than a day from any attitude sample.
    assert df.loc["n4_InfImg.fits", "ra"] == df.loc["v3_VisSci.fits", "ra"]
    assert np.isnan(df.loc["n5_InfImg.fits", "ra"])

    # Updating again changes nothing.
    with Level0DataBase() as db:
        db.update_pointings()
        again = db.to_pandas().set_index("filename")
    assert again.equals(df)
