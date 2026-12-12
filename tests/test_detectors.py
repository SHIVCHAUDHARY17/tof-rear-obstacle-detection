import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tofrear import temporal
from tofrear.detect_rule import RuleDetector, RuleParams, fit_road
from tofrear.evaluate import run_rules
from tofrear.rigs import MAIN
from tofrear.scenarios import reversing_sequence

ROOT = Path(__file__).resolve().parents[1]


def _confirmed(cond, target, lat=0.0, mat=None, seed=5):
    rig = MAIN()
    seq = reversing_sequence(cond, target, lat, mat, seed=seed, stop=0.3)
    tab, raw = run_rules(rig, seq)
    return seq, tab, raw


def test_child_at_night_detected_before_1m_with_small_error():
    seq, tab, _ = _confirmed("night", "child")
    gt = tab["gt"]
    close = np.isfinite(gt) & (gt < 1.0)
    assert tab["present"][close].all()
    # between the lamps, closer than ~0.6 m the child leaves both fields of view
    # (documented blind zone), so accuracy is checked from 0.6 to 1.0 m
    band = close & (gt > 0.6)
    err = np.abs(tab["distance"][band] - gt[band])
    assert err.max() < 0.12


def test_empty_road_gives_no_alarm():
    for cond in ("night", "direct sun", "dirty lens"):
        _, tab, _ = _confirmed(cond, None)
        assert not tab["present"].any(), cond


def test_spray_is_flagged_and_not_reported_as_obstacle():
    _, tab, raw = _confirmed("road spray", None)
    assert np.mean([r["degraded"] for r in raw]) > 0.9
    assert tab["present"].mean() < 0.05


def test_ramp_is_not_an_obstacle():
    _, tab, _ = _confirmed("ramp", None, seed=11)
    assert tab["present"].mean() < 0.05


def test_fit_road_recovers_hinge():
    x = np.linspace(0.5, 4.0, 40)
    z = 0.2 * np.clip(x - 1.5, 0, None)
    b, xh = fit_road(x, z, RuleParams())
    assert abs(b - 0.2) < 0.02 and xh == 1.5


def test_temporal_needs_two_of_three():
    out = temporal.run([(True, 1.0), (False, np.nan), (True, 0.95), (True, 0.9)])
    assert [o[0] for o in out] == [False, False, True, True]


@pytest.mark.skipif(shutil.which("gcc") is None and shutil.which("cc") is None, reason="no C compiler")
def test_c_port_matches_python():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c_parity.py"), "--n", "6",
                        "--out", str(ROOT / "results" / "c_parity_ci.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
