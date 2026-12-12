"""Check that the fixed-point C detector gives the same answers as the Python reference.

    python scripts/c_parity.py [--n 24]
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tofrear import temporal                                     # noqa: E402
from tofrear.detect_rule import RuleDetector                     # noqa: E402
from tofrear.export import write_frames                          # noqa: E402
from tofrear.rigs import MAIN                                    # noqa: E402
from tofrear.scenarios import random_sequence, simulate          # noqa: E402


def quantise(m):
    """Round to what the sensor really sends over I2C (mm, integer counts)."""
    q = copy.copy(m)
    q.distance_m = np.round(m.distance_m * 1000) / 1000
    q.signal = np.clip(np.round(m.signal), 0, 65535)
    q.sigma_m = np.round(m.sigma_m * 1000) / 1000
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default=str(ROOT / "results" / "c_parity.json"))
    a = ap.parse_args()
    subprocess.run(["make", "-s", "-C", str(ROOT / "firmware"), "tof_host"], check=True)
    rig = MAIN()
    rng = np.random.default_rng(7)
    seqs, ref = [], []
    for _ in range(a.n):
        seq = random_sequence(rng)
        frames = [[quantise(m) for m in fr] for fr in simulate(rig, seq)]
        det = RuleDetector(rig)
        raw = [det.step(fr) for fr in frames]
        conf = temporal.run([(r["present"], r["distance"]) for r in raw])
        seqs.append(frames)
        ref += [(r, c) for r, c in zip(raw, conf)]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "frames.bin"
        write_frames(path, rig, seqs)
        out = subprocess.run([str(ROOT / "firmware" / "tof_host"), str(path)], capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()[1:]
    c = np.array([[int(v) for v in line.split(",")] for line in out])
    py_p = np.array([cf[0] for _, cf in ref])
    py_d = np.array([cf[1] for _, cf in ref])
    py_deg = np.array([r["degraded"] for r, _ in ref])
    agree = (c[:, 1] == py_p)
    both = (c[:, 1] == 1) & py_p
    dd = np.abs(c[both, 2] / 1000 - py_d[both])
    res = dict(frames=int(len(c)), presence_agreement=float(agree.mean()),
               degraded_agreement=float((c[:, 5] == py_deg).mean()),
               distance_max_diff_mm=float(dd.max() * 1000) if dd.size else 0.0,
               distance_mean_diff_mm=float(dd.mean() * 1000) if dd.size else 0.0)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    r = main()
    sys.exit(0 if r["presence_agreement"] >= 0.99 else 1)
