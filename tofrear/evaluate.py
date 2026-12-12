"""Metrics: detection performance, distance accuracy, reliability and coverage."""
from __future__ import annotations

import numpy as np

from . import temporal
from .detect_rule import RuleDetector
from .scenarios import Sequence, make_target, ground_truth, simulate
from .geometry import Ground

CRITICAL = 1.0   # an obstacle closer than this must never be missed


def frame_table(seq: Sequence, present, distance, degraded=None):
    gt = np.array([np.nan if g is None else g for g in seq.gt])
    return dict(gt=gt, present=np.asarray(present, bool), distance=np.asarray(distance, float),
                degraded=np.zeros(len(gt), bool) if degraded is None else np.asarray(degraded, bool))


def summarize(tables):
    if not tables:
        return None
    gt = np.concatenate([t["gt"] for t in tables])
    p = np.concatenate([t["present"] for t in tables])
    d = np.concatenate([t["distance"] for t in tables])
    deg = np.concatenate([t["degraded"] for t in tables])
    pos = np.isfinite(gt)
    tp = pos & p
    err = np.abs(d[tp] - gt[tp])
    crit = pos & (gt < CRITICAL)
    first = []
    missed_seq = 0
    n_seq_crit = 0
    for t in tables:
        g, pp = t["gt"], t["present"]
        if np.isfinite(g).any():
            hit = np.isfinite(g) & pp
            first.append(np.nanmax(g[hit]) if hit.any() else 0.0)
            c = np.isfinite(g) & (g < CRITICAL)
            if c.any():
                n_seq_crit += 1
                missed_seq += int(not pp[c].any())
    return dict(
        frames=int(len(gt)),
        recall=float(p[pos].mean()) if pos.any() else float("nan"),
        recall_critical=float(p[crit].mean()) if crit.any() else float("nan"),
        false_alarm=float(p[~pos].mean()) if (~pos).any() else float("nan"),
        mae_m=float(err.mean()) if err.size else float("nan"),
        p95_m=float(np.percentile(err, 95)) if err.size else float("nan"),
        first_detection_m=float(np.median(first)) if first else float("nan"),
        missed_critical_sequences=int(missed_seq),
        critical_sequences=int(n_seq_crit),
        degraded=float(deg.mean()),
    )


def run_rules(rig, seq, frames=None, prm=None):
    frames = frames if frames is not None else simulate(rig, seq)
    det = RuleDetector(rig, prm)
    raw = [det.step(m) for m in frames]
    conf = temporal.run([(r["present"], r["distance"]) for r in raw])
    return frame_table(seq, [c[0] for c in conf], [c[1] for c in conf], [r["degraded"] for r in raw]), raw


def coverage_map(rig, target, env, xs, ys, frames=6, seed=0, material=None):
    """Probability that a static target at (x, y) is reported (after confirmation)."""
    rng = np.random.default_rng(seed)
    prob = np.zeros((len(xs), len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            objs = [make_target(target, x, y, material)]
            seq = Sequence("static", target, material, y, Ground(), env)
            seq.objects_per_frame = [objs] * frames
            seq.gt = [ground_truth(objs)] * frames
            ms = [[s.measure(objs, seq.ground, env, rng) for s in rig] for _ in range(frames)]
            tab, _ = run_rules(rig, seq, ms)
            prob[i, j] = tab["present"][2:].mean()
    return prob
