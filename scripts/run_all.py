"""Reproduce every number and figure in the README.

    python scripts/run_all.py            # full run (~10 min on a laptop CPU)
    python scripts/run_all.py --quick    # small smoke run for CI
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tofrear import detect_ml, temporal                       # noqa: E402
from tofrear.evaluate import coverage_map, frame_table, run_rules, summarize  # noqa: E402
from tofrear.rigs import CONCEPT_NOTES, CONCEPTS, MAIN       # noqa: E402
from tofrear.scenarios import (CONDITIONS, DARK_VARIANT, TARGETS, random_sequence,  # noqa: E402
                               reversing_sequence, simulate)

OUT = ROOT / "results"
LATERALS = (-1.4, -0.6, 0.0, 0.6, 1.4)


def test_suite(quick=False):
    seqs = []
    seed = 10_000
    lats = (0.0, 1.4) if quick else LATERALS
    targets = TARGETS[:3] if quick else TARGETS
    for cond in CONDITIONS:
        seqs.append(reversing_sequence(cond, None, seed=seed)); seed += 1
        for t in targets:
            mats = [None] + ([DARK_VARIANT[t]] if t in DARK_VARIANT else [])
            for m in mats:
                for lat in ((0.0,) if t in ("wall", "curb") else lats):
                    seqs.append(reversing_sequence(cond, t, lat, m, stop=0.2, seed=seed)); seed += 1
    return seqs


def _sim_job(args):
    kind, payload = args
    rig = MAIN()
    if kind == "random":
        rng = np.random.default_rng(payload)
        seq = random_sequence(rng)
    else:
        seq = payload
    frames = simulate(rig, seq)
    X = detect_ml.sequence_features(rig, frames)
    y, d = detect_ml.labels(seq)
    tab, raw = run_rules(rig, seq, frames)
    return seq, X, y, d, tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    n_train = 60 if a.quick else 900

    with mp.Pool(a.workers) as pool:
        print(f"simulating {n_train} random training sequences ...")
        train = pool.map(_sim_job, [("random", 1000 + i) for i in range(n_train)], chunksize=4)
        suite = test_suite(a.quick)
        print(f"simulating {len(suite)} test sequences ...")
        test = pool.map(_sim_job, [("seq", s) for s in suite], chunksize=2)
    print(f"  done in {time.time() - t0:.0f} s")

    def stack(items, keep=lambda s: True):
        it = [i for i in items if keep(i[0])]
        return (np.concatenate([i[1] for i in it]), np.concatenate([i[2] for i in it]),
                np.concatenate([i[3] for i in it]))

    import torch
    torch.set_num_threads(a.workers)
    epochs = 3 if a.quick else 14
    print("training CNN on all conditions ...")
    model = detect_ml.train(*stack(train), epochs=epochs)
    print("training CNN without ramp data (out-of-distribution test) ...")
    model_noramp = detect_ml.train(*stack(train, lambda s: s.condition != "ramp"), epochs=epochs)

    def ml_tables(m):
        tabs = []
        for seq, X, *_ in test:
            p, dist, _ = detect_ml.predict(m, X)
            conf = temporal.run(list(zip(p, dist)))
            tabs.append(frame_table(seq, [c[0] for c in conf], [c[1] for c in conf]))
        return tabs

    rule_tabs = [t[4] for t in test]
    ml_tabs = ml_tables(model)
    ml_nr_tabs = ml_tables(model_noramp)
    seqs = [t[0] for t in test]

    res = dict(n_train_sequences=n_train, n_train_frames=int(sum(len(t[2]) for t in train)),
               n_test_sequences=len(seqs), n_test_frames=int(sum(len(s.gt) for s in seqs)),
               ml_params=detect_ml.n_params(model), by_condition={}, by_target={}, overall={})
    for name, tabs in (("rules", rule_tabs), ("ml", ml_tabs), ("ml_no_ramp_training", ml_nr_tabs)):
        res["overall"][name] = summarize(tabs)
        for cond in CONDITIONS:
            res["by_condition"].setdefault(cond, {})[name] = summarize(
                [t for t, s in zip(tabs, seqs) if s.condition == cond])
        for tg in TARGETS + [None]:
            key = tg or "no obstacle"
            res["by_target"].setdefault(key, {})[name] = summarize(
                [t for t, s in zip(tabs, seqs) if s.target == tg])
        res["by_target"].setdefault("dark targets", {})[name] = summarize(
            [t for t, s in zip(tabs, seqs) if s.material in DARK_VARIANT.values() and s.target])

    torch.save(model.state_dict(), OUT / "zonenet.pt")

    # ---------------------------------------------------------------- concepts
    print("comparing sensor concepts ...")
    xs = np.arange(0.2, 3.01, 0.4 if a.quick else 0.2)
    ys = np.arange(-1.2, 1.21, 0.4 if a.quick else 0.2)
    concepts = {}
    cov_maps = {}
    from tofrear.scenarios import CONDITIONS as C
    for name, mk in CONCEPTS.items():
        rig = mk()
        maps = {
            "child_night": coverage_map(rig, "child", C["night"], xs, ys, seed=1),
            "child_dark_sun": coverage_map(rig, "child", C["direct sun"], xs, ys, seed=2, material="dark_cloth"),
            "pole_overcast": coverage_map(rig, "pole", C["overcast"], xs, ys, seed=3),
        }
        cov_maps[name] = maps
        inside = np.abs(ys)[None, :] <= 1.0
        inside = np.broadcast_to(inside, maps["child_night"].shape)
        sub = [s for s in suite if s.target in (None, "child", "pole", "wall", "curb")]
        if a.quick:
            sub = sub[:12]
        tabs = [run_rules(rig, s)[0] for s in sub]
        sm = summarize(tabs)
        concepts[name] = dict(
            coverage_child_night=float(maps["child_night"][inside].mean()),
            coverage_dark_child_sun=float(maps["child_dark_sun"][inside].mean()),
            coverage_pole=float(maps["pole_overcast"][inside].mean()),
            false_alarm=sm["false_alarm"], mae_m=sm["mae_m"], recall_critical=sm["recall_critical"],
            **CONCEPT_NOTES[name])
        print(f"  {name:28s} child {concepts[name]['coverage_child_night']:.2f}  "
              f"dark/sun {concepts[name]['coverage_dark_child_sun']:.2f}  pole {concepts[name]['coverage_pole']:.2f}")
    res["concepts"] = concepts
    np.savez_compressed(OUT / "coverage_maps.npz", xs=xs, ys=ys,
                        **{f"{n}|{k}": v for n, m in cov_maps.items() for k, v in m.items()})
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["overall"], indent=2))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
