"""Render every figure in docs/ (run after scripts/run_all.py)."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio                                   # noqa: E402
import matplotlib.pyplot as plt                                # noqa: E402
from PIL import Image                                          # noqa: E402

from tofrear import detect_ml, temporal, viz                   # noqa: E402
from tofrear.detect_rule import RuleDetector                   # noqa: E402
from tofrear.rigs import CONCEPTS, MAIN                        # noqa: E402
from tofrear.scenarios import CONDITIONS, FPS, make_target, reversing_sequence, simulate  # noqa: E402
from tofrear.geometry import Ground                            # noqa: E402

DOCS = ROOT / "docs"
RES = ROOT / "results"


def main():
    DOCS.mkdir(exist_ok=True)
    rig = MAIN()
    metrics = json.loads((RES / "metrics.json").read_text())

    viz.setup_figure(rig, DOCS / "setup.png")

    # one zone's histogram in four conditions (child 1.6 m behind, centre)
    s = rig[0]
    cases = []
    objs = [make_target("child", 1.6, 0.0)]
    dirs = s.zone_dirs()
    rng = np.random.default_rng(4)
    for title, cond in (("night", "night"), ("direct sun", "direct sun"),
                        ("dirty cover glass", "dirty lens"), ("road spray", "road spray")):
        env = CONDITIONS[cond]
        counts, _ = s.histograms(objs, Ground(), env, rng)
        m = s.process(counts)
        # pick the zone looking at the child's body
        target = np.array([1.75, 0.0, 0.6]) - np.array(s.position)
        target /= np.linalg.norm(target)
        z = np.argmax((dirs.reshape(-1, 3) * target).sum(1))
        r, c = divmod(z, s.cols)
        tg = [(m.distance_m[r, c, j], m.status[r, c, j]) for j in range(2) if np.isfinite(m.distance_m[r, c, j])]
        cases.append((title, counts[z], tg))
    viz.histogram_figure(s, cases, DOCS / "histograms.png")

    viz.results_figure(metrics, DOCS / "results.png")
    npz = np.load(RES / "coverage_maps.npz")
    names = list(CONCEPTS)
    viz.coverage_figure(npz, names, DOCS / "coverage_dark_sun.png")
    viz.coverage_figure(npz, names, DOCS / "coverage_child_night.png", key="child_night",
                        title="Child (light clothing) at night")
    viz.coverage_figure(npz, names, DOCS / "coverage_pole.png", key="pole_overcast", title="10 cm pole, overcast")

    # animated demo
    import torch
    model = detect_ml.ZoneNet(42)
    model.load_state_dict(torch.load(RES / "zonenet.pt"))
    model.eval()
    demos = [("Child behind the car at night", ("night", "child", 0.3, None)),
             ("Dark clothes in direct sun", ("direct sun", "adult", -0.4, "dark_cloth")),
             ("Road spray, nothing behind the car (no false alarm)", ("road spray", None, 0.0, None)),
             ("Driveway ramp, then a parked car", ("ramp", "car_bumper", 0.0, None))]
    frames_out = []
    fig = plt.figure(figsize=(12.8, 5.2), dpi=80)
    for title, (cond, tgt, lat, mat) in demos:
        seq = reversing_sequence(cond, tgt, lat, mat, start=3.8, stop=0.3, speed=1.0, seed=21)
        meas = simulate(rig, seq)
        X = detect_ml.sequence_features(rig, meas)
        p, dist, _ = detect_ml.predict(model, X)
        ml = temporal.run(list(zip(p, dist)))
        det = RuleDetector(rig)
        conf = temporal.Confirm()
        rule_hist, ml_hist = [], []
        times = np.arange(len(seq.gt)) / FPS
        for t, m in enumerate(meas):
            r, dbg = det.step(m, return_debug=True)
            ok, d = conf.update(r["present"], r["distance"])
            rule_hist.append(d if ok else np.nan)
            ml_hist.append(ml[t][1] if ml[t][0] else np.nan)
            if t % 2:
                continue
            viz.demo_frame(fig, rig, seq, t, m, dbg, rule_hist, ml_hist, seq.gt, title, times)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=80)
            frames_out.append(Image.open(buf).convert("RGB"))
        frames_out += [frames_out[-1]] * 6
    plt.close(fig)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames_out]
    q[0].save(DOCS / "demo.gif", save_all=True, append_images=q[1:], duration=int(2000 / FPS), loop=0,
              optimize=False)
    frames_out[len(frames_out) // 8].save(DOCS / "demo_frame.png")
    print("figures written to", DOCS)


if __name__ == "__main__":
    main()
