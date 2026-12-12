"""Figures and the animated demo."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

from .geometry import Box, Cylinder                    # noqa: E402
from .rigs import CORRIDOR_HALF_WIDTH, CORRIDOR_X      # noqa: E402

NAVY = "#102A50"
BLUE = "#2463A6"
RED = "#D0393B"
ORANGE = "#E8892B"
GREEN = "#2E9E5B"
GREY = "#9AA5B1"
LIGHT = "#E8F0F9"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#5E6876",
                     "axes.labelcolor": NAVY, "xtick.color": "#5E6876", "ytick.color": "#5E6876",
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY})


def _draw_car(ax):
    ax.add_patch(Rectangle((-1.2, -0.93), 1.2, 1.86, fc="#C9D3DF", ec=NAVY, lw=1.2, zorder=3))
    ax.text(-0.6, 0, "car", ha="center", va="center", color=NAVY, fontsize=9, zorder=4)


def _draw_objects_top(ax, objs, color="#6B4E9B"):
    for ob in objs:
        if isinstance(ob, Cylinder):
            ax.add_patch(Circle((ob.cx, ob.cy), ob.radius, fc=color, ec="none", alpha=0.85, zorder=2))
        elif isinstance(ob, Box):
            ax.add_patch(Rectangle((ob.lo[0], ob.lo[1]), ob.hi[0] - ob.lo[0], ob.hi[1] - ob.lo[1],
                                   fc=color, ec="none", alpha=0.6, zorder=2))


def _fov_wedge(ax, s, reach=3.6, **kw):
    x0, y0 = s.position[0], s.position[1]
    a0 = np.radians(s.yaw_deg - s.fov_h_deg / 2)
    a1 = np.radians(s.yaw_deg + s.fov_h_deg / 2)
    pts = [(x0, y0)] + [(x0 + reach * np.cos(a), y0 + reach * np.sin(a)) for a in np.linspace(a0, a1, 20)]
    ax.add_patch(Polygon(pts, closed=True, **kw))


def setup_figure(rig, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    ax.add_patch(Rectangle((CORRIDOR_X[0], -CORRIDOR_HALF_WIDTH), CORRIDOR_X[1], 2 * CORRIDOR_HALF_WIDTH,
                           fc=LIGHT, ec=BLUE, lw=1.2, ls="--", zorder=0))
    ax.text(2.95, 0.92, "protected corridor  3.0 x 2.0 m", ha="right", va="top", color=BLUE, fontsize=9)
    for s, c in zip(rig, (BLUE, ORANGE)):
        _fov_wedge(ax, s, fc=c, alpha=0.12, ec=c, lw=1)
        d = s.zone_dirs()
        mid = d[s.rows // 2]
        for v in mid:
            ax.plot([s.position[0], s.position[0] + 3.4 * v[0] / np.hypot(v[0], v[1])],
                    [s.position[1], s.position[1] + 3.4 * v[1] / np.hypot(v[0], v[1])], color=c, lw=0.4, alpha=0.6)
        ax.plot(s.position[0], s.position[1], "o", color=c, ms=8, zorder=5, mec="white")
        ax.text(s.position[0] - 0.08, s.position[1] + (0.12 if s.position[1] > 0 else -0.12),
                f"{s.name} lamp", ha="right", va="center", fontsize=9, color=c, fontweight="bold")
    _draw_car(ax)
    ax.set_xlim(-1.3, 3.7)
    ax.set_ylim(-1.9, 1.9)
    ax.set_aspect("equal")
    ax.set_xlabel("distance behind bumper x [m]")
    ax.set_ylabel("lateral y [m]")
    ax.set_title("Top view: two 8x8 ToF sensors in the rear lamps")

    ax = axes[1]
    s = rig[0]
    h = s.position[2]
    ax.fill_between([-1.2, 4], [-0.3, -0.3], [0, 0], color="#D7DCE2")
    ax.add_patch(Rectangle((-1.2, 0.25), 1.2, 1.15, fc="#C9D3DF", ec=NAVY, lw=1.2))
    top = np.radians(-s.pitch_deg + s.fov_v_deg / 2)
    bot = np.radians(-s.pitch_deg - s.fov_v_deg / 2)
    for k in range(s.rows + 1):
        a = bot + (top - bot) * k / s.rows
        t = min(3.8, (h / -np.sin(a)) if a < 0 else 3.8)
        ax.plot([0, t * np.cos(a)], [h, h + t * np.sin(a)], color=BLUE, lw=0.6, alpha=0.7)
    ax.plot(0, h, "o", color=BLUE, ms=8, mec="white")
    ax.add_patch(Rectangle((1.8, 0), 0.3, 1.1, fc="#6B4E9B", alpha=0.8))
    ax.text(1.95, 1.17, "child 1.1 m", ha="center", fontsize=9, color="#6B4E9B")
    ax.add_patch(Rectangle((2.7, 0), 0.3, 0.15, fc=GREY))
    ax.text(2.85, 0.22, "curb 0.15 m", ha="center", fontsize=9, color="#5E6876")
    blind = h / np.tan(np.radians(s.pitch_deg + s.fov_v_deg / 2))
    ax.annotate("", xy=(blind, -0.12), xytext=(0.0, -0.12), arrowprops=dict(arrowstyle="<->", color=RED))
    ax.text(blind / 2, -0.17, f"road not seen < {blind:.2f} m", ha="center", va="top", color=RED, fontsize=8.5)
    ax.text(-1.15, 1.6, f"lamp: z = {h:.2f} m, pitched {s.pitch_deg:.0f} deg down,\n"
            f"{s.fov_h_deg:.0f} x {s.fov_v_deg:.0f} deg field of view, 8 rows of zones",
            fontsize=9, color=BLUE, va="bottom")
    ax.set_xlim(-1.3, 3.8)
    ax.set_ylim(-0.35, 2.1)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("height z [m]")
    ax.set_title("Side view: one row of zones per line")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def histogram_figure(sensor, cases, path):
    """cases: list of (title, counts(n_bins), measurement targets list[(d, status)])"""
    fig, axes = plt.subplots(1, len(cases), figsize=(3.3 * len(cases), 3.1), sharey=False)
    bins = (np.arange(sensor.n_bins) + 0.5) * sensor.bin_m
    for ax, (title, h, targets) in zip(np.atleast_1d(axes), cases):
        ax.fill_between(bins, h, step="mid", color=BLUE, alpha=0.35, lw=0)
        ax.plot(bins, h, drawstyle="steps-mid", color=BLUE, lw=0.8)
        for d, st in targets:
            ax.axvline(d, color=GREEN if st == 0 else ORANGE, lw=1.6, ls="-" if st == 0 else "--")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 4.0)
        ax.set_xlabel("range [m]")
    np.atleast_1d(axes)[0].set_ylabel("photon counts per 250 ps bin")
    fig.suptitle("One zone's photon-timing histogram (green = reported target, dashed = weak)",
                 color=NAVY, fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_figure(metrics, path):
    conds = list(metrics["by_condition"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    w = 0.38
    xs = np.arange(len(conds))
    for ax, key, title, scale in ((axes[0], "recall_critical", "Detected when < 1 m (frames)", 100),
                                  (axes[1], "false_alarm", "False alarms (frames)", 100),
                                  (axes[2], "mae_m", "Distance error (mean, cm)", 100)):
        r = [metrics["by_condition"][c]["rules"][key] * scale for c in conds]
        m = [metrics["by_condition"][c]["ml"][key] * scale for c in conds]
        ax.bar(xs - w / 2, r, w, color=NAVY, label="rule-based")
        ax.bar(xs + w / 2, m, w, color=ORANGE, label="CNN")
        if key != "mae_m" and "ml_no_ramp_training" in metrics["overall"]:
            i = conds.index("ramp")
            v = metrics["by_condition"]["ramp"]["ml_no_ramp_training"][key] * scale
            ax.plot([i + w / 2], [v], marker="v", color=RED, ms=9, ls="none", label="CNN never saw ramps")
        for x, a, b in zip(xs, r, m):
            ax.text(x - w / 2, a, f"{a:.0f}" if key != "mae_m" else f"{a:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(x + w / 2, b, f"{b:.0f}" if key != "mae_m" else f"{b:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(conds, rotation=25, ha="right")
        ax.set_title(title, fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
        if key != "mae_m":
            ax.set_ylabel("%")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def coverage_figure(npz, names, path, key="child_dark_sun", title="Dark-clothed child in direct sun"):
    xs, ys = npz["xs"], npz["ys"]
    fig, axes = plt.subplots(1, len(names), figsize=(2.75 * len(names), 3.4), sharey=True)
    for ax, n in zip(axes, names):
        m = npz[f"{n}|{key}"]
        ax.imshow(m.T, origin="lower", extent=(xs[0] - 0.1, xs[-1] + 0.1, ys[0] - 0.1, ys[-1] + 0.1),
                  cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.add_patch(Rectangle((0, -1), 3, 2, fill=False, ec=RED, lw=1, ls="--"))
        inside = np.abs(ys)[None, :] <= 1.0
        ax.set_title(f"{n}\n{m[np.broadcast_to(inside, m.shape)].mean() * 100:.0f} % of corridor", fontsize=9)
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    fig.suptitle(f"Coverage: probability of detection - {title}", color=NAVY, fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------- demo
def demo_frame(fig, rig, seq, t, meas, dbg, rule_hist, ml_hist, gt_hist, title, times):
    fig.clf()
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.32], width_ratios=[1.35, 0.62, 0.62, 1.2],
                          left=0.05, right=0.985, top=0.88, bottom=0.08, wspace=0.28, hspace=0.45)
    fig.suptitle(title, color=NAVY, fontweight="bold", fontsize=13, x=0.05, ha="left")
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(Rectangle((CORRIDOR_X[0], -CORRIDOR_HALF_WIDTH), CORRIDOR_X[1], 2 * CORRIDOR_HALF_WIDTH,
                           fc=LIGHT, ec=BLUE, lw=1, ls="--", zorder=0))
    for s, c in zip(rig, (BLUE, ORANGE)):
        _fov_wedge(ax, s, reach=4.0, fc=c, alpha=0.06, ec="none")
    _draw_car(ax)
    _draw_objects_top(ax, seq.objects_per_frame[t])
    P, L = dbg["points"], dbg["label"]
    if P.shape[0]:
        for lab, col, sz, name in ((0, "#C5CCD4", 6, "rejected"), (1, GREY, 9, "road"),
                                   (2, ORANGE, 14, "obstacle?"), (3, RED, 22, "confirmed")):
            k = L == lab
            ax.scatter(P[k, 0], P[k, 1], s=sz, c=col, zorder=4, lw=0, label=name)
    ax.legend(loc="lower right", fontsize=7, frameon=True, markerscale=1.2, ncol=2)
    ax.set_xlim(-1.25, 4.2)
    ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal")
    ax.set_title("Top view: 3D points from both sensors", fontsize=10)
    ax.set_xlabel("x [m]")

    for k, (s, m) in enumerate(zip(rig, meas)):
        ax = fig.add_subplot(gs[0, 1 + k])
        d = m.distance_m[..., 0].copy()
        d[m.status[..., 0] != 0] = np.nan
        ax.imshow(d, cmap="viridis_r", vmin=0, vmax=3.5)
        conf = (P[:, 7] == k) & (L == 3) if P.shape[0] else np.zeros(0, bool)
        for z in np.unique(P[conf, 8].astype(int)) if P.shape[0] else []:
            r, c = divmod(z, s.cols)
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec=RED, lw=2))
        for r in range(s.rows):
            for c in range(s.cols):
                if np.isfinite(d[r, c]):
                    ax.text(c, r, f"{d[r, c]:.1f}", ha="center", va="center", fontsize=5.5, color="white")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{s.name} lamp 8x8 [m]" + ("  VEIL" if dbg["veil"] and dbg["veil"][k] else ""),
                     fontsize=9.5, color=RED if dbg["veil"] and dbg["veil"][k] else NAVY)

    ax = fig.add_subplot(gs[0, 3])
    tt = times[:t + 1]
    ax.plot(times, [np.nan if g is None else g for g in seq.gt], color=GREY, lw=6, alpha=0.4, label="ground truth")
    ax.plot(tt, rule_hist, color=NAVY, lw=2, label="rule-based")
    ax.plot(tt, ml_hist, color=ORANGE, lw=1.6, ls="--", label="CNN")
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(0, 3.3)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("obstacle distance [m]")
    ax.set_title("Reported distance", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[1, :])
    d = rule_hist[-1]
    level = 0 if not np.isfinite(d) else (3 if d < 0.6 else (2 if d < 1.5 else 1))
    cols = ["#E3E7EC", "#F3C94B", ORANGE, RED]
    names = ["clear", "obstacle  < 3 m", "close  < 1.5 m", "STOP  < 0.6 m"]
    for i in range(4):
        ax.add_patch(Rectangle((i, 0), 0.96, 1, fc=cols[i] if i == level else "#F3F5F8",
                               ec=cols[i] if i else GREY, lw=1.5))
        ax.text(i + 0.48, 0.5, names[i], ha="center", va="center", fontsize=10,
                color="white" if (i == level and i >= 2) else NAVY, fontweight="bold" if i == level else None)
    gt = seq.gt[t]
    ax.text(4.05, 0.5, f"rear-lamp warning\ntrue: {'-' if gt is None else f'{gt:.2f} m'}   "
            f"rules: {'-' if not np.isfinite(d) else f'{d:.2f} m'}", va="center", fontsize=9, color=NAVY)
    ax.set_xlim(0, 5.4)
    ax.set_ylim(0, 1)
    ax.axis("off")
