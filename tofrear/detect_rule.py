"""Deterministic (rule/model-based) obstacle detector.

Every step has a physical reason and a single parameter, so a failure can be traced
to one rule. The same algorithm is implemented in fixed-point C in ``firmware/``.

  1. Target gating   keep targets with VALID status, range >= 0.15 m (cover-glass
                     crosstalk and spray backscatter live closer) and small sigma.
  2. Back-projection zone centre ray * range + mounting pose -> 3D point.
  3. Road model      fit a "hinge" road z = b * max(x - x_h, 0): flat road (b = 0) or a
                     road that starts to climb at x_h (driveway ramp). Robust: two passes.
  4. Obstacle test   height above the fitted road > 0.12 m and inside the corridor.
  5. Near-field veil if most zones of a sensor see a weak return closer than 0.35 m
                     (spray, fog, dirt film), that sensor ignores weak near returns and
                     reports itself as degraded. A real close object is far stronger.
  6. Persistence     an obstacle point counts only if the same or a neighbouring zone
                     saw an obstacle at a similar range in the previous frame
                     (spray droplets are random from frame to frame).
  7. Clustering      at least `min_points` persistent obstacle points within 0.35 m.
  8. Temporal check  2-of-3 frames with consistent distance (see temporal.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rigs import CORRIDOR_HALF_WIDTH, CORRIDOR_X
from .sensor import STATUS_VALID


@dataclass
class RuleParams:
    min_range: float = 0.15
    max_sigma: float = 0.10
    h_obstacle: float = 0.12
    fit_window: float = 0.35
    fit_slope: float = 0.27          # tan(15 deg), steepest ramp we accept as road
    inlier: float = 0.07
    min_fit_points: int = 6
    hinges: tuple = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 99.0)
    cluster_radius: float = 0.35
    min_points: int = 2
    veil_range: float = 0.35
    veil_signal: float = 300.0
    veil_fraction: float = 0.35
    veil_guard: float = 0.45
    persist_range: float = 0.20
    use_persistence: bool = True


def points_from(rig, meas):
    """Back-project all reported targets -> arrays (x, y, z, signal, status, sigma, sensor, zone, slot)."""
    rows = []
    for si, (sensor, m) in enumerate(zip(rig, meas)):
        dirs = sensor.zone_dirs()
        pos = np.asarray(sensor.position, float)
        r, c, t = m.distance_m.shape
        for j in range(t):
            d = m.distance_m[..., j]
            ok = np.isfinite(d)
            p = pos + d[..., None] * dirs
            zr, zc = np.nonzero(ok)
            for a, b in zip(zr, zc):
                rows.append((p[a, b, 0], p[a, b, 1], p[a, b, 2], m.signal[a, b, j], m.status[a, b, j],
                             m.sigma_m[a, b, j], d[a, b], si, a * c + b, j))
    if not rows:
        return np.zeros((0, 10))
    return np.array(rows, dtype=float)


def fit_road(x, z, prm: RuleParams):
    """Return (b, x_h) of the hinge road model fitted to candidate road points."""
    best = (0.0, 99.0)
    best_sse = np.inf
    if x.size < prm.min_fit_points:
        return best
    for xh in prm.hinges:
        u = np.clip(x - xh, 0.0, None)
        uu = (u * u).sum()
        b = (u * z).sum() / uu if uu > 1e-9 else 0.0
        b = float(np.clip(b, 0.0, prm.fit_slope))
        sse = ((z - b * u) ** 2).sum()
        if sse < best_sse - 1e-12:
            best_sse, best = sse, (b, xh)
    return best


class RuleDetector:
    """Stateful frame-by-frame detector (state = last frame's obstacle zones)."""

    def __init__(self, rig, prm: RuleParams | None = None):
        self.rig = rig
        self.prm = prm or RuleParams()
        self.shapes = [(s.rows, s.cols) for s in rig]
        self.reset()

    def reset(self):
        self.prev = [np.full((r, c), np.nan) for r, c in self.shapes]

    def step(self, meas, return_debug=False):
        prm = self.prm
        P = points_from(self.rig, meas)
        res = dict(present=False, distance=np.nan, n_obstacle=0, degraded=False)
        cur = [np.full(sh, np.nan) for sh in self.shapes]
        if P.shape[0] == 0:
            self.prev = cur
            return (res, dict(points=P, label=np.zeros(0, int), road=(0.0, 99.0), veil=[])) if return_debug else res
        x, y, z, sig, st, sgm, rng_ = P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4], P[:, 5], P[:, 6]
        sid, zid = P[:, 7].astype(int), P[:, 8].astype(int)
        gate = (st == STATUS_VALID) & (rng_ >= prm.min_range) & (sgm <= prm.max_sigma)

        # near-field veil per sensor
        veil = []
        for k, (r, c) in enumerate(self.shapes):
            weak_near = (sid == k) & (st == STATUS_VALID) & (rng_ < prm.veil_range) & (sig < prm.veil_signal)
            frac = np.unique(zid[weak_near]).size / (r * c)
            v = frac >= prm.veil_fraction and r * c > 1
            veil.append(v)
            if v:
                gate &= ~((sid == k) & (rng_ < prm.veil_guard) & (sig < prm.veil_signal))
        res["degraded"] = any(veil)

        # road model
        cand = gate & (x > 0.3) & (x < 4.5) & (z < prm.fit_window + prm.fit_slope * np.clip(x - 0.5, 0, None))
        b, xh = fit_road(x[cand], z[cand], prm)
        resid = z - b * np.clip(x - xh, 0.0, None)
        inl = cand & (np.abs(resid) < prm.inlier)
        if inl.sum() >= prm.min_fit_points:
            b, xh = fit_road(x[inl], z[inl], prm)
            resid = z - b * np.clip(x - xh, 0.0, None)

        obstacle = gate & (resid > prm.h_obstacle)
        in_corr = (x >= CORRIDOR_X[0]) & (x <= CORRIDOR_X[1]) & (np.abs(y) <= CORRIDOR_HALF_WIDTH)

        # persistence against the previous frame
        persistent = np.zeros_like(obstacle)
        for i in np.nonzero(obstacle)[0]:
            r, c = self.shapes[sid[i]]
            a, bcol = divmod(zid[i], c)
            prev = self.prev[sid[i]][max(a - 1, 0):a + 2, max(bcol - 1, 0):bcol + 2]
            persistent[i] = np.any(np.abs(prev - rng_[i]) <= prm.persist_range)
            cur[sid[i]][a, bcol] = rng_[i] if np.isnan(cur[sid[i]][a, bcol]) else min(cur[sid[i]][a, bcol], rng_[i])
        self.prev = cur
        if not prm.use_persistence:
            persistent = obstacle.copy()
        cand_obs = obstacle & in_corr & persistent

        idx = np.nonzero(cand_obs)[0]
        support = np.zeros(P.shape[0], int)
        if idx.size:
            q = P[idx, :2]
            dd = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=2)
            support[idx] = (dd <= prm.cluster_radius).sum(1)
        need = 1 if max(r * c for r, c in self.shapes) == 1 else prm.min_points
        confirmed = cand_obs & (support >= need)
        if confirmed.any():
            res.update(present=True, distance=float(x[confirmed].min()), n_obstacle=int(confirmed.sum()))
        if return_debug:
            label = np.where(~gate, 0, np.where(confirmed, 3, np.where(obstacle & in_corr, 2, 1)))
            return res, dict(points=P, label=label, road=(b, xh), veil=veil)
        return res


def run_sequence(rig, frames, prm: RuleParams | None = None):
    det = RuleDetector(rig, prm)
    return [det.step(m) for m in frames]
