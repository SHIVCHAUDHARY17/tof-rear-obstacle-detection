"""Scene geometry and vectorised ray casting.

Vehicle frame (metres):
    x  points backwards, away from the rear bumper (x = 0 is the bumper)
    y  points to the left
    z  points up, z = 0 is the road surface below the bumper
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

INF = np.inf


@dataclass
class Material:
    """Diffuse reflectivity at 940 nm plus an optional specular lobe."""

    name: str
    albedo: float              # diffuse (Lambertian) reflectivity, 0..1
    specular: float = 0.0      # strength of the mirror-like lobe
    shininess: float = 200.0   # lobe width (higher = narrower)


MATERIALS = {
    "asphalt": Material("asphalt", 0.12),
    "concrete": Material("concrete", 0.35),
    "white_wall": Material("white_wall", 0.80),
    "grey": Material("grey", 0.40),
    "dark_cloth": Material("dark_cloth", 0.05),
    "light_cloth": Material("light_cloth", 0.50),
    "metal_pole": Material("metal_pole", 0.25, specular=0.6, shininess=60),
    "car_paint": Material("car_paint", 0.06, specular=3.0, shininess=400),
    "plastic_bin": Material("plastic_bin", 0.30),
}


@dataclass
class Box:
    """Axis-aligned box."""

    lo: tuple
    hi: tuple
    material: Material
    label: str = "box"

    def shifted(self, dx: float, dy: float = 0.0) -> "Box":
        return Box((self.lo[0] + dx, self.lo[1] + dy, self.lo[2]),
                   (self.hi[0] + dx, self.hi[1] + dy, self.hi[2]), self.material, self.label)

    def footprint(self):
        return self.lo[0], self.hi[0], self.lo[1], self.hi[1]

    @property
    def top(self):
        return self.hi[2]

    @property
    def bottom(self):
        return self.lo[2]


@dataclass
class Cylinder:
    """Vertical cylinder standing on (or floating above) the road."""

    cx: float
    cy: float
    radius: float
    z0: float
    z1: float
    material: Material
    label: str = "cylinder"

    def shifted(self, dx: float, dy: float = 0.0) -> "Cylinder":
        return Cylinder(self.cx + dx, self.cy + dy, self.radius, self.z0, self.z1, self.material, self.label)

    def footprint(self):
        return self.cx - self.radius, self.cx + self.radius, self.cy - self.radius, self.cy + self.radius

    @property
    def top(self):
        return self.z1

    @property
    def bottom(self):
        return self.z0


@dataclass
class Ground:
    """Flat road that can rise into an incline (e.g. a driveway ramp) at x = ramp_start."""

    material: Material = field(default_factory=lambda: MATERIALS["asphalt"])
    ramp_start: float = INF
    ramp_deg: float = 0.0

    def height(self, x):
        x = np.asarray(x, dtype=float)
        if not np.isfinite(self.ramp_start) or self.ramp_deg == 0.0:
            return np.zeros_like(x)
        return np.clip(x - self.ramp_start, 0.0, None) * np.tan(np.radians(self.ramp_deg))


@dataclass
class Hit:
    t: np.ndarray        # range along the ray, inf if nothing was hit
    normal: np.ndarray   # (N, 3) unit surface normal
    albedo: np.ndarray
    specular: np.ndarray
    shininess: np.ndarray
    obj: np.ndarray      # index of the hit object, -1 ground, -2 nothing


def _ray_ground(o, d, g: Ground):
    t = np.full(d.shape[0], INF)
    n = np.zeros_like(d)
    n[:, 2] = 1.0
    down = d[:, 2] < -1e-9
    t0 = np.where(down, -o[2] / np.where(down, d[:, 2], -1.0), INF)
    x0 = o[0] + t0 * d[:, 0]
    flat_ok = down & (x0 < g.ramp_start)
    t = np.where(flat_ok, t0, t)
    if np.isfinite(g.ramp_start) and g.ramp_deg != 0.0:
        s = np.tan(np.radians(g.ramp_deg))
        # plane z = s * (x - x_r)   ->  z - s x + s x_r = 0
        denom = d[:, 2] - s * d[:, 0]
        num = -(o[2] - s * o[0] + s * g.ramp_start)
        with np.errstate(divide="ignore", invalid="ignore"):
            tr = num / denom
        xr = o[0] + tr * d[:, 0]
        ramp_ok = (tr > 1e-6) & (xr >= g.ramp_start) & np.isfinite(tr)
        better = ramp_ok & (tr < t)
        t = np.where(better, tr, t)
        rn = np.array([-s, 0.0, 1.0]) / np.sqrt(1 + s * s)
        n[better] = rn
    return t, n


def _ray_box(o, d, b: Box):
    lo = np.asarray(b.lo)
    hi = np.asarray(b.hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (lo - o) * inv
        t2 = (hi - o) * inv
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    tmin = np.where(np.isnan(tmin), -INF, tmin)
    tmax = np.where(np.isnan(tmax), INF, tmax)
    tn = tmin.max(axis=1)
    tf = tmax.min(axis=1)
    ok = (tn <= tf) & (tn > 1e-6)
    t = np.where(ok, tn, INF)
    axis = tmin.argmax(axis=1)
    n = np.zeros_like(d)
    sign = -np.sign(d[np.arange(d.shape[0]), axis])
    n[np.arange(d.shape[0]), axis] = sign
    return t, n


def _ray_cyl(o, d, c: Cylinder):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _ray_cyl_impl(o, d, c)


def _ray_cyl_impl(o, d, c: Cylinder):
    ox, oy = o[0] - c.cx, o[1] - c.cy
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    bq = 2 * (ox * d[:, 0] + oy * d[:, 1])
    cq = ox * ox + oy * oy - c.radius ** 2
    disc = bq * bq - 4 * a * cq
    t = np.full(d.shape[0], INF)
    n = np.zeros_like(d)
    ok = (disc >= 0) & (a > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    ts = np.where(ok, (-bq - sq) / (2 * np.where(a > 1e-12, a, 1.0)), INF)
    z = o[2] + ts * d[:, 2]
    side = ok & (ts > 1e-6) & (z >= c.z0) & (z <= c.z1)
    t = np.where(side, ts, t)
    px = ox + ts * d[:, 0]
    py = oy + ts * d[:, 1]
    rn = np.stack([px, py, np.zeros_like(px)], axis=1) / c.radius
    n[side] = rn[side]
    # top cap (seen from above)
    down = d[:, 2] < -1e-9
    tc = np.where(down, (c.z1 - o[2]) / np.where(down, d[:, 2], -1.0), INF)
    qx = ox + tc * d[:, 0]
    qy = oy + tc * d[:, 1]
    cap = down & (tc > 1e-6) & (qx * qx + qy * qy <= c.radius ** 2) & (tc < t)
    t = np.where(cap, tc, t)
    n[cap] = np.array([0.0, 0.0, 1.0])
    return t, n


def cast(origin, dirs, objects, ground: Ground, max_range: float = 8.0) -> Hit:
    """Return the first surface hit along each ray."""
    o = np.asarray(origin, dtype=float)
    d = np.asarray(dirs, dtype=float)
    t, n = _ray_ground(o, d, ground)
    obj = np.where(np.isfinite(t), -1, -2)
    alb = np.full(d.shape[0], ground.material.albedo)
    spe = np.full(d.shape[0], ground.material.specular)
    shi = np.full(d.shape[0], ground.material.shininess)
    for i, ob in enumerate(objects):
        if isinstance(ob, Box):
            ti, ni = _ray_box(o, d, ob)
        else:
            ti, ni = _ray_cyl(o, d, ob)
        better = ti < t
        t = np.where(better, ti, t)
        n[better] = ni[better]
        obj = np.where(better, i, obj)
        alb = np.where(better, ob.material.albedo, alb)
        spe = np.where(better, ob.material.specular, spe)
        shi = np.where(better, ob.material.shininess, shi)
    far = t > max_range
    t = np.where(far, INF, t)
    obj = np.where(far, -2, obj)
    return Hit(t, n, alb, spe, shi, obj)


def rot_dirs(az_deg, el_deg, yaw_deg, pitch_deg):
    """Unit direction vectors for sensor-frame angles (azimuth left +, elevation up +),
    rotated by the sensor's mounting yaw (left +) and pitch (down +)."""
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    v = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)
    p = np.radians(-pitch_deg)
    ry = np.array([[np.cos(p), 0, -np.sin(p)], [0, 1, 0], [np.sin(p), 0, np.cos(p)]])
    y = np.radians(yaw_deg)
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return v @ ry.T @ rz.T
