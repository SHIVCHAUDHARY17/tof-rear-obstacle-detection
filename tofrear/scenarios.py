"""Obstacles, operating conditions and reversing sequences with ground truth."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import MATERIALS as M, Box, Cylinder, Ground
from .rigs import CORRIDOR_HALF_WIDTH, CORRIDOR_X, MIN_OBSTACLE_HEIGHT
from .sensor import Environment

FPS = 15.0


def make_target(kind: str, x: float, y: float, material: str | None = None):
    """An obstacle whose nearest face is `x` metres behind the bumper, centred at lateral `y`."""
    if kind == "wall":
        return Box((x, y - 2.0, 0.0), (x + 0.2, y + 2.0, 2.0), M[material or "white_wall"], "wall")
    if kind == "pole":
        r = 0.05
        return Cylinder(x + r, y, r, 0.0, 1.5, M[material or "metal_pole"], "pole")
    if kind == "child":
        r = 0.15
        return Cylinder(x + r, y, r, 0.0, 1.10, M[material or "light_cloth"], "child")
    if kind == "adult":
        r = 0.20
        return Cylinder(x + r, y, r, 0.0, 1.75, M[material or "light_cloth"], "adult")
    if kind == "bin":
        return Box((x, y - 0.3, 0.0), (x + 0.6, y + 0.3, 1.05), M[material or "plastic_bin"], "bin")
    if kind == "bicycle":
        return Box((x, y - 0.85, 0.05), (x + 0.10, y + 0.85, 1.0), M[material or "grey"], "bicycle")
    if kind == "car_bumper":   # parked car behind us: bodywork floats above the road
        return Box((x, y - 0.9, 0.30), (x + 1.0, y + 0.9, 1.25), M[material or "car_paint"], "car")
    if kind == "curb":
        return Box((x, y - 3.0, 0.0), (x + 0.3, y + 3.0, 0.15), M[material or "concrete"], "curb")
    if kind == "low_box":
        return Box((x, y - 0.2, 0.0), (x + 0.4, y + 0.2, 0.25), M[material or "grey"], "low box")
    raise ValueError(kind)


TARGETS = ["wall", "pole", "child", "adult", "bin", "bicycle", "car_bumper", "curb", "low_box"]
DARK_VARIANT = {"child": "dark_cloth", "adult": "dark_cloth", "bin": "dark_cloth", "wall": "grey",
                "bicycle": "dark_cloth", "low_box": "dark_cloth"}


CONDITIONS = {
    "night": Environment(ambient=0.0),
    "overcast": Environment(ambient=0.35),
    "direct sun": Environment(ambient=1.0),
    "dirty lens": Environment(ambient=0.2, dirt=0.6),
    "road spray": Environment(ambient=0.2, fog_alpha=0.35, droplet_rate=0.004),
    "ramp": Environment(ambient=0.2),           # geometry differs, see make_ground
}


def make_ground(condition: str, rng) -> Ground:
    if condition == "ramp":
        return Ground(ramp_start=rng.uniform(0.8, 2.2), ramp_deg=rng.uniform(6.0, 12.0))
    return Ground()


MIN_OVERLAP = 0.10   # an object must reach at least 10 cm into the corridor to count


def ground_truth(objects):
    """Nearest obstacle inside the corridor (distance from bumper) or None."""
    best = None
    x0, x1 = CORRIDOR_X
    for ob in objects:
        if ob.top < MIN_OBSTACLE_HEIGHT:
            continue
        fx0, fx1, fy0, fy1 = ob.footprint()
        if fy1 < -CORRIDOR_HALF_WIDTH + MIN_OVERLAP or fy0 > CORRIDOR_HALF_WIDTH - MIN_OVERLAP:
            continue
        if fx1 < x0 or fx0 > x1:
            continue
        d = max(fx0, x0)
        best = d if best is None else min(best, d)
    return best


@dataclass
class Sequence:
    condition: str
    target: str | None
    material: str | None
    lateral: float
    ground: Ground
    env: Environment
    objects_per_frame: list = field(default_factory=list)
    gt: list = field(default_factory=list)          # nearest obstacle distance or None per frame
    seed: int = 0

    @property
    def name(self):
        t = self.target or "no obstacle"
        dark = " (dark)" if self.material in ("dark_cloth", "grey") and self.target in DARK_VARIANT else ""
        return f"{t}{dark} | {self.condition}"


def reversing_sequence(condition, target, lateral=0.0, material=None, start=4.2, stop=0.25,
                       speed=1.0, seed=0, rng=None):
    """The car reverses at `speed` m/s towards a static obstacle."""
    rng = rng or np.random.default_rng(seed)
    env = CONDITIONS[condition]
    ground = make_ground(condition, rng)
    seq = Sequence(condition, target, material, lateral, ground, env, seed=seed)
    n = int((start - stop) / speed * FPS) + 1
    for i in range(n):
        x = start - i * speed / FPS
        objs = [] if target is None else [make_target(target, x, lateral, material)]
        seq.objects_per_frame.append(objs)
        seq.gt.append(ground_truth(objs))
    return seq


def random_sequence(rng, conditions=None, p_empty=0.22):
    conditions = conditions or list(CONDITIONS)
    cond = conditions[rng.integers(len(conditions))]
    if rng.random() < p_empty:
        target, mat, lat = None, None, 0.0
    else:
        target = TARGETS[rng.integers(len(TARGETS))]
        mat = DARK_VARIANT.get(target) if rng.random() < 0.35 else None
        lat = rng.uniform(-1.6, 1.6) if target not in ("wall", "curb") else rng.uniform(-0.5, 0.5)
    return reversing_sequence(cond, target, lat, mat, start=rng.uniform(3.6, 4.4),
                              speed=rng.uniform(0.6, 1.4), seed=int(rng.integers(1 << 30)), rng=rng)


def simulate(rig, seq: Sequence, rng=None, keep_hist=False):
    """Run every sensor of the rig over the sequence -> list (frames) of list (sensors) of Measurement."""
    rng = rng or np.random.default_rng(seq.seed + 1)
    out = []
    for objs in seq.objects_per_frame:
        out.append([s.measure(objs, seq.ground, seq.env, rng, keep_hist=keep_hist) for s in rig])
    return out
