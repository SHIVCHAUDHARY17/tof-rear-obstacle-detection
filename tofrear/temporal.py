"""Frame-to-frame confirmation shared by both detectors (so the comparison is fair).

An obstacle is reported when it was seen in at least 2 of the last 3 frames with
consistent range; the reported distance is the median of those raw ranges.
"""
from __future__ import annotations

import numpy as np


class Confirm:
    def __init__(self, m: int = 2, n: int = 3, max_jump: float = 0.35):
        self.m, self.n, self.max_jump = m, n, max_jump
        self.hist: list = []

    def reset(self):
        self.hist = []

    def update(self, present: bool, distance: float):
        self.hist.append(distance if present else np.nan)
        self.hist = self.hist[-self.n:]
        v = np.array(self.hist)
        v = v[np.isfinite(v)]
        if v.size < self.m:
            return False, np.nan
        med = float(np.median(v))
        if np.sum(np.abs(v - med) <= self.max_jump) < self.m:
            return False, np.nan
        return True, med


def run(frames_raw):
    """frames_raw: list of (present, distance) -> list of confirmed (present, distance)."""
    c = Confirm()
    return [c.update(p, d) for p, d in frames_raw]
