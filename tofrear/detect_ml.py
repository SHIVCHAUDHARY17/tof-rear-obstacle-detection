"""Learned obstacle detector: a small CNN on the raw zone maps of both sensors.

It sees exactly what the rule-based detector sees (current and previous frame of every
zone: up to two targets with range, signal and status, plus ambient) and also gets the
fixed zone directions, so it can learn the mounting geometry. It predicts
"obstacle in corridor" and the distance to it. The same 2-of-3 confirmation is applied
afterwards, so the comparison with the rules is fair.

~50 k parameters: about 50 kB as int8, small enough for a Cortex-M class MCU.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - the rule-based part works without torch
    torch = None
    nn = None

from .sensor import STATUS_VALID, STATUS_WEAK

D_SCALE = 4.5
GT_SCALE = 3.0


def frame_features(meas):
    """Per-sensor zone features for one frame -> (C, rows, cols)."""
    chans = []
    for m in meas:
        for j in range(m.distance_m.shape[-1]):
            d = m.distance_m[..., j]
            ok = np.isfinite(d)
            chans += [np.where(ok, d / D_SCALE, 0.0),
                      np.log1p(np.where(ok, np.maximum(m.signal[..., j], 0), 0.0)) / 10.0,
                      (m.status[..., j] == STATUS_VALID).astype(float),
                      (m.status[..., j] == STATUS_WEAK).astype(float)]
        chans.append(np.log1p(m.ambient) / 5.0)
    return np.stack(chans).astype(np.float32)


def geometry_channels(rig):
    ch = []
    for s in rig:
        d = s.zone_dirs()
        ch += [d[..., 0], d[..., 1], d[..., 2]]
    return np.stack(ch).astype(np.float32)


def sequence_features(rig, frames):
    """Stack current + previous frame + geometry -> (T, C, rows, cols)."""
    g = geometry_channels(rig)
    f = [frame_features(m) for m in frames]
    out = []
    for t in range(len(f)):
        prev = f[t - 1] if t > 0 else np.zeros_like(f[t])
        out.append(np.concatenate([f[t], prev, g]))
    return np.stack(out)


def labels(seq):
    y = np.array([0.0 if g is None else 1.0 for g in seq.gt], np.float32)
    d = np.array([0.0 if g is None else g / GT_SCALE for g in seq.gt], np.float32)
    return y, d


if nn is not None:
    class ZoneNet(nn.Module):
        def __init__(self, c_in: int):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(c_in, 32, 3, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
                nn.Linear(64, 2))

        def forward(self, x):
            return self.f(x)


def train(X, y, d, epochs=12, seed=0, log=print):
    torch.manual_seed(seed)
    model = ZoneNet(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    Xt, yt, dt = map(torch.from_numpy, (X, y, d))
    n = Xt.shape[0]
    bce = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        model.train()
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            out = model(Xt[b])
            loss = bce(out[:, 0], yt[b])
            pos = yt[b] > 0.5
            if pos.any():
                loss = loss + 4.0 * (out[pos, 1] - dt[b][pos]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * b.numel()
        for g in opt.param_groups:
            g["lr"] *= 0.82
        log(f"  epoch {ep + 1:2d}  loss {tot / n:.4f}")
    model.eval()
    return model


def predict(model, X, threshold=0.5):
    with torch.no_grad():
        out = model(torch.from_numpy(X)).numpy()
    p = 1 / (1 + np.exp(-out[:, 0]))
    return p >= threshold, np.clip(out[:, 1], 0, None) * GT_SCALE, p


def n_params(model):
    return sum(p.numel() for p in model.parameters())
