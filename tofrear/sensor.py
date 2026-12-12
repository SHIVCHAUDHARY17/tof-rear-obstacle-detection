"""Optical range sensor models.

``MultizoneToF`` is a direct Time-of-Flight (dToF) model: a 940 nm VCSEL flashes the
field of view, a SPAD array splits it into zones, and every zone builds a photon-timing
histogram. On-sensor firmware turns each histogram into up to two targets (distance,
signal, sigma, status), which is all the host processor ever sees.

The same class with 1x1 zones is a single-zone ToF ranger. ``IRTriangulation`` is the
classic low-cost alternative: a narrow IR spot whose position on a PSD gives distance.

Parameters are chosen to give datasheet-like behaviour for this class of sensor
(about 4 m range on bright targets in the dark, much less in sunlight on dark targets).
They are not a model of one specific part number.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Ground, cast, rot_dirs

C_LIGHT = 299_792_458.0
NO_TARGET = 255
STATUS_VALID = 0
STATUS_WEAK = 1


@dataclass
class Environment:
    """Everything about the world that is not geometry."""

    ambient: float = 0.0          # sunlight level, 0 = night, 1 = direct sun on the scene
    dirt: float = 0.0             # 0 = clean cover glass, 1 = heavily soiled
    fog_alpha: float = 0.0        # extinction coefficient of spray / fog (1/m)
    droplet_rate: float = 0.0     # probability that a ray hits a spray droplet
    temperature_c: float = 25.0   # (kept for completeness; not used in the physics)


@dataclass
class Measurement:
    """What the sensor reports for one frame. Arrays have shape (rows, cols, targets)."""

    distance_m: np.ndarray
    signal: np.ndarray
    sigma_m: np.ndarray
    status: np.ndarray
    ambient: np.ndarray           # (rows, cols) ambient counts per bin
    histograms: np.ndarray | None = None


@dataclass
class MultizoneToF:
    name: str
    position: tuple               # (x, y, z) in the vehicle frame
    yaw_deg: float = 0.0
    pitch_deg: float = 20.0
    fov_h_deg: float = 45.0
    fov_v_deg: float = 45.0
    rows: int = 8
    cols: int = 8
    sub: int = 6                  # rays per zone per axis
    bin_m: float = 0.0375         # 250 ps timing bins
    n_bins: int = 128
    pulse_sigma_bins: float = 1.4
    max_targets: int = 2
    k_signal: float = 2200.0      # counts from a 100 % target filling a zone at 1 m
    k_ambient: float = 55.0       # ambient counts per bin per (sun x albedo)
    dark_counts: float = 0.6      # per bin
    xtalk_counts: float = 900.0   # cover-glass crosstalk at dirt = 1 (residual after calibration)
    detect_snr: float = 5.0
    min_signal: float = 6.0       # counts; rejects single stray photons in the dark
    valid_snr: float = 8.0
    min_range_m: float = 0.02
    max_range_m: float = 4.5
    kind: str = "dtof"
    _cache: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- geometry
    def zone_angles(self):
        """Azimuth/elevation of zone centres in the sensor frame, shape (rows, cols)."""
        az = (np.arange(self.cols) + 0.5) / self.cols * self.fov_h_deg - self.fov_h_deg / 2
        el = (np.arange(self.rows) + 0.5) / self.rows * self.fov_v_deg - self.fov_v_deg / 2
        az = az[::-1]               # column 0 looks left
        el = el[::-1]               # row 0 looks up
        return np.meshgrid(az, el)

    def zone_dirs(self):
        """Unit vectors of zone centres in the vehicle frame, shape (rows, cols, 3)."""
        az, el = self.zone_angles()
        return rot_dirs(az, el, self.yaw_deg, self.pitch_deg)

    def _rays(self):
        if "rays" in self._cache:
            return self._cache["rays"]
        n = self.sub
        az_edges = np.linspace(self.fov_h_deg / 2, -self.fov_h_deg / 2, self.cols * n + 1)
        el_edges = np.linspace(self.fov_v_deg / 2, -self.fov_v_deg / 2, self.rows * n + 1)
        az = 0.5 * (az_edges[:-1] + az_edges[1:])
        el = 0.5 * (el_edges[:-1] + el_edges[1:])
        AZ, EL = np.meshgrid(az, el)                     # (rows*n, cols*n)
        dirs = rot_dirs(AZ, EL, self.yaw_deg, self.pitch_deg).reshape(-1, 3)
        zr = (np.arange(self.rows * n) // n)[:, None].repeat(self.cols * n, 1).ravel()
        zc = (np.arange(self.cols * n) // n)[None, :].repeat(self.rows * n, 0).ravel()
        zone = zr * self.cols + zc
        self._cache["rays"] = (dirs, zone)
        return dirs, zone

    # ---------------------------------------------------------------- physics
    def histograms(self, objects, ground: Ground, env: Environment, rng):
        dirs, zone = self._rays()
        o = np.asarray(self.position, dtype=float)
        hit = cast(o, dirs, objects, ground, max_range=self.max_range_m * 1.6)
        nz = self.rows * self.cols
        rays_per_zone = self.sub * self.sub
        bins = np.arange(self.n_bins) * self.bin_m + self.bin_m / 2

        finite = np.isfinite(hit.t)
        r = np.where(finite, hit.t, 1.0)
        cos_i = np.clip(-(hit.normal * dirs).sum(1), 0.0, 1.0)
        diffuse = hit.albedo * cos_i
        spec = hit.specular * cos_i ** hit.shininess
        refl = np.where(finite, diffuse + spec, 0.0)
        trans = (1.0 - 0.55 * env.dirt) ** 2 * np.exp(-2 * env.fog_alpha * r)
        k_sig = self.k_signal * 64.0 / (self.rows * self.cols)  # emitter power is shared by the zones
        energy = k_sig * refl * trans / np.maximum(r, 0.05) ** 2 / rays_per_zone

        # spray droplets: weak, random, short-range returns
        if env.droplet_rate > 0:
            drop = rng.random(dirs.shape[0]) < env.droplet_rate
            rd = rng.uniform(0.15, 1.6, size=dirs.shape[0])
            closer = drop & (rd < r)
            e_drop = k_sig * 0.25 / rd ** 2 / rays_per_zone
            r = np.where(closer, rd, r)
            energy = np.where(closer, e_drop, energy)
            finite = finite | closer

        # pulse returns -> histograms
        h = np.zeros((nz, self.n_bins))
        idx = r / self.bin_m
        span = np.arange(-4, 5)
        bi = np.floor(idx).astype(int)[:, None] + span[None, :]
        w = np.exp(-0.5 * ((bi + 0.5 - idx[:, None]) / self.pulse_sigma_bins) ** 2)
        w /= np.sqrt(2 * np.pi) * self.pulse_sigma_bins
        w *= (energy * finite)[:, None]
        ok = (bi >= 0) & (bi < self.n_bins)
        np.add.at(h, (np.repeat(zone, span.size)[ok.ravel()], bi.ravel()[ok.ravel()]), w.ravel()[ok.ravel()])

        # sunlight reflected by the scene (sky counts as fairly bright)
        scene_alb = np.where(np.isfinite(hit.t), hit.albedo, 0.5)
        amb_zone = np.bincount(zone, weights=scene_alb, minlength=nz) / rays_per_zone
        zone_sa = self.fov_h_deg * self.fov_v_deg / (self.rows * self.cols) / (2025.0 / 64)
        ambient = self.k_ambient * zone_sa * env.ambient * amb_zone * (1.0 - 0.55 * env.dirt) + self.dark_counts

        # fog / spray backscatter: continuous return close to the sensor
        if env.fog_alpha > 0:
            back = 20.0 * env.fog_alpha * np.exp(-2 * env.fog_alpha * bins) / np.maximum(bins, 0.15) ** 2
            h += back[None, :] * self.bin_m

        # dirty cover glass: crosstalk peak at ~0 m and scattering into neighbour zones
        if env.dirt > 0:
            x = np.exp(-0.5 * ((bins - 0.02) / (self.pulse_sigma_bins * self.bin_m)) ** 2)
            h += self.xtalk_counts * env.dirt * x[None, :] / x.sum()
            hz = h.reshape(self.rows, self.cols, self.n_bins)
            blur = np.zeros_like(hz)
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                blur += np.roll(np.roll(hz, dr, 0), dc, 1)
            k = 0.06 * env.dirt
            h = ((1 - 4 * k) * hz + k * blur).reshape(nz, self.n_bins)

        lam = h + ambient[:, None]
        counts = rng.poisson(lam).astype(float)
        return counts, ambient

    # ---------------------------------------------------------------- firmware
    def process(self, counts):
        """Emulate on-sensor histogram processing -> up to `max_targets` per zone."""
        nz = counts.shape[0]
        nt = self.max_targets
        # ambient estimate: trimmed mean (most bins hold no return, peaks are excluded)
        srt = np.sort(counts, axis=1)
        amb = srt[:, : int(self.n_bins * 0.8)].mean(axis=1)
        k = np.arange(-4, 5)
        kern = np.exp(-0.5 * (k / self.pulse_sigma_bins) ** 2)
        kern /= kern.sum()
        x = counts - amb[:, None]
        pad = np.pad(x, ((0, 0), (4, 4)))
        filt = sum(kern[i] * pad[:, i:i + self.n_bins] for i in range(kern.size))
        noise = np.sqrt(np.maximum(amb, 1.0) * (kern ** 2).sum())
        snr = filt / noise[:, None]
        lo = max(int(self.min_range_m / self.bin_m), 1)
        hi = min(int(self.max_range_m / self.bin_m), self.n_bins - 1)
        s = snr
        is_peak = np.zeros_like(s, dtype=bool)
        is_peak[:, lo:hi] = ((s[:, lo:hi] >= self.detect_snr)
                             & (filt[:, lo:hi] * np.sqrt(2 * np.pi) * self.pulse_sigma_bins >= self.min_signal) & (s[:, lo:hi] >= s[:, lo - 1:hi - 1])
                             & (s[:, lo:hi] > s[:, lo + 1:hi + 1]))
        # keep the strongest peaks, then report closest first
        score = np.where(is_peak, s, -np.inf)
        top = np.argsort(-score, axis=1)[:, :nt]
        top_s = np.take_along_axis(score, top, 1)
        order = np.argsort(np.where(np.isfinite(top_s), top, 10 ** 6), axis=1)
        top = np.take_along_axis(top, order, 1)
        top_s = np.take_along_axis(top_s, order, 1)
        ok = np.isfinite(top_s)
        zi = np.arange(nz)[:, None].repeat(nt, 1)
        bm = np.clip(top - 1, 0, self.n_bins - 1)
        bp = np.clip(top + 1, 0, self.n_bins - 1)
        y0, y1, y2 = filt[zi, bm], filt[zi, top], filt[zi, bp]
        den = y0 - 2 * y1 + y2
        with np.errstate(divide="ignore", invalid="ignore"):
            off = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0)
        off = np.clip(off, -0.5, 0.5)
        dist = np.where(ok, (top + 0.5 + off) * self.bin_m, np.nan)
        sig = np.where(ok, y1 * np.sqrt(2 * np.pi) * self.pulse_sigma_bins, 0.0)
        sigma = np.where(ok, self.pulse_sigma_bins * self.bin_m / np.maximum(top_s, 1e-3) * 2.0, np.nan)
        status = np.where(ok, np.where(top_s >= self.valid_snr, STATUS_VALID, STATUS_WEAK),
                          NO_TARGET).astype(np.uint8)
        shp = (self.rows, self.cols, nt)
        return Measurement(dist.reshape(shp), sig.reshape(shp), sigma.reshape(shp),
                           status.reshape(shp), amb.reshape(self.rows, self.cols))

    def measure(self, objects, ground, env, rng, keep_hist=False):
        counts, _ = self.histograms(objects, ground, env, rng)
        m = self.process(counts)
        if keep_hist:
            m.histograms = counts.reshape(self.rows, self.cols, -1)
        return m


@dataclass
class IRTriangulation:
    """Low-cost IR triangulation ranger (narrow spot, PSD readout).

    Strengths: almost independent of target reflectivity, very cheap.
    Weaknesses: short range, error grows with distance squared, saturates in sunlight.
    """

    name: str
    position: tuple
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    beam_deg: float = 4.0
    min_range_m: float = 0.20
    max_range_m: float = 1.50
    sub: int = 7
    rows: int = 1
    cols: int = 1
    max_targets: int = 1
    kind: str = "ir_tri"

    def zone_dirs(self):
        return rot_dirs(np.zeros((1, 1)), np.zeros((1, 1)), self.yaw_deg, self.pitch_deg)

    def measure(self, objects, ground, env, rng, keep_hist=False):
        a = np.linspace(-self.beam_deg / 2, self.beam_deg / 2, self.sub)
        AZ, EL = np.meshgrid(a, a)
        dirs = rot_dirs(AZ, EL, self.yaw_deg, self.pitch_deg).reshape(-1, 3)
        hit = cast(np.asarray(self.position, float), dirs, objects, ground, 4.0)
        dist = np.full((1, 1, 1), np.nan)
        sig = np.zeros((1, 1, 1))
        sigma = np.full((1, 1, 1), np.nan)
        status = np.full((1, 1, 1), NO_TARGET, dtype=np.uint8)
        fin = np.isfinite(hit.t)
        if fin.mean() > 0.3:
            r = np.median(hit.t[fin])
            alb = np.median(hit.albedo[fin])
            power = alb * (1 - 0.55 * env.dirt) ** 2 * np.exp(-2 * env.fog_alpha * r) / r ** 2
            sun_ok = env.ambient * (1 - 0.55 * env.dirt) < 0.75
            if self.min_range_m <= r <= self.max_range_m and power > 0.02 and sun_ok:
                s = 0.012 * (r / 0.5) ** 2 + 0.01 * env.ambient
                dist[0, 0, 0] = r + rng.normal(0, s)
                sig[0, 0, 0] = power * 1000
                sigma[0, 0, 0] = s
                status[0, 0, 0] = STATUS_VALID
        amb = np.full((1, 1), env.ambient * 50)
        return Measurement(dist, sig, sigma, status, amb)
