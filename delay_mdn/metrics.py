"""Metrics for probabilistic delay forecasts.

Every model is evaluated through the same interface: it returns a matrix of S samples per
flight, shape (N, S), in minutes. All scores below are computed from those samples, so the
MDN, random forest + KDE, quantile boosting and the empirical baseline are compared on equal terms.

Scores (lower is better unless stated):
  crps       continuous ranked probability score, minutes (Gneiting & Raftery, 2007)
  pinball    mean quantile loss over a fixed grid of quantile levels, minutes
  mae_median mean absolute error of the predicted median, minutes
  covXX      empirical coverage of the central XX% interval (calibration: should be ~ XX%)
  widthXX    mean width of that interval, minutes (sharpness: narrower is better *if* calibrated)
  brierT     Brier score of the predicted probability that delay exceeds T minutes
  f1_T       F1 for "delay > T" using predicted probability >= 0.5 (higher is better)
"""
from __future__ import annotations

import numpy as np

TAUS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
LEVELS = (0.5, 0.8, 0.9, 0.95)
THRESHOLDS = (15, 60)


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-observation CRPS from samples: E|X - y| - 0.5 E|X - X'|."""
    s = np.sort(samples, axis=1)
    n_s = s.shape[1]
    term1 = np.abs(s - y[:, None]).mean(axis=1)
    w = 2.0 * np.arange(1, n_s + 1) - n_s - 1.0
    term2 = (s * w[None, :]).sum(axis=1) / (n_s * n_s)      # = 0.5 * E|X - X'|
    return term1 - term2


class MetricAccumulator:
    """Accumulate metrics over chunks so the full test set never has to sit in memory."""

    def __init__(self, taus=TAUS, levels=LEVELS, thresholds=THRESHOLDS, pit_bins=10, seed=0):
        self.taus, self.levels, self.thresholds, self.pit_bins = taus, levels, thresholds, pit_bins
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.sum = {}
        self.conf = {t: np.zeros(3) for t in thresholds}      # tp, fp, fn
        self.pit = np.zeros(pit_bins)

    def _add(self, key, value):
        self.sum[key] = self.sum.get(key, 0.0) + float(np.sum(value))

    def update(self, samples: np.ndarray, y: np.ndarray):
        samples = np.asarray(samples, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        s = np.sort(samples, axis=1)
        self.n += len(y)

        self._add("crps", crps_samples(s, y))

        q = np.quantile(s, self.taus, axis=1)                  # (T, N)
        diff = y[None, :] - q
        tau = np.asarray(self.taus)[:, None]
        self._add("pinball", np.maximum(tau * diff, (tau - 1.0) * diff).mean(axis=0))
        self._add("mae_median", np.abs(y - np.quantile(s, 0.5, axis=1)))

        for lv in self.levels:
            lo = np.quantile(s, (1 - lv) / 2, axis=1)
            hi = np.quantile(s, 1 - (1 - lv) / 2, axis=1)
            tag = int(round(lv * 100))
            self._add(f"cov{tag}", (y >= lo) & (y <= hi))
            self._add(f"width{tag}", hi - lo)

        for thr in self.thresholds:
            p = (s > thr).mean(axis=1)
            truth = y > thr
            self._add(f"brier{thr}", (p - truth) ** 2)
            pred = p >= 0.5
            self.conf[thr] += np.array([np.sum(pred & truth), np.sum(pred & ~truth), np.sum(~pred & truth)])

        below = (s < y[:, None]).mean(axis=1)
        equal = (s == y[:, None]).mean(axis=1)
        u = below + self.rng.random(len(y)) * equal            # randomised PIT
        self.pit += np.histogram(u, bins=self.pit_bins, range=(0, 1))[0]

    def summary(self) -> dict:
        out = {k: v / self.n for k, v in self.sum.items()}
        for thr, (tp, fp, fn) in self.conf.items():
            denom = 2 * tp + fp + fn
            out[f"f1_{thr}"] = float(2 * tp / denom) if denom > 0 else float("nan")
        out["n"] = self.n
        return out


def evaluate(sample_fn, ds, n_samples=200, chunk=20000, seed=0) -> MetricAccumulator:
    """sample_fn(dataset_chunk, n_samples, seed) -> (n_chunk, n_samples) array of minutes."""
    acc = MetricAccumulator(seed=seed)
    for i, start in enumerate(range(0, len(ds), chunk)):
        idx = np.arange(start, min(start + chunk, len(ds)))
        sub = ds.subset(idx)
        acc.update(sample_fn(sub, n_samples, seed + i), sub.y)
    return acc
