"""Baselines. All expose  fit(train, val)  and  sample(ds, n_samples, seed) -> (N, S) minutes.

1. EmpiricalBaseline  - no learning: the historical delay distribution of the flight's
                        (carrier, origin, hour) group, falling back to coarser groups.
2. RFKDE              - random forest regression whose per-tree predictions are collected and
                        smoothed with a Gaussian kernel (the approach of Zoutendijk & Mitici, 2021).
3. QuantileGBM        - gradient boosting with quantile loss at several levels, sorted to remove
                        quantile crossing, then interpolated to a full distribution.

These use scikit-learn. Only the MDN (mdn.py) is implemented from scratch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from metrics import crps_samples


def _subsample(ds, max_n, seed):
    if len(ds) <= max_n:
        return ds
    idx = np.sort(np.random.default_rng(seed).choice(len(ds), max_n, replace=False))
    return ds.subset(idx)


class TreeFeatures:
    """Target-encode the three categorical columns (smoothed mean of asinh(delay/10))."""

    def fit(self, train):
        z = np.arcsinh(train.y / 10.0)
        self.gm = float(z.mean())
        self.maps = []
        for j in range(train.cat.shape[1]):
            s = pd.DataFrame({"c": train.cat[:, j], "z": z}).groupby("c")["z"].agg(["sum", "count"])
            self.maps.append((s["sum"] + 20 * self.gm) / (s["count"] + 20))
        return self

    def transform(self, ds):
        cols = [pd.Series(ds.cat[:, j]).map(self.maps[j]).fillna(self.gm).to_numpy()
                for j in range(ds.cat.shape[1])]
        return np.column_stack(cols + [ds.hour.astype(float), ds.num]).astype(np.float32)


class EmpiricalBaseline:
    name = "empirical (carrier, origin, hour)"

    def __init__(self, min_count=50):
        self.min_count = min_count

    def fit(self, train, val=None):
        d = pd.DataFrame({"c": train.cat[:, 0], "o": train.cat[:, 1], "h": train.hour, "y": train.y})
        self.glob = d["y"].to_numpy()
        self.l1 = {k: v.to_numpy() for k, v in d.groupby(["c", "o", "h"])["y"] if len(v) >= self.min_count}
        self.l2 = {k: v.to_numpy() for k, v in d.groupby(["o", "h"])["y"] if len(v) >= self.min_count}
        return self

    def sample(self, ds, n_samples=200, seed=0):
        rng = np.random.default_rng(seed)
        d = pd.DataFrame({"c": ds.cat[:, 0], "o": ds.cat[:, 1], "h": ds.hour})
        out = np.empty((len(d), n_samples), np.float32)
        for key, idx in d.groupby(["c", "o", "h"]).indices.items():
            pool = self.l1.get(key)
            if pool is None:
                pool = self.l2.get((key[1], key[2]), self.glob)
            out[idx] = rng.choice(pool, size=(len(idx), n_samples))
        return out


class RFKDE:
    name = "random forest + KDE"

    def __init__(self, n_estimators=100, max_depth=14, min_samples_leaf=25, max_train=300_000,
                 bandwidths=(2.0, 4.0, 8.0, 16.0, 32.0), seed=0):
        self.n_estimators, self.max_depth, self.min_samples_leaf = n_estimators, max_depth, min_samples_leaf
        self.max_train, self.bandwidths, self.seed = max_train, bandwidths, seed

    def _tree_preds(self, ds):
        x = self.tf.transform(ds)
        return np.column_stack([t.predict(x) for t in self.rf.estimators_]).astype(np.float32)

    @staticmethod
    def _draw(P, bw, n_samples, rng):
        idx = rng.integers(0, P.shape[1], size=(P.shape[0], n_samples))
        return np.take_along_axis(P, idx, axis=1) + rng.normal(0, bw, size=idx.shape).astype(np.float32)

    def fit(self, train, val):
        tr = _subsample(train, self.max_train, self.seed)
        self.tf = TreeFeatures().fit(tr)
        self.rf = RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, max_features=0.5,
            n_jobs=-1, random_state=self.seed).fit(self.tf.transform(tr), tr.y)
        # choose the kernel bandwidth on validation data by CRPS
        vs = _subsample(val, 20000, self.seed)
        P = self._tree_preds(vs)
        rng = np.random.default_rng(self.seed)
        scores = {bw: crps_samples(self._draw(P, bw, 100, rng), vs.y).mean() for bw in self.bandwidths}
        self.bw = min(scores, key=scores.get)
        print(f"  RF+KDE bandwidth chosen on validation: {self.bw} min  (CRPS by bandwidth: "
              + ", ".join(f"{k}: {v:.2f}" for k, v in scores.items()) + ")")
        return self

    def sample(self, ds, n_samples=200, seed=0):
        return self._draw(self._tree_preds(ds), self.bw, n_samples, np.random.default_rng(seed))


class QuantileGBM:
    name = "quantile gradient boosting"
    QS = (0.02, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.98)

    def __init__(self, max_iter=200, learning_rate=0.08, max_train=500_000, seed=0):
        self.max_iter, self.learning_rate, self.max_train, self.seed = max_iter, learning_rate, max_train, seed

    def fit(self, train, val=None):
        tr = _subsample(train, self.max_train, self.seed)
        self.tf = TreeFeatures().fit(tr)
        x = self.tf.transform(tr)
        self.models = []
        for q in self.QS:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=self.max_iter, learning_rate=self.learning_rate,
                max_leaf_nodes=31, min_samples_leaf=50, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=10, random_state=self.seed)
            self.models.append(m.fit(x, tr.y))
        return self

    def sample(self, ds, n_samples=200, seed=0):
        x = self.tf.transform(ds)
        Q = np.sort(np.column_stack([m.predict(x) for m in self.models]), axis=1)   # remove crossing
        qs = np.asarray(self.QS)
        # extend to u=0 and u=1 by linear extrapolation of the outer segments
        lo = Q[:, 0] - (Q[:, 1] - Q[:, 0]) * (qs[0] / (qs[1] - qs[0]))
        hi = Q[:, -1] + (Q[:, -1] - Q[:, -2]) * ((1 - qs[-1]) / (qs[-1] - qs[-2]))
        knots = np.concatenate([[0.0], qs, [1.0]])
        Qe = np.column_stack([lo, Q, hi])
        u = (np.arange(n_samples) + 0.5) / n_samples                 # evenly spaced quantile levels
        seg = np.clip(np.searchsorted(knots, u, side="right") - 1, 0, len(knots) - 2)
        frac = (u - knots[seg]) / (knots[seg + 1] - knots[seg])
        return (Qe[:, seg] * (1 - frac) + Qe[:, seg + 1] * frac).astype(np.float32)
