"""Passenger-side case study: connection-miss risk.

BTS has no passenger itineraries, so connections are SIMULATED from real flights: for an
arriving flight A (X -> Y) we pair it with flights B (Y -> Z) of a different aircraft that
depart Y between `min_layover` and `max_layover` minutes after A's scheduled arrival.

    layover L      = scheduled departure of B - scheduled arrival of A
    connection missed  <=>  arrival delay of A  >  L - MCT        (MCT = minimum connection time)
    predicted risk  p  = P(delay_A > L - MCT)   from each model's predictive distribution

Assumptions (state them in the report):
  * MCT is a single constant (default 30 min); real MCTs vary by airport and terminal.
  * B is assumed to leave on schedule. In reality B's own delay can save a tight connection,
    so observed miss rates here are an upper bound on real missed connections.

The question answered: is each model's predicted miss probability *calibrated*, i.e. when a
model says "20% risk", do about 20% of such connections actually fail?
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

BINS = [0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0001]


def build_pairs(meta: pd.DataFrame, n_a=50000, k_pairs=3, min_layover=45, max_layover=240, seed=0):
    rng = np.random.default_rng(seed)
    n = len(meta)
    a_idx = np.sort(rng.choice(n, min(n, n_a), replace=False))

    origin = meta["origin_id"].to_numpy(np.int64)
    dep = meta["dep_abs"].to_numpy(np.int64)
    tail = meta["tail_code"].to_numpy(np.int64)
    BIG = np.int64(1) << 34
    key = origin * BIG + dep
    order = np.argsort(key, kind="stable")
    skey = key[order]

    a_dest = meta["dest_id"].to_numpy(np.int64)[a_idx]
    a_arr = meta["arr_abs"].to_numpy(np.int64)[a_idx]
    lo = np.searchsorted(skey, a_dest * BIG + a_arr + min_layover, side="left")
    hi = np.searchsorted(skey, a_dest * BIG + a_arr + max_layover, side="right")
    cnt = hi - lo

    pa, pb = [], []
    for _ in range(k_pairs):
        pick = lo + np.floor(rng.random(len(a_idx)) * np.maximum(cnt, 1)).astype(np.int64)
        ok = cnt > 0
        b = order[np.clip(pick, 0, n - 1)]
        ok &= (tail[b] != tail[a_idx]) | (tail[a_idx] < 0)
        pa.append(np.flatnonzero(ok))
        pb.append(b[ok])
    a_pos = np.concatenate(pa)                       # positions within a_idx
    b_idx = np.concatenate(pb)
    layover = dep[b_idx] - a_arr[a_pos]
    return a_idx, a_pos, layover


def _calibration(p, miss):
    bins = np.digitize(p, BINS[1:-1])
    rows = []
    for b in range(len(BINS) - 1):
        m = bins == b
        if m.sum() == 0:
            continue
        rows.append({"bin": f"{BINS[b]:.3f}-{min(BINS[b + 1], 1.0):.3f}", "n": int(m.sum()),
                     "mean_predicted": float(p[m].mean()), "observed_miss_rate": float(miss[m].mean())})
    tab = pd.DataFrame(rows)
    ece = float((tab["n"] * (tab["mean_predicted"] - tab["observed_miss_rate"]).abs()).sum() / tab["n"].sum())
    return tab, ece


def run(test_ds, models: dict, out_dir="results", horizon=None, n_samples=200, mct=30,
        min_layover=45, max_layover=240, n_a=50000, k_pairs=3, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    a_idx, a_pos, layover = build_pairs(test_ds.meta, n_a, k_pairs, min_layover, max_layover, seed)
    if len(a_pos) == 0:
        print("  connection study: no pairs found (need aircraft-chain data and same-day connections)")
        return None
    y_a = test_ds.y[a_idx][a_pos]
    thr = layover - mct
    miss = (y_a > thr).astype(float)
    print(f"  connection study: {len(a_pos):,} simulated connections, observed miss rate {miss.mean():.3%} "
          f"(MCT={mct} min, layover {min_layover}-{max_layover} min)")

    a_ds = test_ds.subset(a_idx)
    rows, tables = [], {}
    for name, model in models.items():
        s = model.sample(a_ds, n_samples, seed)
        p = np.empty(len(a_pos), dtype=np.float64)
        for i in range(0, len(a_pos), 50000):                      # chunk to limit memory
            sl = slice(i, i + 50000)
            p[sl] = (s[a_pos[sl]] > thr[sl, None]).mean(axis=1)
        tab, ece = _calibration(p, miss)
        brier = float(np.mean((p - miss) ** 2))
        pc = np.clip(p, 1e-3, 1 - 1e-3)
        logloss = float(-np.mean(miss * np.log(pc) + (1 - miss) * np.log(1 - pc)))
        rows.append({"model": name, "brier": brier, "log_loss": logloss, "ece": ece,
                     "mean_predicted_risk": float(p.mean()), "observed_miss_rate": float(miss.mean()),
                     "n_connections": len(a_pos)})
        tables[name] = tab
    summary = pd.DataFrame(rows)
    tag = f"_h{horizon}" if horizon is not None else ""
    summary.to_csv(os.path.join(out_dir, f"connection_summary{tag}.csv"), index=False)
    pd.concat([t.assign(model=n) for n, t in tables.items()]).to_csv(
        os.path.join(out_dir, f"connection_calibration{tag}.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for name, tab in tables.items():
        ax.plot(tab["mean_predicted"], tab["observed_miss_rate"], marker="o", label=name)
    ax.set_xscale("symlog", linthresh=0.01); ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("predicted miss probability"); ax.set_ylabel("observed miss rate")
    ax.set_title(f"Connection-miss calibration (horizon {horizon} min)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"connection_calibration{tag}.png"), dpi=150)
    plt.close(fig)
    print(summary.round(4).to_string(index=False))
    return summary
