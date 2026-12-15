"""Run the full comparison for one or more forecast horizons.

    python run_experiments.py --cache cache/flights.pkl --horizons 1440,60 --connection

Outputs (in --out): results_h{H}.csv, pit_h{H}.png, coverage_h{H}.png, and (with --connection)
connection_summary_h{H}.csv / connection_calibration_h{H}.{csv,png}.

Horizon H = minutes before scheduled departure at which the forecast is issued. The inbound
aircraft's arrival delay is only used if that aircraft had already landed H minutes before departure.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from baselines import EmpiricalBaseline, QuantileGBM, RFKDE
from data_prep import build_datasets
from metrics import LEVELS, evaluate


def _plots(accs: dict, out_dir: str, H: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(accs)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.8), sharey=True, squeeze=False)
    for ax, nm in zip(axes[0], names):
        h = accs[nm].pit / accs[nm].pit.sum()
        ax.bar(np.arange(len(h)) / len(h) + 0.5 / len(h), h, width=1 / len(h) * 0.9)
        ax.axhline(1 / len(h), color="k", ls="--", lw=1)
        ax.set_title(nm, fontsize=7)
        ax.set_xlabel("PIT")
    axes[0][0].set_ylabel("frequency")
    fig.suptitle(f"PIT histograms, horizon {H} min (flat = calibrated)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"pit_h{H}.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for nm in names:
        s = accs[nm].summary()
        ax.plot(LEVELS, [s[f"cov{int(round(l * 100))}"] for l in LEVELS], marker="o", label=nm)
    ax.set_xlabel("nominal central-interval level"); ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"coverage_h{H}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/flights.pkl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--horizons", default="1440,60", help="comma-separated minutes before departure")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--max-test", type=int, default=100000, help="evaluate on a random subset of the test set")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--k-sweep", default="", help="e.g. 1,2,3,5 : extra MDNs with other component counts")
    ap.add_argument("--ablations", default="", help="e.g. inbound,slack,time,route : MDN without each feature group")
    ap.add_argument("--no-mdn", action="store_true")
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--no-gbm", action="store_true")
    ap.add_argument("--rf-trees", type=int, default=100)
    ap.add_argument("--gbm-iter", type=int, default=200)
    ap.add_argument("--connection", action="store_true", help="run the connection-risk case study")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    frame = pd.read_pickle(a.cache)
    print(f"loaded {len(frame):,} flights ({frame['date'].min().date()} .. {frame['date'].max().date()})")

    for H in [int(h) for h in a.horizons.split(",")]:
        print(f"\n================ horizon {H} min before departure ================")
        ds = build_datasets(frame, H)
        train, val, test = ds["train"], ds["val"], ds["test"]
        print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | "
              f"split dates {ds['split_dates'][0].date()} / {ds['split_dates'][1].date()}")
        rng = np.random.default_rng(a.seed)
        sub = np.sort(rng.choice(len(test), min(len(test), a.max_test), replace=False))
        test_sub = test.subset(sub)

        models = {}
        print("fitting empirical baseline ...")
        models["empirical"] = EmpiricalBaseline().fit(train, val)
        if not a.no_rf:
            print("fitting random forest + KDE ...")
            models["random forest + KDE"] = RFKDE(n_estimators=a.rf_trees, seed=a.seed).fit(train, val)
        if not a.no_gbm:
            print("fitting quantile gradient boosting ...")
            models["quantile GBM"] = QuantileGBM(max_iter=a.gbm_iter, seed=a.seed).fit(train, val)
        if not a.no_mdn:
            from mdn import fit_mdn
            print("training MDN ...")
            models[f"MDN (K={a.K})"] = fit_mdn(train, val, ds["cat_cards"], K=a.K, epochs=a.epochs, seed=a.seed)
            for k in [int(x) for x in a.k_sweep.split(",") if x and int(x) != a.K]:
                models[f"MDN (K={k})"] = fit_mdn(train, val, ds["cat_cards"], K=k, epochs=a.epochs, seed=a.seed)
            for grp in [g for g in a.ablations.split(",") if g]:
                dsa = build_datasets(frame, H, drop_groups=(grp,))
                models[f"MDN (K={a.K}) without {grp}"] = (
                    fit_mdn(dsa["train"], dsa["val"], dsa["cat_cards"], K=a.K, epochs=a.epochs, seed=a.seed,
                            name=f"MDN (K={a.K}) without {grp}"), dsa["test"].subset(sub))

        rows, accs = [], {}
        for name, m in models.items():
            m_test = test_sub
            if isinstance(m, tuple):                 # ablation models carry their own feature set
                m, m_test = m
            acc = evaluate(lambda d, S, sd, m=m: m.sample(d, S, sd), m_test, a.samples, seed=a.seed)
            accs[name] = acc
            rows.append({"horizon_min": H, "model": name, **acc.summary()})
            print(f"  {name:40s} CRPS {rows[-1]['crps']:.3f}  pinball {rows[-1]['pinball']:.3f}  "
                  f"cov90 {rows[-1]['cov90']:.3f}")
        res = pd.DataFrame(rows)
        res.to_csv(os.path.join(a.out, f"results_h{H}.csv"), index=False)
        print("\n" + res.round(3).to_string(index=False))
        _plots(accs, a.out, H)

        if a.connection:
            from connection_study import run as run_connection
            plain = {n: (m[0] if isinstance(m, tuple) else m) for n, m in models.items()
                     if not isinstance(m, tuple)}
            run_connection(test, plain, out_dir=a.out, horizon=H, n_samples=a.samples, seed=a.seed)

    print(f"\nresults written to {a.out}/")


if __name__ == "__main__":
    main()
