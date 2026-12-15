"""Train the model the trip planner uses, and save it with everything needed to score new flights.

    python train_planner_model.py                       # MDN (needs PyTorch), day-ahead horizon
    python train_planner_model.py --model gbm           # quantile gradient boosting instead (no PyTorch)

The planner answers questions about flights days or weeks ahead, when the inbound aircraft's delay
and the weather on the day are unknown, so the default horizon is 1440 minutes (one day ahead).
Weather features are not used here: no observed weather exists for a future trip.

Saves to --out (default models/):  planner_meta.pkl  and  planner_mdn.pt  or  planner_model.pkl
"""
from __future__ import annotations

import argparse
import os
import pickle

import pandas as pd

from data_prep import build_datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/flights.pkl")
    ap.add_argument("--out", default="models")
    ap.add_argument("--model", default="mdn", choices=["mdn", "gbm", "rf"])
    ap.add_argument("--horizon", type=int, default=1440)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    frame = pd.read_pickle(a.cache)
    ds = build_datasets(frame, a.horizon)
    print(f"train {len(ds['train']):,} | val {len(ds['val']):,} flights, horizon {a.horizon} min")
    os.makedirs(a.out, exist_ok=True)
    meta = {"kind": a.model, "encoder": ds["encoder"], "horizon": a.horizon,
            "data_range": (str(frame["date"].min().date()), str(frame["date"].max().date())),
            "split_dates": tuple(str(d.date()) for d in ds["split_dates"])}     # test period = after split_dates[1]

    if a.model == "mdn":
        from mdn import fit_mdn, save_mdn
        pred = fit_mdn(ds["train"], ds["val"], ds["cat_cards"], K=a.K, epochs=a.epochs, seed=a.seed)
        save_mdn(pred, os.path.join(a.out, "planner_mdn.pt"))
    else:
        from baselines import RFKDE, QuantileGBM
        model = (QuantileGBM(seed=a.seed) if a.model == "gbm" else RFKDE(seed=a.seed)).fit(ds["train"], ds["val"])
        with open(os.path.join(a.out, "planner_model.pkl"), "wb") as f:
            pickle.dump(model, f)

    with open(os.path.join(a.out, "planner_meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print(f"saved the {a.model} planner model to {a.out}/")


if __name__ == "__main__":
    main()