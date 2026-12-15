"""Backtest the trip planner: are its recommendations actually more reliable?

    python planner_backtest.py                     # after train_planner_model.py
    python planner_backtest.py --n-dates 30 --routes-per-date 80

For days in the TEST period (never used for training), and many origin-destination pairs:
  1. Options = the real flights that day: direct flights, plus same-airline one-stop trips with a
     45-240 min layover (the planner's defaults). One-stop detours much longer than the fastest direct
     flight are dropped, as in the planner.
  2. The planner model scores every option using only what was known a day ahead
     (horizon = the planner model's horizon, normally 1440 min), and ranks them exactly like trip_planner.py.
  3. Each option's real outcome is looked up:
       direct:   late if the arrival delay > 15 min
       one-stop: connection missed if leg 1's delay > layover - MCT; late if missed or leg 2 > 15 min late
  4. Strategies for picking ONE option per trip are compared on how often the pick was really late:
       model     the planner's top-ranked option
       history   the option with the best on-time record on the same weekday over the previous 4 weeks
       earliest  the earliest departure
       shortest  the shortest trip
       random    an option picked at random (the average over all options)
       oracle    the best option in hindsight (an upper bound no method can beat)

Outputs (in --out, default results_backtest/):
  backtest_strategies.csv   share of picks late >15 and >60 min, per strategy
  backtest_by_rank.csv      real late rate by the planner's rank position (should rise with rank)
  backtest_calibration.csv  predicted vs real late / missed-connection rates, by bin
  backtest_calibration.png  the same as a plot
Limits: cancelled and diverted flights are not in the data, so they are not counted; a missed connection
counts as late (>15 and >60 min); legs are treated as independent, as in the planner.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from data_prep import encode, make_features
from trip_planner import MISSED, load_planner, timetable


def _test_dates(frame, meta, n_dates):
    if "split_dates" in meta:
        start = pd.Timestamp(meta["split_dates"][1])
    else:                                     # model saved before split dates were stored: same 70/10/20 rule
        d = np.sort(frame["date"].unique())
        start = pd.Timestamp(d[max(int(0.8 * len(d)) - 1, 0)])
    dates = np.sort(frame.loc[frame["date"] > start, "date"].unique())
    if len(dates) == 0:
        raise SystemExit("No test-period dates in the data. Did you retrain after changing the data?")
    take = np.unique(np.linspace(0, len(dates) - 1, min(n_dates, len(dates))).round().astype(int))
    return [pd.Timestamp(dates[i]) for i in take]


def _history(frame, qdate):
    """On-time record per flight on qdate's weekday over the 4 weeks BEFORE qdate (no look-ahead)."""
    past = frame[(frame["date"] < qdate) & (frame["date"] >= qdate - pd.Timedelta(days=28))]
    if past.empty:
        return {}
    tt, _ = timetable(past, qdate, 28, min_weeks=1)
    return {(r.carrier, r.fkey, r.origin, r.dest, r.dep_min): r.n_late / r.n_ops for r in tt.itertuples()}


def _fkey(f):
    fn = f["flight_num"] if "flight_num" in f else pd.Series(np.nan, index=f.index)
    return pd.Series(np.where(fn.notna(), fn.fillna(-1).astype(int).astype(str), "t" + f["dep_min"].astype(str)),
                     index=f.index)


def day_trips(f, S, ods, min_layover, max_layover, mct, any_airline):
    """All direct and one-stop options for the chosen OD pairs on one day, with predicted and real outcomes."""
    y = f["y"].to_numpy(np.float32)
    od_set = set(ods)
    is_od = [(o, d) in od_set for o, d in zip(f["origin"], f["dest"])]
    d = f[is_od]
    trips = pd.DataFrame({"origin": d["origin"].values, "dest": d["dest"].values, "stops": 0,
                          "i1": d.index.values, "i2": -1, "layover": np.nan,
                          "dep": d["sched_dep"].values, "arr": d["sched_arr"].values,
                          "mins": d["elapsed"].values.astype(float)})
    origins = {o for o, _ in ods}
    dests = {x for _, x in ods}
    a = f[f["origin"].isin(origins)].reset_index().rename(columns=lambda c: c + "_1")
    b = f[f["dest"].isin(dests)].reset_index().rename(columns=lambda c: c + "_2")
    keys_l, keys_r = (["dest_1", "carrier_1"], ["origin_2", "carrier_2"]) if not any_airline else (["dest_1"], ["origin_2"])
    p = a.merge(b, left_on=keys_l, right_on=keys_r)
    if not p.empty:
        p = p[[(o, x) in od_set for o, x in zip(p["origin_1"], p["dest_2"])]]
        p = p.assign(layover=(p["sched_dep_2"] - p["sched_arr_1"]).dt.total_seconds() / 60)
        p = p[(p["layover"] >= min_layover) & (p["layover"] <= max_layover)]
        trips = pd.concat([trips, pd.DataFrame({
            "origin": p["origin_1"].values, "dest": p["dest_2"].values, "stops": 1,
            "i1": p["index_1"].values, "i2": p["index_2"].values, "layover": p["layover"].values,
            "dep": p["sched_dep_1"].values, "arr": p["sched_arr_2"].values,
            "mins": (p["elapsed_1"] + p["layover"] + p["elapsed_2"]).values.astype(float)})], ignore_index=True)
    if trips.empty:
        return trips
    # "mins" = real trip time (scheduled flight times + layover). Clock times are local, so arr - dep would
    # include the time-zone difference.

    i1 = trips["i1"].to_numpy()
    i2 = trips["i2"].to_numpy()
    conn = trips["stops"].to_numpy() == 1
    lay = np.nan_to_num(trips["layover"].to_numpy(), nan=0.0) - mct
    S1 = S[i1]
    S2 = S[np.where(conn, i2, i1)]
    miss_s = conn[:, None] & (S1 > lay[:, None])
    final = np.where(conn[:, None], np.where(miss_s, MISSED, S2), S1)
    trips["p15"] = (final > 15).mean(1)
    trips["p60"] = (final > 60).mean(1)
    trips["p_miss"] = np.where(conn, miss_s.mean(1), np.nan)

    y1 = y[i1]
    y2 = y[np.where(conn, i2, i1)]
    miss = conn & (y1 > lay)
    trips["real_miss"] = np.where(conn, miss, np.nan)
    trips["late15"] = np.where(conn, miss | (y2 > 15), y1 > 15).astype(float)
    trips["late60"] = np.where(conn, miss | (y2 > 60), y1 > 60).astype(float)
    return trips


def _filter_and_rank(g):
    fastest = g.loc[g["stops"] == 0, "mins"].min()
    limit = max(1.5 * fastest, fastest + 180) if pd.notna(fastest) else max(1.5 * g["mins"].min(), g["mins"].min() + 180)
    g = g[(g["stops"] == 0) | (g["mins"] <= limit)]
    g = g.assign(_r15=(g["p15"] * 100).round(), _r60=(g["p60"] * 100).round())
    g = g.sort_values(["_r15", "_r60", "stops", "mins"]).drop(columns=["_r15", "_r60"])
    return g.assign(rank=np.arange(1, len(g) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/flights.pkl")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results_backtest")
    ap.add_argument("--n-dates", type=int, default=20)
    ap.add_argument("--routes-per-date", type=int, default=60)
    ap.add_argument("--min-layover", type=int, default=45)
    ap.add_argument("--max-layover", type=int, default=240)
    ap.add_argument("--mct", type=int, default=30)
    ap.add_argument("--any-airline", action="store_true")
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    frame = pd.read_pickle(a.cache)
    model, meta = load_planner(a.models)
    enc = meta["encoder"]
    rng = np.random.default_rng(a.seed)
    dates = _test_dates(frame, meta, a.n_dates)
    print(f"backtest on {len(dates)} test days ({dates[0].date()} .. {dates[-1].date()}), "
          f"{meta['kind'].upper()} model, horizon {meta['horizon']} min")

    picks, ranked_all = [], []
    for qd in dates:
        f = frame[frame["date"] == qd].reset_index(drop=True)
        if f.empty:
            continue
        f = f.assign(fkey=_fkey(f))
        S = np.asarray(model.sample(encode(f, make_features(f, enc["horizon"], enc["drop_groups"]), enc),
                                    a.n_samples, a.seed), dtype=np.float32)
        # OD pairs with at least two direct flights that day: a real choice to make
        counts = f.groupby(["origin", "dest"]).size()
        ods = list(counts[counts >= 2].index)
        if len(ods) > a.routes_per_date:
            ods = [ods[i] for i in rng.choice(len(ods), a.routes_per_date, replace=False)]
        trips = day_trips(f, S, ods, a.min_layover, a.max_layover, a.mct, a.any_airline)
        if trips.empty:
            continue
        hist = _history(frame, qd)
        def hrisk(i):
            r = f.loc[i]
            return hist.get((r["carrier"], r["fkey"], r["origin"], r["dest"], r["dep_min"]), np.nan)
        h1 = np.array([hrisk(i) for i in trips["i1"]])
        h2 = np.array([hrisk(i) if i >= 0 else 0.0 for i in trips["i2"]])
        trips["hist_risk"] = 1 - (1 - h1) * (1 - h2)

        for (o, d), g in trips.groupby(["origin", "dest"]):
            g = _filter_and_rank(g)
            if len(g) < 2:
                continue
            g = g.assign(date=qd)
            ranked_all.append(g)
            row = {"date": qd, "origin": o, "dest": d, "n_options": len(g)}
            choice = {"model": g.iloc[0],
                      "earliest": g.sort_values(["dep", "mins"]).iloc[0],
                      "shortest": g.sort_values(["mins", "dep"]).iloc[0]}
            gh = g.dropna(subset=["hist_risk"])
            choice["history"] = (gh.sort_values(["hist_risk", "stops", "mins"]).iloc[0] if len(gh)
                                 else g.sort_values(["dep"]).iloc[0])            # no record: fall back to earliest
            for name, c in choice.items():
                row[f"{name}_late15"], row[f"{name}_late60"] = c["late15"], c["late60"]
            row["random_late15"], row["random_late60"] = g["late15"].mean(), g["late60"].mean()
            row["oracle_late15"], row["oracle_late60"] = g["late15"].min(), g["late60"].min()
            picks.append(row)
        print(f"  {qd.date()}: {sum(p['date'] == qd for p in picks)} trips")

    if not picks:
        raise SystemExit("No trips with two or more options were found. Try more airports in data_prep.py.")
    os.makedirs(a.out, exist_ok=True)
    P = pd.DataFrame(picks)
    R = pd.concat(ranked_all, ignore_index=True)

    strat = pd.DataFrame([{"strategy": s, "late >15 min": P[f"{s}_late15"].mean(), "late >60 min": P[f"{s}_late60"].mean()}
                          for s in ["model", "history", "earliest", "shortest", "random", "oracle"]])
    strat["trips"] = len(P)
    strat.to_csv(os.path.join(a.out, "backtest_strategies.csv"), index=False)

    byrank = (R[R["rank"] <= 5].groupby("rank")
              .agg(predicted_p15=("p15", "mean"), real_late15=("late15", "mean"), options=("late15", "size"))
              .reset_index())
    byrank.to_csv(os.path.join(a.out, "backtest_by_rank.csv"), index=False)

    bins = [0, .05, .1, .15, .2, .3, .4, .6, 1.0001]
    cal = []
    for what, pcol, rcol, df in [("late >15 min, all options", "p15", "late15", R),
                                 ("missed connection", "p_miss", "real_miss", R[R["stops"] == 1])]:
        if df.empty:
            continue
        b = pd.cut(df[pcol], bins, include_lowest=True)
        t = df.groupby(b, observed=True).agg(predicted=(pcol, "mean"), observed=(rcol, "mean"), n=(rcol, "size")).reset_index()
        t.insert(0, "event", what)
        t["bin"] = t[pcol].astype(str)
        cal.append(t.drop(columns=[pcol]))
        brier = float(((df[pcol] - df[rcol]) ** 2).mean())
        print(f"  Brier score, {what}: {brier:.4f}")
    cal = pd.concat(cal, ignore_index=True)
    cal.to_csv(os.path.join(a.out, "backtest_calibration.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        for ev, t in cal.groupby("event"):
            ax.plot(t["predicted"], t["observed"], "o-", label=ev)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        lim = max(0.05, float(cal[["predicted", "observed"]].max().max()) * 1.1)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
        ax.set_title("Trip planner backtest: calibration"); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "backtest_calibration.png"), dpi=150); plt.close(fig)
    except Exception as e:                                       # plotting is optional
        print(f"  (plot skipped: {e})")

    print(f"\n{len(P):,} trips, {P['n_options'].mean():.1f} options each on average\n")
    print(strat.drop(columns="trips").to_string(index=False, float_format=lambda v: f"{v:.1%}"))
    print("\nReal late rate by the planner's rank (should rise from rank 1 down):")
    print(byrank.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nresults written to {a.out}/")


if __name__ == "__main__":
    main()