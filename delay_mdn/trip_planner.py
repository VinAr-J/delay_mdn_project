"""Trip planner: enter a trip, get flight options ranked by predicted delay risk.

    python trip_planner.py                                   # asks for the trip interactively
    python trip_planner.py --from BOS --to ORD --date 2026-12-20 --return-date 2026-12-27 --deadline 18:00

How it works
------------
1. Flight options. BTS has no future timetable, so the options are the flights that operated on this
   route on the same weekday during the last `--lookback-days` of the data (direct flights, plus one-stop
   trips on the same airline with a layover between --min-layover and --max-layover minutes).
2. Each flight is rebuilt for the requested date and scored by the trained model (train_planner_model.py),
   which returns samples from its predicted arrival-delay distribution.
3. Trip risk:
      direct:    final delay = delay of the flight
      one-stop:  connection missed  <=>  delay of leg 1 > layover - MCT
                 final delay = delay of leg 2 if the connection is made; a missed connection counts as late
   The two legs are treated as independent (a simplification, stated in the report).
4. Ranking: by P(arriving after your deadline) if you give one, otherwise by P(arriving > 15 min late),
   with the 90th-percentile delay and the trip duration as tie-breaks.

No fares, no live data: it ranks typical flights on the route by reliability.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import pickle
import sys

import numpy as np
import pandas as pd

from data_prep import encode, make_features
from travel_info import travel_tips

MISSED = np.float32(1e6)      # final delay assigned to a missed connection


# ---------------------------------------------------------------------------------------
def load_planner(models_dir: str):
    with open(os.path.join(models_dir, "planner_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    if meta["kind"] == "mdn":
        from mdn import load_mdn
        model = load_mdn(os.path.join(models_dir, "planner_mdn.pt"))
    else:
        with open(os.path.join(models_dir, "planner_model.pkl"), "rb") as f:
            model = pickle.load(f)
    return model, meta


def timetable(frame: pd.DataFrame, qdate: pd.Timestamp, lookback_days: int, min_weeks=None) -> tuple[pd.DataFrame, int]:
    """Flights that operated on qdate's weekday in the last lookback_days of data, one row per flight."""
    dmax = frame["date"].max()
    win = frame[(frame["date"] > dmax - pd.Timedelta(days=lookback_days))
                & (frame["date"].dt.day_of_week == qdate.day_of_week)].copy()
    n_days = win["date"].nunique()
    if n_days == 0:
        return win.iloc[0:0], 0
    fn = win["flight_num"] if "flight_num" in win else pd.Series(np.nan, index=win.index)
    win["fkey"] = np.where(fn.notna(), fn.fillna(-1).astype(int).astype(str), "t" + win["dep_min"].astype(str))
    win["late15"] = win["y"] > 15
    win = win.sort_values("date")
    g = win.groupby(["carrier", "fkey", "origin", "dest", "dep_min"], sort=False)
    last = g.tail(1).set_index(["carrier", "fkey", "origin", "dest", "dep_min"])
    stats = g.agg(n_ops=("date", "nunique"), n_late=("late15", "sum"))
    tt = last.join(stats).reset_index()
    need = min_weeks if min_weeks is not None else max(1, int(np.ceil(n_days / 2)))   # default: runs most weeks
    tt = tt[tt["n_ops"] >= need]
    return tt.reset_index(drop=True), n_days


def for_date(tt: pd.DataFrame, qdate: pd.Timestamp) -> pd.DataFrame:
    """Rebuild timetable rows as flights on qdate. The inbound aircraft's delay is unknown in advance."""
    c = tt.copy()
    dur = c["sched_arr"] - c["sched_dep"]
    c["date"] = qdate
    c["sched_dep"] = qdate + pd.to_timedelta(c["dep_min"], unit="m")
    c["sched_arr"] = c["sched_dep"] + dur
    c["prev_operated"] = False
    c["prev_actual_arr"] = pd.NaT
    c["prev_arr_delay"] = np.nan
    c["y"] = np.nan
    c["tail_code"] = -1
    return c


def _fmt_time(ts: pd.Timestamp, qdate: pd.Timestamp) -> str:
    extra = (ts.normalize() - qdate.normalize()).days
    return ts.strftime("%H:%M") + (f" +{extra}d" if extra > 0 else "")


def _label(row) -> str:
    return f"{row['carrier']} {row['fkey']}" if not str(row["fkey"]).startswith("t") else f"{row['carrier']}"


def plan(frame, model, meta, origin, dest, qdate, deadline=None, min_layover=45, max_layover=240, mct=30,
         any_airline=False, lookback_days=28, n_samples=1000, seed=0, top=10, min_weeks=None):
    tt, n_days = timetable(frame, qdate, lookback_days, min_weeks)
    if n_days == 0:
        return None, "no flights in the data for that weekday"
    direct = tt[(tt["origin"] == origin) & (tt["dest"] == dest)]
    leg1 = tt[(tt["origin"] == origin) & (tt["dest"] != dest)]
    leg2 = tt[(tt["dest"] == dest) & (tt["origin"] != origin) & tt["origin"].isin(leg1["dest"])]
    cand = pd.concat([direct, leg1[leg1["dest"].isin(leg2["origin"])], leg2]).drop_duplicates(
        subset=["carrier", "fkey", "origin", "dest", "dep_min"]).reset_index(drop=True)
    if cand.empty:
        return None, f"no direct or one-stop options from {origin} to {dest} in the data"

    flights = for_date(cand, qdate)
    enc = meta["encoder"]
    ds = encode(flights, make_features(flights, enc["horizon"], enc["drop_groups"]), enc)
    S = np.asarray(model.sample(ds, n_samples, seed), dtype=np.float32)      # (n_flights, n_samples) minutes
    idx = {k: i for i, k in enumerate(zip(flights["carrier"], flights["fkey"], flights["origin"],
                                          flights["dest"], flights["dep_min"]))}
    key = lambda r: idx[(r["carrier"], r["fkey"], r["origin"], r["dest"], r["dep_min"])]

    trips = []
    for _, r in flights[(flights["origin"] == origin) & (flights["dest"] == dest)].iterrows():
        trips.append({"flights": _label(r), "stops": 0, "via": "", "dep": r["sched_dep"], "arr": r["sched_arr"],
                      "mins": float(r["elapsed"]),
                      "final": S[key(r)], "p_miss": 0.0, "layover": np.nan,
                      "history": f"late {int(r['n_late'])} of {int(r['n_ops'])}"})
    f1 = flights[(flights["origin"] == origin) & (flights["dest"] != dest)]
    f2 = flights[(flights["dest"] == dest) & (flights["origin"] != origin)]
    pairs = f1.merge(f2, left_on="dest", right_on="origin", suffixes=("_1", "_2"))
    if not any_airline:
        pairs = pairs[pairs["carrier_1"] == pairs["carrier_2"]]
    pairs = pairs.assign(layover=(pairs["sched_dep_2"] - pairs["sched_arr_1"]).dt.total_seconds() / 60)
    pairs = pairs[(pairs["layover"] >= min_layover) & (pairs["layover"] <= max_layover)]
    for _, p in pairs.iterrows():
        r1 = {k[:-2]: v for k, v in p.items() if k.endswith("_1")}
        r2 = {k[:-2]: v for k, v in p.items() if k.endswith("_2")}
        d1, d2 = S[key(r1)], S[key(r2)]
        miss = d1 > (p["layover"] - mct)
        trips.append({"flights": f"{_label(r1)} > {_label(r2)}", "stops": 1, "via": r1["dest"],
                      "dep": r1["sched_dep"], "arr": r2["sched_arr"],
                      "mins": float(r1["elapsed"] + p["layover"] + r2["elapsed"]), "final": np.where(miss, MISSED, d2),
                      "p_miss": float(miss.mean()), "layover": p["layover"],
                      "history": f"late {int(r1['n_late'])}/{int(r1['n_ops'])}, {int(r2['n_late'])}/{int(r2['n_ops'])}"})
    if not trips:
        return None, f"no options from {origin} to {dest} with a {min_layover}-{max_layover} min layover"

    rows = []
    for t in trips:
        fd = t["final"]
        row = {"Flights": t["flights"], "Via": t["via"] or "direct",
               "Depart": _fmt_time(t["dep"], qdate), "Arrive": _fmt_time(t["arr"], qdate),
               "Duration": f"{int(t['mins'] // 60)}h{int(t['mins'] % 60):02d}",     # real time in the air + layover
               "p15": float((fd > 15).mean()), "p60": float((fd > 60).mean()),
               "q90": float(np.quantile(fd, 0.9)), "p_miss": t["p_miss"], "stops": t["stops"],
               "mins": t["mins"], "Past weeks": t["history"]}
        if deadline is not None:
            slack = (qdate + pd.Timedelta(minutes=deadline) - t["arr"]).total_seconds() / 60
            if slack < 0:
                continue                                          # scheduled to land after the deadline
            row["p_deadline"] = float((fd > slack).mean())
        rows.append(row)
    if not rows:
        return None, "every option is scheduled to land after your deadline"
    res = pd.DataFrame(rows)
    # drop one-stop detours: much longer than the fastest direct flight (or than the fastest trip overall)
    fastest_direct = res.loc[res["stops"] == 0, "mins"].min()
    limit = (max(1.5 * fastest_direct, fastest_direct + 180) if pd.notna(fastest_direct)
             else max(1.5 * res["mins"].min(), res["mins"].min() + 180))
    res = res[(res["stops"] == 0) | (res["mins"] <= limit)]
    # risk differences under one percentage point are noise: then prefer fewer stops, then shorter trips
    risk = res["p_deadline"] if deadline is not None else res["p15"]
    res = res.assign(_risk=(risk * 100).round(), _p15=(res["p15"] * 100).round(), _p60=(res["p60"] * 100).round())
    res = res.sort_values(["_risk", "_p15", "_p60", "stops", "mins", "q90"]).drop(
        columns=["_risk", "_p15", "_p60"]).reset_index(drop=True)
    res.index = res.index + 1
    info = {"n_days": n_days, "lookback_from": (frame["date"].max() - pd.Timedelta(days=lookback_days - 1)).date(),
            "lookback_to": frame["date"].max().date(), "n_options": len(res)}
    return res.head(top), info


def show(res: pd.DataFrame, info: dict, origin, dest, qdate, deadline):
    print(f"\n=== {origin} -> {dest}, {qdate:%A %d %B %Y} ===")
    print(f"Options: flights that ran on {qdate:%A}s between {info['lookback_from']} and "
          f"{info['lookback_to']}. Not a live timetable; no fares. Times are local.")
    out = res.copy()
    cols = ["Flights", "Via", "Depart", "Arrive", "Duration"]
    if "p_deadline" in out:
        out[f"Late for {deadline // 60:02d}:{deadline % 60:02d}"] = (out["p_deadline"] * 100).round().astype(int).astype(str) + "%"
        cols.append(f"Late for {deadline // 60:02d}:{deadline % 60:02d}")
    out[">15 min late"] = (out["p15"] * 100).round().astype(int).astype(str) + "%"
    out[">60 min late"] = (out["p60"] * 100).round().astype(int).astype(str) + "%"
    out["90% worst case"] = [("missed conn." if q >= MISSED / 2 else f"+{q:.0f} min" if q >= 0 else f"{q:.0f} min")
                             for q in out["q90"]]
    out["Miss connection"] = [("-" if s == 0 else f"{p:.0%}") for s, p in zip(out["stops"], out["p_miss"])]
    cols += [">15 min late", ">60 min late", "90% worst case", "Miss connection", "Past weeks"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out[cols].to_string())
    best = res.iloc[0]
    crit = "arriving after your deadline" if "p_deadline" in res else "arriving more than 15 minutes late"
    p_best = best["p_deadline"] if "p_deadline" in res else best["p15"]
    msg = (f"\nRecommended: option 1, {best['Flights']} ({best['Via']}), departing {best['Depart']}. "
           f"It has the lowest predicted chance of {crit} ({p_best:.0%})")
    if len(res) > 1:
        p2 = res.iloc[1]["p_deadline"] if "p_deadline" in res else res.iloc[1]["p15"]
        if round(p2 * 100) == round(p_best * 100):
            then = (f"the chance of being >15 min late ({best['p15']:.0%}), then " if "p_deadline" in res else "")
            msg += (f", tied with option 2; option 1 ranks first on {then}the chance of a delay over an hour "
                    f"({best['p60']:.0%}), then fewer stops and a shorter trip")
        else:
            msg += f"; the next best option has {p2:.0%}"
    print(msg + ".")
    print("'Past weeks' = how often each flight actually arrived >15 min late on the same weekday recently.")
    return best


def _ask(prompt, default=None):
    s = input(prompt).strip()
    return s if s else default


def _parse_time(s):
    if not s:
        return None
    h, m = s.replace(".", ":").split(":")
    return int(h) * 60 + int(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="origin")
    ap.add_argument("--to", dest="dest")
    ap.add_argument("--date")
    ap.add_argument("--return-date")
    ap.add_argument("--deadline", help="latest acceptable arrival time, HH:MM (outbound)")
    ap.add_argument("--return-deadline", help="latest acceptable arrival time, HH:MM (return)")
    ap.add_argument("--min-layover", type=int)
    ap.add_argument("--max-layover", type=int, default=240)
    ap.add_argument("--mct", type=int, default=30, help="minimum connection time, minutes")
    ap.add_argument("--any-airline", action="store_true", help="allow connections between different airlines")
    ap.add_argument("--lookback-days", type=int, default=28)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-weeks", type=int, help="keep flights that ran on at least this many of the lookback weekdays (default: most)")
    ap.add_argument("--cache", default="cache/flights.pkl")
    ap.add_argument("--models", default="models")
    a = ap.parse_args()

    if not os.path.exists(os.path.join(a.models, "planner_meta.pkl")):
        sys.exit("No trained planner model found. Run:  python train_planner_model.py")
    frame = pd.read_pickle(a.cache)
    model, meta = load_planner(a.models)
    origins = sorted(frame["origin"].unique())
    dests = sorted(frame["dest"].unique())

    interactive = a.origin is None
    if interactive:
        print("Trip planner: ranks flights by predicted delay risk (no fares, no live data).")
        print(f"Departure airports in the data: {', '.join(origins)}")
    origin = (a.origin or _ask("Where are you flying from? (airport code, e.g. BOS) ") or "").upper()
    dest = (a.dest or _ask("Where are you flying to? (airport code, e.g. ORD) ") or "").upper()
    if origin not in origins:
        sys.exit(f"{origin} is not a departure airport in the data. Choose one of: {', '.join(origins)}")
    if dest not in dests:
        sys.exit(f"{dest} is not a destination in the data.")
    date_s = a.date or _ask("Departure date (YYYY-MM-DD): ")
    ret_s = a.return_date if not interactive else _ask("Return date (YYYY-MM-DD, press Enter to skip): ")
    dl = _parse_time(a.deadline if not interactive else _ask("Latest arrival time that works for you, HH:MM (Enter to skip): "))
    rdl = None
    if ret_s:
        rdl = _parse_time(a.return_deadline if not interactive else
                          _ask("Latest arrival time on the return, HH:MM (Enter to skip): "))
    min_lay = a.min_layover if a.min_layover is not None else int(
        (_ask("Shortest layover you're comfortable with, in minutes (default 45): ", "45")) if interactive else 45)

    legs = [(origin, dest, pd.Timestamp(date_s), dl)]
    if ret_s:
        if pd.Timestamp(ret_s) < pd.Timestamp(date_s):
            sys.exit("The return date is before the departure date.")
        if dest not in origins:
            print(f"\n(Return trip skipped: {dest} is not a departure airport in the data.)")
        else:
            legs.append((dest, origin, pd.Timestamp(ret_s), rdl))

    best_out = None
    for o, d, qd, ddl in legs:
        res, info = plan(frame, model, meta, o, d, qd, deadline=ddl, min_layover=min_lay,
                         max_layover=a.max_layover, mct=a.mct, any_airline=a.any_airline,
                         lookback_days=a.lookback_days, top=a.top, min_weeks=a.min_weeks)
        if res is None:
            print(f"\n=== {o} -> {d}, {qd:%A %d %B %Y} ===\n{info}.")
            continue
        best = show(res, info, o, d, qd, ddl)
        best_out = best_out if best_out is not None else best

    print("\n--- Travel information (general guidance; check official sources) ---")
    for tip in travel_tips(origin, dest, pd.Timestamp(date_s).date(),
                           None if best_out is None else {"stops": best_out["stops"], "p_miss": best_out["p_miss"]}):
        print(f"* {tip}")
    print(f"\nModel: {meta['kind'].upper()}, trained on {meta['data_range'][0]} .. {meta['data_range'][1]}, "
          f"forecasting {meta['horizon'] // 60} h ahead without weather or inbound-aircraft information.")


if __name__ == "__main__":
    main()