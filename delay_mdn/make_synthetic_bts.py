"""Generate a small SYNTHETIC dataset with BTS-style columns.

Purpose: let you run the whole pipeline end to end before downloading the real
data. The delays are made up (propagation along an aircraft's chain of flights,
heavy tails, airport/carrier effects). Do NOT report results from this data.
"""
import argparse
import os

import numpy as np
import pandas as pd


def hhmm(m):
    m = int(m) % 1440
    return (m // 60) * 100 + m % 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_bts.csv")
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--tails", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    airports = ["ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "SFO", "SEA", "MIA", "BOS", "PHX", "LAS"]
    tz = {"ATL": -5, "ORD": -6, "DFW": -6, "DEN": -7, "LAX": -8, "JFK": -5,
          "SFO": -8, "SEA": -8, "MIA": -5, "BOS": -5, "PHX": -7, "LAS": -8}
    carriers = ["AA", "DL", "UA", "WN", "B6"]
    n_ap = len(airports)

    dist = rng.integers(250, 2600, size=(n_ap, n_ap))
    dist = (dist + dist.T) // 2
    ap_eff = rng.normal(0, 3, n_ap)
    car_eff = rng.normal(0, 2, len(carriers))
    tail_car = rng.integers(0, len(carriers), a.tails)
    start = pd.Timestamp("2023-01-01")

    rows = []
    flight_no = 1
    for day in range(a.days):
        date = start + pd.Timedelta(days=day)
        season = 3.0 if date.month in (6, 7, 12) else 0.0
        for t in range(a.tails):
            n_legs = int(rng.integers(3, 7))
            cur = int(rng.integers(0, n_ap))
            dep_clock = int(rng.integers(5 * 60, 9 * 60))   # local minutes from midnight of `date`
            prev_arr_delay, prev_slack, prev_cancel = 0.0, 999, False
            for leg in range(n_legs):
                dst = int(rng.integers(0, n_ap - 1))
                dst += dst >= cur
                d = int(dist[cur, dst])
                block = int(30 + d / 8.0 + rng.integers(-5, 6))
                if dep_clock >= 24 * 60 + 120:
                    break
                tzd = (tz[airports[dst]] - tz[airports[cur]]) * 60
                arr_clock = dep_clock + block + tzd
                hour = (dep_clock % 1440) / 60.0
                evening = 1.0 + 0.9 * (hour > 16)

                cancelled = rng.random() < 0.02
                diverted = (not cancelled) and rng.random() < 0.003
                base = rng.normal(-6, 9) if rng.random() < 0.75 else float(np.exp(rng.normal(3.4, 0.8)))
                base = base * evening + ap_eff[cur] + car_eff[tail_car[t]] + season
                prop = 0.9 * max(0.0, prev_arr_delay - max(prev_slack - 40, 0)) if (leg > 0 and not prev_cancel) else 0.0
                arr_delay = int(round(base + prop))

                rows.append({
                    "FlightDate": (date + pd.Timedelta(days=dep_clock // 1440)).strftime("%Y-%m-%d"),
                    "Reporting_Airline": carriers[tail_car[t]],
                    "Tail_Number": f"N{t:04d}",
                    "Flight_Number_Reporting_Airline": flight_no,
                    "Origin": airports[cur],
                    "Dest": airports[dst],
                    "CRSDepTime": hhmm(dep_clock),
                    "CRSArrTime": hhmm(arr_clock),
                    "CRSElapsedTime": block,
                    "ArrDelay": np.nan if (cancelled or diverted) else arr_delay,
                    "Cancelled": float(cancelled),
                    "Diverted": float(diverted),
                    "Distance": d,
                })
                flight_no += 1
                turn = int(rng.integers(45, 121))
                dep_clock = dep_clock + block + turn          # same-aircraft next departure (scheduled)
                # NOTE: dep_clock is kept in the *origin-local* clock of the current airport;
                # shifting by tzd converts it to the next airport's local clock.
                dep_clock += tzd
                prev_slack, prev_cancel = turn, bool(cancelled or diverted)
                prev_arr_delay = 0.0 if (cancelled or diverted) else float(arr_delay)
                cur = dst

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} synthetic flights to {a.out}")


if __name__ == "__main__":
    main()
