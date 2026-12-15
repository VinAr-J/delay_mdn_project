"""Load BTS On-Time Performance CSVs and build the modelling table.

Usage (builds a cached table once):
    python data_prep.py --input "data/*.csv" --out cache/flights.pkl --top-airports 30

Key ideas
---------
* Target y = arrival delay in minutes (actual - scheduled) for flights that operated.
  Cancelled and diverted flights are excluded (stated limitation of the project).
* CRS times in BTS are LOCAL to each airport. To compare an aircraft's previous arrival with
  its next departure we only ever compare times at the SAME airport, so no time-zone table
  is needed. The scheduled arrival (destination-local) is recovered as
      sched_dep_local + CRSElapsedTime + tz_diff,
  where tz_diff is inferred from (CRSArr - CRSDep - CRSElapsed) mod 1 day.
* "Inbound" features link each flight to the previous flight of the same tail number.
  They are only visible to the model if that previous flight had already landed at the
  forecast horizon (e.g. 120 min before scheduled departure). This avoids look-ahead leakage.
* Splits are ordered by date: first 70% of dates train, next 10% validation, last 20% test.
"""
from __future__ import annotations

import argparse
import glob
import os
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from weather import WEATHER_COLS, weather_features

# ---------------------------------------------------------------------------------------
# Column names differ between BTS download styles (FlightDate / FL_DATE, Tail_Number /
# TAIL_NUM, ...). Normalise names (lower-case, alphanumeric only) and map to our names.
# ---------------------------------------------------------------------------------------
ALIASES = {
    "flightdate": "FlightDate", "fldate": "FlightDate",
    "reportingairline": "Carrier", "iatacodereportingairline": "Carrier",
    "opuniquecarrier": "Carrier", "opcarrier": "Carrier", "uniquecarrier": "Carrier",
    "tailnumber": "Tail", "tailnum": "Tail",
    "origin": "Origin", "dest": "Dest",
    "crsdeptime": "CRSDep", "crsarrtime": "CRSArr", "crselapsedtime": "CRSElapsed",
    "arrdelay": "ArrDelay", "cancelled": "Cancelled", "diverted": "Diverted",
    "distance": "Distance",
    "flightnumberreportingairline": "FlightNum", "opcarrierflnum": "FlightNum", "flightnum": "FlightNum",
}
REQUIRED = {"FlightDate", "Carrier", "Tail", "Origin", "Dest", "CRSDep", "CRSArr",
            "CRSElapsed", "ArrDelay", "Cancelled", "Diverted"}

Y_CLIP = (-60.0, 720.0)   # delays outside this range are clipped (documented in the report)


def _norm(c: str) -> str:
    return "".join(ch for ch in c.lower() if ch.isalnum())


def _read_one(path: str) -> pd.DataFrame:
    """Read one BTS file. BTS monthly zips hold the CSV plus a readme.html, which pandas
    cannot read directly ("Multiple files found in ZIP file"), so pick the largest .csv inside."""
    use = lambda c: _norm(c) in ALIASES
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            csvs = [i for i in z.infolist() if i.filename.lower().endswith(".csv")]
            if not csvs:
                raise ValueError(f"no .csv file inside {path}")
            member = max(csvs, key=lambda i: i.file_size)
            with z.open(member) as f:
                return pd.read_csv(f, usecols=use, low_memory=False, encoding="latin-1")
    return pd.read_csv(path, usecols=use, low_memory=False, encoding="latin-1")


def load_bts(patterns) -> pd.DataFrame:
    paths = []
    for p in patterns:
        paths += sorted(glob.glob(p))
    if not paths:
        raise FileNotFoundError(f"no files match {patterns}")
    frames = []
    for p in paths:
        df = _read_one(p)
        ren, seen = {}, set()
        for c in df.columns:
            tgt = ALIASES[_norm(c)]
            if tgt not in seen:           # keep the first column that maps to each target
                ren[c] = tgt
                seen.add(tgt)
        df = df[list(ren)].rename(columns=ren)
        frames.append(df)
        print(f"  loaded {os.path.basename(p)}: {len(df):,} rows")
    df = pd.concat(frames, ignore_index=True)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if "Distance" not in df.columns:
        df["Distance"] = np.nan
    if "FlightNum" not in df.columns:
        df["FlightNum"] = np.nan
    return df


def build_base_frame(df: pd.DataFrame, top_airports: int = 30) -> pd.DataFrame:
    df = df.copy()
    df["Tail"] = df["Tail"].astype("string").str.strip()
    df.loc[df["Tail"].isin(["", "UNKNOWN", "<NA>"]), "Tail"] = pd.NA
    for c in ["CRSDep", "CRSArr", "CRSElapsed", "ArrDelay", "Cancelled", "Diverted", "Distance"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["FlightDate", "Origin", "Dest", "Carrier", "CRSDep", "CRSArr", "CRSElapsed"])
    df = df.reset_index(drop=True)

    date = pd.to_datetime(df["FlightDate"])
    crs_dep = df["CRSDep"].astype("int64")
    crs_arr = df["CRSArr"].astype("int64")
    dep_min = (crs_dep // 100 * 60 + crs_dep % 100) % 1440
    arr_min = (crs_arr // 100 * 60 + crs_arr % 100) % 1440
    elapsed = df["CRSElapsed"].astype("int64")
    tz_diff = ((arr_min - dep_min - elapsed + 720) % 1440) - 720      # minutes, dest minus origin

    sched_dep = date + pd.to_timedelta(dep_min, unit="m")
    sched_arr = sched_dep + pd.to_timedelta(elapsed + tz_diff, unit="m")   # destination-local clock

    cancelled = df["Cancelled"].fillna(0) > 0
    diverted = df["Diverted"].fillna(0) > 0
    operated = (~cancelled) & (~diverted) & df["ArrDelay"].notna()
    arr_delay = df["ArrDelay"].clip(*Y_CLIP)
    actual_arr = (sched_arr + pd.to_timedelta(arr_delay.fillna(0), unit="m")).where(operated)

    airports = pd.Index(sorted(set(df["Origin"]) | set(df["Dest"])))
    out = pd.DataFrame({
        "date": date,
        "tail": df["Tail"],
        "carrier": df["Carrier"].astype(str),
        "flight_num": pd.to_numeric(df["FlightNum"], errors="coerce"),
        "origin": df["Origin"].astype(str),
        "dest": df["Dest"].astype(str),
        "origin_id": airports.get_indexer(df["Origin"]),
        "dest_id": airports.get_indexer(df["Dest"]),
        "dep_min": dep_min,
        "elapsed": elapsed.astype(float),
        "distance": df["Distance"].astype(float),
        "sched_dep": sched_dep,
        "sched_arr": sched_arr,
        "y": arr_delay.astype(float),
        "operated": operated,
        "actual_arr": actual_arr,
    })

    # ---- link each flight to the previous flight of the same tail number ----
    out = out.sort_values(["tail", "sched_dep"], kind="stable").reset_index(drop=True)
    g = out.groupby("tail", sort=False)
    prev_dest = g["dest_id"].shift(1)
    prev_sched_arr = g["sched_arr"].shift(1)
    prev_actual_arr = g["actual_arr"].shift(1)
    prev_y = g["y"].shift(1)
    prev_operated = g["operated"].shift(1).fillna(False).astype(bool)

    gap = (out["sched_dep"] - prev_sched_arr).dt.total_seconds() / 60.0     # scheduled turnaround
    has_prev = (prev_dest == out["origin_id"]) & (gap >= 0) & (gap <= 1440) & out["tail"].notna()
    out["has_prev"] = has_prev.values
    out["slack"] = gap.where(has_prev)
    out["prev_operated"] = (has_prev & prev_operated).values
    out["prev_arr_delay"] = prev_y.where(out["prev_operated"])
    out["prev_actual_arr"] = prev_actual_arr.where(out["prev_operated"])

    # ---- keep operated flights departing from the busiest airports ----
    out = out[out["operated"]].copy()
    top = out["origin_id"].value_counts().head(top_airports).index
    out = out[out["origin_id"].isin(top)].reset_index(drop=True)
    out["tail_code"] = pd.factorize(out["tail"])[0]       # -1 for missing tails
    return out


# ---------------------------------------------------------------------------------------
# Features and datasets
# ---------------------------------------------------------------------------------------
NUM_GROUPS = {
    "time": ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "route": ["distance", "elapsed"],
    "slack": ["has_prev", "slack_min"],
    "inbound": ["inbound_known", "inbound_delay", "inbound_excess"],
    "weather": WEATHER_COLS,       # only present when a weather table is supplied
}


@dataclass
class Dataset:
    cat: np.ndarray          # (N, 3) int64: carrier, origin, dest  (0 = unseen in training)
    num: np.ndarray          # (N, F) float32, standardised with training statistics
    y: np.ndarray            # (N,) float32, minutes
    hour: np.ndarray         # (N,) int64, scheduled departure hour
    meta: pd.DataFrame       # origin_id, dest_id, dep_abs, arr_abs, tail_code, y
    num_names: list

    def subset(self, idx) -> "Dataset":
        return Dataset(self.cat[idx], self.num[idx], self.y[idx], self.hour[idx],
                       self.meta.iloc[idx].reset_index(drop=True), self.num_names)

    def __len__(self):
        return len(self.y)


def _features(fr: pd.DataFrame, horizon_min: int, weather=None, weather_mode: str = "causal") -> pd.DataFrame:
    f = pd.DataFrame(index=fr.index)
    dep_min = fr["dep_min"].to_numpy(float)
    dow = fr["date"].dt.dayofweek.to_numpy(float)
    month = fr["date"].dt.month.to_numpy(float)
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * dep_min / 1440), np.cos(2 * np.pi * dep_min / 1440)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)
    dist = fr["distance"].fillna(fr["distance"].median()).fillna(0.0)
    f["distance"] = np.log1p(dist)
    f["elapsed"] = fr["elapsed"]

    has_prev = fr["has_prev"].to_numpy(bool)
    slack = fr["slack"].fillna(0).to_numpy(float)
    f["has_prev"] = has_prev.astype(float)
    f["slack_min"] = np.where(has_prev, np.log1p(np.clip(slack, 0, 600)), 0.0)

    # Inbound information is visible only if the previous flight landed before the cutoff.
    cutoff = fr["sched_dep"] - pd.to_timedelta(horizon_min, unit="m")
    known = (fr["prev_operated"] & (fr["prev_actual_arr"] <= cutoff)).to_numpy(bool)
    pd_ = fr["prev_arr_delay"].fillna(0).clip(*Y_CLIP).to_numpy(float)
    excess = np.maximum(0.0, pd_ - np.maximum(slack - 30.0, 0.0))     # delay not absorbed by turnaround
    f["inbound_known"] = known.astype(float)
    f["inbound_delay"] = np.where(known, np.arcsinh(pd_ / 10.0), 0.0)
    f["inbound_excess"] = np.where(known, np.arcsinh(excess / 10.0), 0.0)
    if weather is not None:
        f = pd.concat([f, weather_features(fr, weather, horizon_min, weather_mode)], axis=1)
    return f


def _vocab(values: pd.Series) -> dict:
    return {v: i + 1 for i, v in enumerate(sorted(values.unique()))}


def make_features(frame: pd.DataFrame, horizon_min: int, drop_groups=(), weather=None,
                  weather_mode: str = "causal") -> pd.DataFrame:
    feats = _features(frame, horizon_min, weather, weather_mode)
    drop = [c for g in drop_groups for c in NUM_GROUPS[g]]
    return feats.drop(columns=drop, errors="ignore")


def fit_encoder(frame: pd.DataFrame, feats: pd.DataFrame, horizon_min: int, drop_groups=()) -> dict:
    """Everything needed to encode NEW flights exactly like the training data (saved with the model)."""
    mu = feats.mean()
    sd = feats.std().replace(0, 1.0).fillna(1.0)
    voc = [_vocab(frame[c]) for c in ("carrier", "origin", "dest")]
    return {"mu": mu, "sd": sd, "voc": voc, "columns": list(feats.columns),
            "cat_cards": [len(v) + 1 for v in voc], "horizon": horizon_min, "drop_groups": tuple(drop_groups)}


def encode(frame: pd.DataFrame, feats: pd.DataFrame, enc: dict) -> Dataset:
    feats = feats.reindex(columns=enc["columns"])
    num = ((feats - enc["mu"]) / enc["sd"]).fillna(0.0).clip(-8, 8).to_numpy(np.float32)
    cat = np.column_stack([frame[c].map(v).fillna(0).astype("int64").to_numpy()
                           for c, v in zip(("carrier", "origin", "dest"), enc["voc"])])
    y = frame["y"].fillna(0).to_numpy(np.float32) if "y" in frame else np.zeros(len(frame), np.float32)
    meta = pd.DataFrame({
        "origin_id": frame["origin_id"].to_numpy(),
        "dest_id": frame["dest_id"].to_numpy(),
        "dep_abs": frame["sched_dep"].to_numpy().astype("datetime64[m]").astype("int64"),
        "arr_abs": frame["sched_arr"].to_numpy().astype("datetime64[m]").astype("int64"),
        "tail_code": frame["tail_code"].to_numpy() if "tail_code" in frame else np.full(len(frame), -1),
        "y": y,
    })
    hour = (frame["dep_min"].to_numpy() // 60).astype("int64")
    return Dataset(cat, num, y, hour, meta, list(feats.columns))


def build_datasets(frame: pd.DataFrame, horizon_min: int, drop_groups=(),
                   train_frac: float = 0.7, val_frac: float = 0.1,
                   weather=None, weather_mode: str = "causal") -> dict:
    feats = make_features(frame, horizon_min, drop_groups, weather, weather_mode)

    dates = np.sort(frame["date"].unique())
    d_tr = pd.Timestamp(dates[max(int(train_frac * len(dates)) - 1, 0)])
    d_va = pd.Timestamp(dates[max(int((train_frac + val_frac) * len(dates)) - 1, 0)])
    m_tr = (frame["date"] <= d_tr).to_numpy()
    m_va = ((frame["date"] > d_tr) & (frame["date"] <= d_va)).to_numpy()
    m_te = (frame["date"] > d_va).to_numpy()

    enc = fit_encoder(frame[m_tr], feats[m_tr], horizon_min, drop_groups)   # training statistics only
    full = encode(frame, feats, enc)
    return {"train": full.subset(np.flatnonzero(m_tr)), "val": full.subset(np.flatnonzero(m_va)),
            "test": full.subset(np.flatnonzero(m_te)), "cat_cards": enc["cat_cards"],
            "split_dates": (d_tr, d_va), "encoder": enc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="CSV or zip files / glob patterns")
    ap.add_argument("--out", default="cache/flights.pkl")
    ap.add_argument("--top-airports", type=int, default=30)
    a = ap.parse_args()

    df = load_bts(a.input)
    print(f"total raw rows: {len(df):,}")
    frame = build_base_frame(df, a.top_airports)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    frame.to_pickle(a.out)
    print(f"kept {len(frame):,} operated flights from the top {a.top_airports} origin airports")
    print(f"flights with a usable previous leg: {frame['has_prev'].mean():.1%}")
    print(f"delay (min): mean {frame['y'].mean():.1f}, median {frame['y'].median():.1f}, "
          f"P(>15) {np.mean(frame['y'] > 15):.1%}, P(>60) {np.mean(frame['y'] > 60):.1%}")
    print(f"date range: {frame['date'].min().date()} .. {frame['date'].max().date()}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()