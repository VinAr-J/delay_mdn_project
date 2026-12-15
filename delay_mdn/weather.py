"""Weather features from airport ASOS/METAR observations (downloaded with fetch_weather.py).

Two modes
---------
causal : weather observed at the forecast ISSUE time (scheduled departure - horizon), at the origin
         and the destination. This is information a real forecaster would have. At a day-ahead
         horizon it is mostly stale; at short horizons it is informative.
oracle : weather observed at the scheduled departure (origin) and scheduled arrival (destination).
         This equals a PERFECT weather forecast, so it is an upper bound, not a realistic forecast.
         Report it separately and label it as such.

Time handling
-------------
BTS times are local to each airport; weather is requested in UTC. Origin-local scheduled departure
is converted to UTC with the airport's IANA time zone (daylight saving handled); the scheduled
arrival instant is departure + scheduled elapsed time, so the destination's time zone is not needed.
Observations are matched with an as-of (backward) join: the latest observation at or before the
target time, no older than `tolerance_min` minutes. No match -> neutral default value + a missing flag.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

# Busiest US airports -> IANA time zone. Add rows for any airport you use that is missing.
AIRPORT_TZ = {
    "ATL": "America/New_York", "BOS": "America/New_York", "BWI": "America/New_York",
    "CLE": "America/New_York", "CLT": "America/New_York", "CMH": "America/New_York",
    "CVG": "America/New_York", "DCA": "America/New_York", "DTW": "America/Detroit",
    "EWR": "America/New_York", "FLL": "America/New_York", "IAD": "America/New_York",
    "IND": "America/Indiana/Indianapolis", "JAX": "America/New_York", "JFK": "America/New_York",
    "LGA": "America/New_York", "MCO": "America/New_York", "MIA": "America/New_York",
    "PHL": "America/New_York", "PIT": "America/New_York", "RDU": "America/New_York",
    "RSW": "America/New_York", "TPA": "America/New_York",
    "AUS": "America/Chicago", "BNA": "America/Chicago", "DAL": "America/Chicago",
    "DFW": "America/Chicago", "HOU": "America/Chicago", "IAH": "America/Chicago",
    "MCI": "America/Chicago", "MDW": "America/Chicago", "MSP": "America/Chicago",
    "MSY": "America/Chicago", "ORD": "America/Chicago", "SAT": "America/Chicago",
    "STL": "America/Chicago",
    "DEN": "America/Denver", "SLC": "America/Denver", "PHX": "America/Phoenix",
    "LAS": "America/Los_Angeles", "LAX": "America/Los_Angeles", "OAK": "America/Los_Angeles",
    "PDX": "America/Los_Angeles", "SAN": "America/Los_Angeles", "SEA": "America/Los_Angeles",
    "SFO": "America/Los_Angeles", "SJC": "America/Los_Angeles", "SMF": "America/Los_Angeles",
    "SNA": "America/Los_Angeles",
    "ANC": "America/Anchorage", "HNL": "Pacific/Honolulu", "OGG": "Pacific/Honolulu",
}

SIDES = ("o", "d")
BASE_FEATURES = ("vsby", "wind", "gust", "temp", "precip", "ceil", "wxmiss")
WEATHER_COLS = [f"{s}_{f}" for s in SIDES for f in BASE_FEATURES]
DEFAULTS = {"vsby": 10.0, "wind": 5.0, "gust": 0.0, "temp": 60.0, "precip": 0.0, "ceiling": 12000.0}


def load_weather(directory: str) -> pd.DataFrame:
    frames = []
    for p in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        df = pd.read_csv(p, comment="#", na_values=["M", ""], low_memory=False)
        if df.empty or "valid" not in df.columns:
            continue
        df["valid"] = pd.to_datetime(df["valid"], utc=True).dt.tz_localize(None)     # naive UTC
        st = df["station"].astype(str).str.strip()
        df["station"] = np.where((st.str.len() == 4) & st.str.startswith("K"), st.str[1:], st)
        if "p01i" in df.columns:
            df["p01i"] = df["p01i"].replace("T", "0.005")                          # 'T' = trace
        for c in ("tmpf", "vsby", "sknt", "gust", "p01i"):
            df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
        layers = []
        for i in (1, 2, 3, 4):
            c, lv = f"skyc{i}", f"skyl{i}"
            if c in df.columns and lv in df.columns:
                layers.append(pd.to_numeric(df[lv], errors="coerce").where(df[c].isin(["BKN", "OVC", "VV"])))
        df["ceiling"] = pd.concat(layers, axis=1).min(axis=1) if layers else np.nan
        frames.append(df[["station", "valid", "vsby", "sknt", "gust", "tmpf", "p01i", "ceiling"]])
    if not frames:
        raise FileNotFoundError(f"no weather CSVs found in {directory}")
    w = pd.concat(frames, ignore_index=True).dropna(subset=["valid"])
    w["station"] = w["station"].astype(str)
    w["valid"] = w["valid"].astype("datetime64[ns]")
    return w.sort_values("valid").reset_index(drop=True)


def to_utc(local_naive: pd.Series, airport: pd.Series) -> pd.Series:
    """Airport-local naive timestamps -> naive UTC (NaT if the airport's time zone is unknown)."""
    out = pd.Series(pd.NaT, index=local_naive.index, dtype="datetime64[ns]")
    for ap, idx in airport.groupby(airport).groups.items():
        tz = AIRPORT_TZ.get(ap)
        if tz is None:
            continue
        t = local_naive.loc[idx].dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
        out.loc[idx] = t.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
    return out


def weather_features(frame: pd.DataFrame, weather: pd.DataFrame, horizon_min: int,
                     mode: str = "causal", tolerance_min: int = 90) -> pd.DataFrame:
    assert mode in ("causal", "oracle")
    n = len(frame)
    dep_utc = to_utc(frame["sched_dep"], frame["origin"])
    if mode == "causal":
        t_o = t_d = dep_utc - pd.to_timedelta(horizon_min, unit="m")
    else:
        t_o, t_d = dep_utc, dep_utc + pd.to_timedelta(frame["elapsed"], unit="m")

    out = {}
    wcols = ["vsby", "sknt", "gust", "tmpf", "p01i", "ceiling"]
    for side, airport, t in (("o", frame["origin"], t_o), ("d", frame["dest"], t_d)):
        left = pd.DataFrame({"t": t.astype("datetime64[ns]").to_numpy(),
                             "station": airport.astype(str).to_numpy(), "row": np.arange(n)})
        left = left.dropna(subset=["t"]).sort_values("t")
        m = pd.merge_asof(left, weather, left_on="t", right_on="valid", by="station",
                          direction="backward", tolerance=pd.Timedelta(minutes=tolerance_min))
        vals = {c: np.full(n, np.nan) for c in wcols}
        rows = m["row"].to_numpy()
        for c in wcols:
            vals[c][rows] = m[c].to_numpy(float)
        matched = np.zeros(n, bool)
        matched[rows] = m["valid"].notna().to_numpy()

        vsby = np.where(np.isnan(vals["vsby"]), DEFAULTS["vsby"], vals["vsby"])
        wind = np.where(np.isnan(vals["sknt"]), DEFAULTS["wind"], vals["sknt"])
        gust = np.where(np.isnan(vals["gust"]), DEFAULTS["gust"], vals["gust"])
        temp = np.where(np.isnan(vals["tmpf"]), DEFAULTS["temp"], vals["tmpf"])
        prec = np.where(np.isnan(vals["p01i"]), DEFAULTS["precip"], vals["p01i"])
        ceil = np.where(np.isnan(vals["ceiling"]), DEFAULTS["ceiling"], vals["ceiling"])
        out[f"{side}_vsby"] = np.log(np.clip(vsby, 0, 10) + 0.1)
        out[f"{side}_wind"] = wind
        out[f"{side}_gust"] = gust
        out[f"{side}_temp"] = temp
        out[f"{side}_precip"] = np.arcsinh(prec / 0.05)
        out[f"{side}_ceil"] = np.log(np.clip(ceil, 100, 12000))
        out[f"{side}_wxmiss"] = (~matched).astype(float)
    return pd.DataFrame(out, index=frame.index)[WEATHER_COLS]