# Calibrated arrival-delay distributions with a mixture density network

Core method (`mdn.py`, written from scratch in PyTorch): an MLP that outputs a mixture of K Gaussians
over z = asinh(delay/10) for each flight. Baselines (`baselines.py`, scikit-learn): empirical
distribution, random forest + KDE, quantile gradient boosting.

## Data you need

**Required: BTS "Reporting Carrier On-Time Performance (1987-present)"** from the Bureau of Transportation
Statistics (transtats.bts.gov, Tables -> download). Two ways to get it:

1. Monthly pre-zipped files named like `On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_1.zip`
   (all columns; `data_prep.py` reads the .zip files directly).
2. The field-selection download form: tick FlightDate, Reporting_Airline, Tail_Number, Origin, Dest,
   CRSDepTime, CRSArrTime, CRSElapsedTime, ArrDelay, Cancelled, Diverted, Distance (+ optional extras).

Start with 6 months of a normal year (avoid 2020-2021), then extend to 12. Check which months are posted.
A full year is ~6-7 million rows, so keep to the busiest airports (`--top-airports`) if memory is tight.

## Run order

```bash
pip install -r requirements.txt

# 0. smoke test on fake data (do NOT report these numbers)
python make_synthetic_bts.py
python data_prep.py --input data/synthetic_bts.csv --out cache/flights.pkl --top-airports 12
python mdn.py --selftest                       # needs torch; checks loss + calibration on a toy problem

# 1. real data
python data_prep.py --input "data/On_Time_*.zip" --out cache/flights.pkl --top-airports 30

# 2. experiments (horizons = minutes before scheduled departure)
python run_experiments.py --horizons 1440,60 --K 3 --connection
python run_experiments.py --horizons 60 --k-sweep 1,2,3,5 --ablations inbound,slack,time,route

# 3. trip planner (the booking-side application)
python train_planner_model.py                 # trains + saves the day-ahead MDN (or --model gbm without PyTorch)
python trip_planner.py                        # asks for from / to / dates / deadline / layover, ranks flights
python trip_planner.py --from BOS --to ORD --date 2026-12-20 --return-date 2026-12-27 --deadline 18:00
python planner_backtest.py                    # are the planner's top picks really more reliable? (test days only)
```

The planner ranks flights by predicted delay risk (by P(arriving after your deadline) if you give one, else
P(>15 min late)), shows the chance of missing each connection, and prints general travel information
(ID, liquids, seasonal weather). Options are the flights that ran on the same weekday in the last 4 weeks of data:
it is not a live timetable and shows no fares. The travel information is fixed text, not part of the model.

Outputs go to `results/`: tables (`results_h*.csv`), PIT and coverage plots, and the connection-risk study.

## What each file does

| file | role |
|---|---|
| `data_prep.py` | loads BTS, links each flight to its aircraft's previous flight, builds features, time-ordered split |
| `mdn.py` | the MDN: network, mixture loss, training loop, sampling |
| `baselines.py` | empirical, random forest + KDE, quantile GBM |
| `metrics.py` | CRPS, pinball, interval coverage/width, Brier, F1, PIT |
| `run_experiments.py` | fits and compares everything; K sweep and feature ablations |
| `weather.py` | optional weather features (time-zone handling, as-of join, causal/oracle modes) |
| `train_planner_model.py` | trains and saves the model + feature encoder the planner uses |
| `trip_planner.py` | interactive trip search: ranks direct and one-stop options by predicted delay risk |
| `planner_backtest.py` | replays the planner on past test days and compares its picks with simple rules |
| `travel_info.py` | general travel information shown by the planner (display only) |
| `connection_study.py` | simulated connections: do predicted miss probabilities match observed rates? |

## Assumptions to state in the report

* Cancelled and diverted flights are excluded; delays are clipped to [-60, 720] minutes.
* The inbound aircraft's delay is used only if that aircraft had landed `horizon` minutes before departure.
* Connections are simulated from real flights (no itineraries in BTS); MCT is a constant 30 min and the
  second flight is assumed on time, so observed miss rates are an upper bound.
* Splits are by date (70/10/20), never random.
* Weather precipitation (`p01i`) is accumulation since the station's hourly reset, not a clean hourly total.
* Planner: options come from the last 4 weeks of data on the same weekday; legs of a connection are treated as
  independent; a missed connection counts as arriving late; the planner forecasts without weather or the
  inbound aircraft's delay, since neither is known when booking.
* Weather for airports outside the downloaded set gets a neutral default plus a missing flag.