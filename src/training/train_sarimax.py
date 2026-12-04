"""Day 8: SARIMAX (statistical model family) with rolling forecasts.

Model per metric: SARIMA(1,0,1)(0,1,1,24).
- Seasonal difference with period 24 = "start from the same hour yesterday".
- The AR/MA parts learn short-term corrections.
Parameters are estimated ONCE on the last FIT_DAYS of training data. The model
is never re-fitted afterwards; we only feed it new observations hour by hour
("extend"), so it never sees the future. A 24-hours-ahead forecast is made
every STEP_HOURS hours.

Run:  python -m src.training.train_sarimax
Needs: python -m src.training.train_classical must be run first.
"""
import argparse
import time
import warnings

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.training.data import load_training_data, time_split
from src.training.scoring import (
    clip_predictions, load_predictions, save_predictions, score_all, write_results,
)

ORDER = (1, 0, 1)
SEASONAL_ORDER = (0, 1, 1, 24)
HOUR = pd.Timedelta(hours=1)
SERIES = ["temp", "humidity", "wind_speed", "precip", "uv_index", "aqi", "wind_dir_sin", "wind_dir_cos"]


def rolling_forecast(series, fit_end, origins, fit_days):
    """Fit once, then roll forward and return the 24h-ahead forecast at each origin."""
    s = series.asfreq("h").interpolate(limit_direction="both")
    fit_data = s.loc[fit_end - pd.Timedelta(days=fit_days) + HOUR: fit_end]

    model = SARIMAX(fit_data, order=ORDER, seasonal_order=SEASONAL_ORDER,
                    enforce_stationarity=False, enforce_invertibility=False)
    result = model.fit(disp=False, maxiter=100)

    last = fit_data.index[-1]
    forecasts = {}
    for origin in origins:
        new = s.loc[last + HOUR: origin]
        if len(new):
            result = result.extend(new)  # update the state with real data, no re-fit
            last = origin
        forecasts[origin] = float(result.forecast(24).iloc[-1])  # value at t+24h
    return pd.Series(forecasts)


def main(offline=False, step_hours=3, fit_days=60):
    warnings.filterwarnings("ignore")
    data = load_training_data(offline)
    train, val = time_split(data)
    origins = val.index[val.index.hour % step_hours == 0]
    fit_end = train.index.max()
    print(f"[INFO] {len(origins)} forecast origins (every {step_hours}h), "
          f"parameters fitted on the last {fit_days} training days")

    forecasts = {}
    for name in SERIES:
        started = time.time()
        try:
            forecasts[name] = rolling_forecast(data[name], fit_end, origins, fit_days)
            print(f"[OK] {name}: done in {time.time() - started:.0f}s")
        except Exception as error:
            print(f"[WARNING] SARIMAX failed for {name}: {error}")

    pred = clip_predictions(pd.DataFrame(forecasts, index=origins))
    save_predictions("sarimax", pred)

    results = {}
    for name in ("naive", "ridge", "random_forest"):
        results[name] = score_all(val, load_predictions(name).reindex(origins))
    results["sarimax"] = score_all(val, pred)

    info = (f"Compared on {len(origins)} forecast origins (every {step_hours} hours) in the validation period "
            f"{val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}.")
    extra = ["", "SARIMAX has no rain probability. Rain probability comes from the classifiers."]
    write_results(results, "docs/model_comparison.md", "Model comparison: naive vs Ridge vs Random Forest vs SARIMAX",
                  info, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    parser.add_argument("--step-hours", type=int, default=3)
    parser.add_argument("--fit-days", type=int, default=60)
    args = parser.parse_args()
    main(args.offline, args.step_hours, args.fit_days)