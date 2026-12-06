"""Hourly forecast job: latest features -> champion models -> 24h forecast -> Forecast Ledger.

Run:  python -m src.forecast.run_forecast --dry-run     (print only, write nothing)
      python -m src.forecast.run_forecast --bootstrap   (also fill the last 24 origins, run ONCE)
      python -m src.forecast.run_forecast               (normal hourly run)
Options: --offline (use cached features), --local (use local registry folders)
"""
import argparse
from datetime import datetime, timezone

import pandas as pd

from src.forecast.forecast import UNITS, load_champions, make_forecast, naive_values
from src.training.champions import METRICS
from src.training.data import load_features_any, prepare_features
from src.training.registry import get_registry

MAX_AGE_HOURS = 3  # warn if the newest feature row is older than this


def run(local=False, offline=False, dry_run=False, bootstrap=False):
    now = datetime.now(timezone.utc)
    run_id = ("bootstrap-" if bootstrap else "") + now.strftime("%Y%m%d%H%M")

    features = prepare_features(load_features_any(offline))
    newest = features.index.max()
    age = (now - newest) / pd.Timedelta(hours=1)
    print(f"[INFO] Newest feature row: {newest} ({age:.1f} hours old)")
    if age > MAX_AGE_HOURS:
        print(f"[WARNING] Data is {age:.0f} hours old. Is the hourly ingestion running?")

    champions = load_champions(get_registry(local))
    forecast = make_forecast(features, champions, n_origins=24 if bootstrap else 1, run_id=run_id)

    # Summary of the newest origin
    latest = forecast[forecast["origin_time"] == newest].set_index("metric")
    current = features.tail(1)
    print(f"\nForecast made at {newest} for {newest + pd.Timedelta(hours=24)}:")
    for metric in METRICS:
        row = latest.loc[metric]
        print(f"  {metric:<11} now {naive_values(metric, current).iloc[0]:>8.2f}  ->  "
              f"{row['forecast_value']:>8.2f} {UNITS[metric]:<16} [{row['model_type']} v{row['model_version']}]")

    if dry_run:
        print(f"\n[OK] Dry run: {len(forecast)} rows prepared, nothing written.")
        return forecast

    from src.forecast.ledger import write_ledger

    write_ledger(forecast)
    print(f"\n[OK] Wrote {len(forecast)} rows to the Forecast Ledger (run {run_id}).")
    return forecast


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    run(args.local, args.offline, args.dry_run, args.bootstrap)