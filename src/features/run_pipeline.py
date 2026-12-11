"""Hourly feature pipeline: fetch -> fuse -> impute -> engineer -> save."""
import pandas as pd

from src.features.fetch_data import fetch_all
from src.features.fuse import fuse_record
from src.features.impute import impute
from src.features.engineer import add_features
from src.features.feature_store import (
    read_raw_history, to_raw_frame, write_raw, write_features,
)


def run():
    # 1. New observation
    new_raw = to_raw_frame(pd.DataFrame([fuse_record(fetch_all())]))

    # 2. Recent history (needed for rolling features) + new row
    history = read_raw_history(hours=48)
    all_raw = pd.concat([history, new_raw]).drop_duplicates("timestamp", keep="last")

    # 3. Impute + engineer
    features = add_features(impute(all_raw))
    latest = features.tail(1)

    # 4. Save to Hopsworks
    write_raw(new_raw)
    write_features(latest)
    print(f"[OK] Saved hour {latest.index[0]} | AQI={latest['aqi'].iloc[0]}")


if __name__ == "__main__":
    run()