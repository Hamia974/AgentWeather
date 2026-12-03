"""Backfill: build months of past hourly data with the SAME impute and
feature code as the live pipeline, and save it to Hopsworks.

Usage:
    python -m src.features.backfill --days 180            (upload)
    python -m src.features.backfill --days 180 --dry-run  (no upload, CSV only)

Run the upload ONCE. Re-running later would overwrite live rows for the
same hours with modelled values.
"""
import argparse
from pathlib import Path

from src.features.engineer import add_features
from src.features.feature_store import to_raw_frame, write_features, write_raw
from src.features.history import fetch_history
from src.features.impute import CORE, impute

WARMUP_HOURS = 48  # extra hours so rolling features are fully warmed up

LIMITS = {
    "temp": (-10, 55), "humidity": (0, 100), "wind_speed": (0, 40),
    "wind_dir": (0, 360), "precip": (0, 100), "uv_index": (0, 16), "aqi": (0, 500),
}


def quality_report(raw, features, path="docs/backfill_report.md"):
    grid = raw.drop_duplicates("timestamp").set_index("timestamp").sort_index().asfreq("h")
    lines = [
        "# Backfill data quality report", "",
        f"- Hourly rows saved as features: {len(features)}",
        f"- Date range (UTC): {features.index.min()} to {features.index.max()}",
        f"- Hours with no data at all before imputation: {int(grid[CORE].isna().all(axis=1).sum())}",
        "", "| Metric | Missing before imputation (%) | Imputed (%) | Min | Max |",
        "|---|---|---|---|---|",
    ]
    issues = []
    for c in CORE:
        missing = grid[c].isna().mean() * 100
        imputed = features[f"{c}_imputed"].mean() * 100
        lo, hi = features[c].min(), features[c].max()
        lines.append(f"| {c} | {missing:.2f} | {imputed:.2f} | {lo:.2f} | {hi:.2f} |")
        limit_lo, limit_hi = LIMITS[c]
        if lo < limit_lo or hi > limit_hi:
            issues.append(f"{c} outside expected range {limit_lo}..{limit_hi}: min={lo:.2f}, max={hi:.2f}")

    lines += ["", "## Sanity checks"]
    lines += [f"- WARNING: {i}" for i in issues] or ["- All core metrics are inside expected ranges."]

    Path(path).parent.mkdir(exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(days, upload):
    print(f"[INFO] Downloading {days} days of history for Lahore...")
    history = fetch_history(days + WARMUP_HOURS // 24)

    raw = to_raw_frame(history).drop_duplicates("timestamp")
    features = add_features(impute(raw)).iloc[WARMUP_HOURS:]  # drop warm-up rows

    quality_report(raw, features)

    if upload:
        print("[INFO] Uploading raw observations to Hopsworks...")
        write_raw(raw)
        print("[INFO] Uploading features to Hopsworks...")
        write_features(features)
        print("[OK] Backfill uploaded. Check the Jobs page: both materialization jobs should succeed.")
    else:
        Path("data").mkdir(exist_ok=True)
        features.to_csv("data/backfill_features.csv")
        print("[OK] Dry run finished. Saved data/backfill_features.csv (nothing uploaded).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.days, upload=not args.dry_run)