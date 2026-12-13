"""Day 15: find missing hours in Hopsworks and fill them from Open-Meteo, safely.

Why: when the hourly job does not run (laptop off, CI delay), those hours are missing from
raw_observations and weather_features. Missing hours break the 24h lag features, so the
forecast falls back to "same as now". Open-Meteo still has those hours: modelled weather
plus CAMS air quality, the same sources as the Day 5 backfill.

Safety rules:
- DRY RUN by default. Nothing is written without --apply.
- Raw rows are inserted ONLY for hours that raw_observations does not have. A Hopsworks
  insert upserts on (city, ts_key), so writing an existing hour would overwrite it. The
  keys are checked when planning and again just before the insert. Live AQICN
  observations are therefore never replaced by modelled CAMS values.
- Feature rows are inserted for hours that weather_features does not have. An existing
  feature row may be replaced only if it is a PLACEHOLDER: all 7 core metrics were imputed
  (no observation behind it, see run_pipeline) AND real recovered data now exists for that hour.
- The current hour is never filled. It belongs to the live pipeline.

Run (from the repo root):
  python -m src.features.fill_gaps                            dry run, last 48 hours
  python -m src.features.fill_gaps --start 2026-12-04T07:00   dry run from a date
  python -m src.features.fill_gaps --start ... --apply        write to Hopsworks
  python -m src.features.fill_gaps --start ... --verify       re-read and check for gaps
"""
import argparse
from pathlib import Path

import pandas as pd

from src.features.engineer import add_features
from src.features.feature_store import to_raw_frame
from src.features.impute import CORE, impute

CONTEXT_HOURS = 48  # raw hours before the window, so rolling 24h features are complete
IMPUTED_FLAGS = [f"{c}_imputed" for c in CORE]
LIVE_MARKERS = ["aqicn_aqi", "ow_temp"]  # filled only by the live pipeline, never by history
REPORT_PATH = Path("docs/gap_recovery_report.md")
PLAN_DIR = Path("data/fill_gaps")


# ---------- pure planning logic (tested offline in fill_gaps_test.py) ----------
def utc_hour(ts):
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.floor("h")


def default_end(now=None):
    """Last COMPLETE hour. The current hour is left to the live pipeline."""
    return utc_hour(now or pd.Timestamp.now(tz="UTC")) - pd.Timedelta(hours=1)


def hourly_grid(start, end):
    return pd.date_range(utc_hour(start), utc_hour(end), freq="h")


def missing_hours(grid, existing):
    """Hours of `grid` that are not in `existing` (any iterable of timestamps)."""
    have = pd.DatetimeIndex(pd.to_datetime(list(existing), utc=True))
    return grid.difference(have)


def is_live(raw):
    """True for rows that came from the live APIs (history never fills these columns)."""
    return raw[LIVE_MARKERS].notna().any(axis=1)


def placeholder_hours(feature_flags):
    """Feature rows whose 7 core metrics were ALL imputed: no observation behind them."""
    if feature_flags.empty:
        return set()
    flags = feature_flags[IMPUTED_FLAGS].astype(bool)
    return set(feature_flags.loc[flags.all(axis=1), "timestamp"])


def check_no_overlap(new_hours, existing_hours, what):
    """Refuse to write any hour that already exists (an insert would overwrite it)."""
    clash = set(new_hours) & set(existing_hours)
    if clash:
        raise ValueError(f"Refusing to overwrite {len(clash)} existing {what} hour(s), "
                         f"e.g. {sorted(clash)[:3]}")


def plan_gap_fill(grid, context_raw, feature_flags, recovered):
    """Decide exactly what to write. Nothing is read or written here.

    grid:          hourly UTC timestamps to check (the window)
    context_raw:   existing raw rows (raw schema) from CONTEXT_HOURS before the window to its end
    feature_flags: existing weather_features rows in the window: timestamp + <core>_imputed flags
    recovered:     Open-Meteo rows in raw schema (may cover more hours than needed)
    """
    context_raw = to_raw_frame(context_raw) if len(context_raw) else to_raw_frame(pd.DataFrame(columns=["timestamp"]))
    existing_raw = set(context_raw["timestamp"]) & set(grid)
    have_features = set(feature_flags["timestamp"]) if len(feature_flags) else set()

    # 1. Raw rows: only hours raw_observations does not have, and only if Open-Meteo has the core values
    missing_raw = missing_hours(grid, existing_raw)
    rec = to_raw_frame(recovered) if len(recovered) else to_raw_frame(pd.DataFrame(columns=["timestamp"]))
    rec = rec.drop_duplicates("timestamp")
    rec = rec[rec["timestamp"].isin(missing_raw) & rec[CORE].notna().all(axis=1)]
    raw_rows = rec.sort_values("timestamp").reset_index(drop=True)
    new_raw = set(raw_rows["timestamp"])
    unrecoverable = sorted(set(missing_raw) - new_raw)
    check_no_overlap(new_raw, existing_raw, "raw")

    # 2. Feature rows: missing hours that now have raw data, plus placeholders we can now replace
    missing_feat = set(missing_hours(grid, have_features))
    replace = placeholder_hours(feature_flags) & new_raw
    feature_hours = sorted((missing_feat & (existing_raw | new_raw)) | replace)
    blocked = sorted((set(grid) - missing_feat) & new_raw - replace)  # real feature row exists, keep it
    check_no_overlap(set(feature_hours) - replace, have_features, "feature")

    if feature_hours:
        combined = pd.concat([context_raw, raw_rows]).drop_duplicates("timestamp", keep="first")
        features = add_features(impute(combined))
        # .loc with a new DatetimeIndex drops the index name; write_features needs "timestamp"
        feature_rows = features.loc[pd.DatetimeIndex(feature_hours)].rename_axis("timestamp")
    else:
        feature_rows = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))

    return {
        "raw_rows": raw_rows, "feature_rows": feature_rows,
        "missing_raw": list(missing_raw), "missing_features": sorted(missing_feat),
        "replace_placeholders": sorted(replace), "unrecoverable": unrecoverable,
        "kept_existing_features": blocked,
    }


def hour_ranges(hours):
    """[(first, last, count)] of consecutive hours, for readable reports."""
    out = []
    for ts in sorted(hours):
        if out and ts - out[-1][1] == pd.Timedelta(hours=1):
            out[-1] = (out[-1][0], ts, out[-1][2] + 1)
        else:
            out.append((ts, ts, 1))
    return out


# ---------- Hopsworks / Open-Meteo layer ----------
def load_state(start, end):
    from src.features.feature_store import FEATURE_FG, read_raw_window, read_window

    context_raw = read_raw_window(start - pd.Timedelta(hours=CONTEXT_HOURS), end)
    feature_flags = read_window(FEATURE_FG, start, end, columns=IMPUTED_FLAGS)
    return context_raw, feature_flags


def fetch_recovery(missing):
    from src.features.history import fetch_range

    if not len(missing):
        return pd.DataFrame(columns=["timestamp"])
    return fetch_range(min(missing).date(), max(missing).date())


def live_snapshot(start, end):
    """Live rows (with their AQICN/OpenWeather values) in the window, to prove they are unchanged."""
    from src.features.feature_store import RAW_FG, read_window

    raw = read_window(RAW_FG, start, end, columns=LIVE_MARKERS + ["aqi", "temp"])
    return raw[is_live(raw)].reset_index(drop=True)


def write_report(plan, start, end, mode, live, path=REPORT_PATH):
    fmt = lambda ranges: [f"- {a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M} UTC ({n} h)" for a, b, n in ranges] or ["- none"]
    raw, feats = plan["raw_rows"], plan["feature_rows"]
    lines = [
        "# Gap recovery report", "",
        f"- Mode: **{mode}**",
        f"- Window: {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UTC ({len(hourly_grid(start, end))} hours)",
        f"- Source for missing hours: Open-Meteo weather + CAMS air quality (modelled)",
        f"- Live observations in the window (kept unchanged): {len(live)}",
        "", f"## Raw rows to insert into raw_observations: {len(raw)}", *fmt(hour_ranges(raw["timestamp"])),
        "", f"## Feature rows to insert into weather_features: {len(feats)}", *fmt(hour_ranges(feats.index)),
        "", f"## Placeholder feature rows replaced: {len(plan['replace_placeholders'])}",
        *fmt(hour_ranges(plan["replace_placeholders"])),
        "", f"## Missing hours Open-Meteo could not supply: {len(plan['unrecoverable'])}",
        *fmt(hour_ranges(plan["unrecoverable"])),
    ]
    if len(raw):
        summary = raw[CORE].describe().loc[["min", "mean", "max"]].round(2)
        lines += ["", "## Recovered values (core metrics)", "", "```", summary.to_string(), "```"]
    if len(live):
        lines += ["", "## Live rows in the window (must not change)", "",
                  "```", live.to_string(index=False), "```"]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(start, end, apply=False, report_path=REPORT_PATH):
    from src.features.feature_store import FEATURE_FG, RAW_FG, existing_hours, write_features, write_raw

    grid = hourly_grid(start, end)
    print(f"[INFO] Checking {len(grid)} hours: {grid[0]} -> {grid[-1]}")
    context_raw, feature_flags = load_state(start, end)
    existing_raw = set(context_raw["timestamp"]) & set(grid)
    recovered = fetch_recovery(missing_hours(grid, existing_raw))
    plan = plan_gap_fill(grid, context_raw, feature_flags, recovered)
    live = context_raw[is_live(context_raw) & context_raw["timestamp"].isin(grid)][["timestamp"] + LIVE_MARKERS + ["aqi", "temp"]]

    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    plan["raw_rows"].to_csv(PLAN_DIR / "planned_raw.csv", index=False)
    plan["feature_rows"].to_csv(PLAN_DIR / "planned_features.csv")
    write_report(plan, start, end, "APPLY" if apply else "DRY RUN (nothing written)", live.reset_index(drop=True),
                 path=report_path)

    if not apply:
        print(f"\n[OK] Dry run. Plan saved to {PLAN_DIR}/ and {report_path}. Use --apply to write.")
        return plan
    if plan["raw_rows"].empty and plan["feature_rows"].empty:
        print("[OK] Nothing to write.")
        return plan

    # Re-check just before writing: another run may have added hours since we planned
    check_no_overlap(set(plan["raw_rows"]["timestamp"]), existing_hours(RAW_FG, start, end), "raw")
    check_no_overlap(set(plan["feature_rows"].index) - set(plan["replace_placeholders"]),
                     existing_hours(FEATURE_FG, start, end), "feature")
    before = live_snapshot(start, end)

    if len(plan["raw_rows"]):
        print(f"[INFO] Inserting {len(plan['raw_rows'])} raw rows (waiting for the Hopsworks job)...")
        write_raw(plan["raw_rows"], wait=True)
    if len(plan["feature_rows"]):
        print(f"[INFO] Inserting {len(plan['feature_rows'])} feature rows (waiting for the Hopsworks job)...")
        write_features(plan["feature_rows"], wait=True)

    after = live_snapshot(start, end)
    if not before.equals(after):
        raise RuntimeError("Live observations changed during gap recovery. Investigate immediately.")
    print(f"[OK] Inserted. {len(before)} live row(s) verified unchanged.")
    return plan


def verify(start, end):
    """Re-read both feature groups and report any hour still missing in the window."""
    from src.features.feature_store import FEATURE_FG, RAW_FG, existing_hours

    grid = hourly_grid(start, end)
    ok = True
    for name in (RAW_FG, FEATURE_FG):
        missing = missing_hours(grid, existing_hours(name, start, end))
        ok &= len(missing) == 0
        print(f"{name}: {len(grid) - len(missing)}/{len(grid)} hours present, {len(missing)} missing")
        for a, b, n in hour_ranges(missing):
            print(f"   missing {a} -> {b} ({n} h)")
    live = live_snapshot(start, end)
    print(f"Live observations in the window: {len(live)}")
    print("[OK] No gaps." if ok else "[WARNING] Gaps remain.")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find and fill missing hours (dry run by default).")
    parser.add_argument("--start", help="first hour to check, UTC (e.g. 2026-12-04T07:00)")
    parser.add_argument("--end", help="last hour to check, UTC (default: last complete hour)")
    parser.add_argument("--hours", type=int, default=48, help="window size when --start is not given")
    parser.add_argument("--apply", action="store_true", help="write to Hopsworks (default: dry run)")
    parser.add_argument("--verify", action="store_true", help="only check for remaining gaps")
    parser.add_argument("--report", default=str(REPORT_PATH),
                        help="where to write the report (Day 22: the hourly run writes it to its log folder)")
    args = parser.parse_args()

    end = utc_hour(args.end) if args.end else default_end()
    start = utc_hour(args.start) if args.start else end - pd.Timedelta(hours=args.hours - 1)
    if start > end:
        parser.error("--start is after --end")
    verify(start, end) if args.verify else run(start, end, apply=args.apply, report_path=Path(args.report))
