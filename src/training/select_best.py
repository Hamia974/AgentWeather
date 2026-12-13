"""Day 10: pick the best model per metric and keep it in the Model Registry.

Rule: a new model REPLACES the current champion only if it scores better on
the SAME validation data. We re-score the current champion on today's
validation set, so the two are compared fairly.

Candidates are the models that can run in the hourly forecast: Ridge and
Random Forest (saved by train_classical.py). SARIMAX and LSTM stay in the
model comparison for the report.

Day 20 hardening (the selection rule itself is unchanged):
  * the training data is validated and the split is checked for leakage (training/data.py);
  * a candidate or champion that needs features the data does not have is reported by name;
  * every bundle records a training manifest (rows, ranges, data hash, versions, seed);
  * after a registration the registry is read back: the newest version must be the new one and
    its predictions must equal the candidate's (verify_registration);
  * the decisions report shows "beats naive" and "verified", plus a JSON copy with the manifest.

Run:  python -m src.training.select_best --offline
      python -m src.training.select_best --offline --dry-run   (decide, do not register)
      python -m src.training.select_best --offline --local     (use local folders, not Hopsworks)
      --report PATH  (default docs/registry_decisions.md; a .json copy is written next to it)
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.training.champions import METRICS, load_candidate, predict_frame, score_bundle
from src.training.data import feature_columns, load_training_data, time_split, training_manifest
from src.training.registry import get_registry
from src.training.scoring import score_all

CANDIDATE_KINDS = ("ridge", "random_forest")


def registry_metrics(bundle, scores):
    metrics = {k: float(v) for k, v in scores.items() if v is not None}
    metrics["naive_rmse"] = float(bundle["info"]["naive_rmse"])
    return metrics


def missing_features(bundle, frame):
    """Feature columns a bundle needs that the frame does not have."""
    return [c for c in bundle.get("feature_columns", []) if c not in frame.columns]


def verify_registration(registry, metric, version, bundle, val, rows=48):
    """Read the registry back after a registration. Returns (ok, reason): the newest version must be
    the one just registered, and its predictions on validation rows must equal the candidate's."""
    try:
        latest = registry.latest(metric)
    except Exception as error:
        return False, f"registry could not be read back ({type(error).__name__}: {error})"
    if latest is None or latest[0] != version:
        return False, f"newest version is {None if latest is None else latest[0]}, expected {version}"
    sample = val.tail(rows)
    try:
        same = np.allclose(predict_frame(latest[1], sample).to_numpy(float),
                           predict_frame(bundle, sample).to_numpy(float), equal_nan=True)
    except Exception as error:
        return False, f"downloaded model could not predict ({type(error).__name__}: {error})"
    return (True, "read back, predictions match") if same else (False, "downloaded model predicts differently")


def decide(registry, metric, bundle, scores, val, min_gain=0.0, dry_run=False):
    """Compare the candidate with the current champion and register it if it is better."""
    candidate_rmse = scores["rmse"]
    current = registry.latest(metric)
    champion_version, champion_rmse = None, None

    if current is None:
        replace, reason = True, "no champion yet"
    elif missing_features(current[1], val):  # same outcome as before (a champion that cannot be scored), clearer reason
        champion_version = current[0]
        replace, reason = True, f"current champion needs features missing from the data: {missing_features(current[1], val)}"
    else:
        champion_version, champion_bundle = current
        try:
            champion_rmse = score_bundle(champion_bundle, val)["rmse"]
        except Exception as error:  # a broken champion must not block progress
            replace, reason = True, f"current champion could not be scored ({error})"
        else:
            replace = candidate_rmse < champion_rmse * (1 - min_gain)
            reason = "better on validation" if replace else "not better than the current champion"

    new_version, verified = None, None
    if replace and not dry_run:
        info = bundle["info"]
        description = (f"{bundle['model_type']} forecaster for {metric} (24h ahead). "
                       f"Validation {info['val_range']}.")
        new_version = registry.register(metric, bundle, registry_metrics(bundle, scores), description)
        verified, check = verify_registration(registry, metric, new_version, bundle, val)
        if not verified:
            print(f"[ERROR] {metric}: registration of version {new_version} could not be verified: {check}")
            reason += f"; VERIFICATION FAILED: {check}"

    action = ("registered" if replace and not dry_run
              else "would register" if replace else "kept current champion")
    return {
        "metric": metric, "candidate": bundle["model_type"], "candidate_rmse": candidate_rmse,
        "champion_version": champion_version, "champion_rmse": champion_rmse,
        "beats_naive": bundle.get("info", {}).get("beats_naive"),
        "action": action, "reason": reason, "new_version": new_version, "verified": verified,
    }


def write_decisions(rows, info, path="docs/registry_decisions.md", manifest=None):
    """Markdown table for people, plus a JSON copy (rows + training manifest) next to it."""
    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    flag = lambda x: "-" if x is None else ("yes" if x else "NO")
    lines = [
        "# Model registry decisions (latest run)", "", info, "",
        "| Metric | Candidate | Candidate RMSE | Beats naive | Champion version | Champion RMSE (same data) | Action | New version | Verified | Reason |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['metric']} | {r['candidate']} | {fmt(r['candidate_rmse'])} | {flag(r.get('beats_naive'))} | "
            f"{r['champion_version'] or '-'} | {fmt(r['champion_rmse'])} | {r['action']} | {r['new_version'] or '-'} | "
            f"{flag(r.get('verified'))} | {r['reason']} |"
        )
    if manifest:
        lines += ["", f"Training data: {manifest['train_rows']} rows {manifest['train_range'][0]} -> {manifest['train_range'][1]}, "
                      f"validation {manifest['val_rows']} rows. Data hash (train) `{manifest['train_sha256'][:16]}`. "
                      f"scikit-learn {manifest['scikit_learn']}, pandas {manifest['pandas']}, numpy {manifest['numpy']}, seed {manifest['seed']}."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(path).with_suffix(".json").write_text(
        json.dumps({"info": info, "decisions": rows, "manifest": manifest}, indent=1, default=str), encoding="utf-8")
    print("\n".join(lines))


def run(offline=False, local=False, min_gain=0.0, dry_run=False, report="docs/registry_decisions.md",
        models_dir=None, data=None, registry=None):
    """Day 21 options (defaults keep the old behaviour): models_dir = where the candidate files are,
    data = an already-loaded (frame, report), registry = a registry object (tests pass a LocalRegistry)."""
    from src.training.train_classical import naive_frame  # imported here to keep this module light

    if data is None:
        data, data_report = load_training_data(offline, return_report=True)
    else:
        data, data_report = data
    train, val = time_split(data)  # raises on leakage
    cols = feature_columns()
    manifest = training_manifest(train, val, cols, extra={"placeholder_rows_dropped": data_report["placeholder_rows_dropped"]})
    naive = score_all(val, naive_frame(val[cols]))
    registry = registry if registry is not None else get_registry(local)

    train_range = f"{train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}"
    val_range = f"{val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}"
    now_text = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    rows = []
    for metric in METRICS:
        scored = {}
        for kind in CANDIDATE_KINDS:
            bundle = load_candidate(kind, metric, cols, models_dir)
            if bundle is not None:
                # a model file trained on other features would fail inside predict: check by name first
                fitted = getattr(next(iter(bundle["estimators"].values())), "n_features_in_", len(cols))
                if fitted != len(cols):
                    print(f"[WARNING] {kind} model for '{metric}' was trained on {fitted} features, "
                          f"the data has {len(cols)}. Skipped; re-run train_classical.")
                    continue
                scored[kind] = (bundle, score_bundle(bundle, val))
        if not scored:
            print(f"[WARNING] No trained model files for '{metric}'. Run train_classical first.")
            continue

        kind = min(scored, key=lambda k: scored[k][1]["rmse"])
        bundle, scores = scored[kind]
        naive_rmse = naive[metric]["rmse"]
        bundle["info"] = {
            "model_type": kind, "trained_at": now_text, "train_range": train_range,
            "val_range": val_range, "naive_rmse": naive_rmse,
            "beats_naive": bool(scores["rmse"] < naive_rmse), "val_scores": scores,
            "manifest": manifest,
        }
        if not bundle["info"]["beats_naive"]:
            print(f"[WARNING] {metric}: best candidate does not beat the naive baseline.")
        rows.append(decide(registry, metric, bundle, scores, val, min_gain, dry_run))

    info = (f"Run: {now_text}. Training {train_range}, validation {val_range}. "
            f"Registry: {'local folders' if local else 'Hopsworks'}. "
            f"{'DRY RUN: nothing was registered. ' if dry_run else ''}Minimum gain to replace: {min_gain:.0%}.")
    write_decisions(rows, info, report, manifest)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    parser.add_argument("--local", action="store_true", help="use local folders instead of Hopsworks")
    parser.add_argument("--dry-run", action="store_true", help="decide but do not register")
    parser.add_argument("--min-gain", type=float, default=0.0, help="e.g. 0.01 = must be 1%% better")
    parser.add_argument("--report", default="docs/registry_decisions.md", help="where to write the decisions table")
    args = parser.parse_args()
    run(args.offline, args.local, args.min_gain, args.dry_run, args.report)