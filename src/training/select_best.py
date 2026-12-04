"""Day 10: pick the best model per metric and keep it in the Model Registry.

Rule: a new model REPLACES the current champion only if it scores better on
the SAME validation data. We re-score the current champion on today's
validation set, so the two are compared fairly.

Candidates are the models that can run in the hourly forecast: Ridge and
Random Forest (saved by train_classical.py). SARIMAX and LSTM stay in the
model comparison for the report.

Run:  python -m src.training.select_best --offline
      python -m src.training.select_best --offline --dry-run   (decide, do not register)
      python -m src.training.select_best --offline --local     (use local folders, not Hopsworks)
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from src.training.champions import METRICS, load_candidate, score_bundle
from src.training.data import feature_columns, load_training_data, time_split
from src.training.registry import get_registry
from src.training.scoring import score_all

CANDIDATE_KINDS = ("ridge", "random_forest")


def registry_metrics(bundle, scores):
    metrics = {k: float(v) for k, v in scores.items() if v is not None}
    metrics["naive_rmse"] = float(bundle["info"]["naive_rmse"])
    return metrics


def decide(registry, metric, bundle, scores, val, min_gain=0.0, dry_run=False):
    """Compare the candidate with the current champion and register it if it is better."""
    candidate_rmse = scores["rmse"]
    current = registry.latest(metric)
    champion_version, champion_rmse = None, None

    if current is None:
        replace, reason = True, "no champion yet"
    else:
        champion_version, champion_bundle = current
        try:
            champion_rmse = score_bundle(champion_bundle, val)["rmse"]
        except Exception as error:  # a broken champion must not block progress
            replace, reason = True, f"current champion could not be scored ({error})"
        else:
            replace = candidate_rmse < champion_rmse * (1 - min_gain)
            reason = "better on validation" if replace else "not better than the current champion"

    new_version = None
    if replace and not dry_run:
        info = bundle["info"]
        description = (f"{bundle['model_type']} forecaster for {metric} (24h ahead). "
                       f"Validation {info['val_range']}.")
        new_version = registry.register(metric, bundle, registry_metrics(bundle, scores), description)

    action = ("registered" if replace and not dry_run
              else "would register" if replace else "kept current champion")
    return {
        "metric": metric, "candidate": bundle["model_type"], "candidate_rmse": candidate_rmse,
        "champion_version": champion_version, "champion_rmse": champion_rmse,
        "action": action, "reason": reason, "new_version": new_version,
    }


def write_decisions(rows, info, path="docs/registry_decisions.md"):
    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    lines = [
        "# Model registry decisions (latest run)", "", info, "",
        "| Metric | Candidate | Candidate RMSE | Champion version | Champion RMSE (same data) | Action | New version | Reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['metric']} | {r['candidate']} | {fmt(r['candidate_rmse'])} | {r['champion_version'] or '-'} | "
            f"{fmt(r['champion_rmse'])} | {r['action']} | {r['new_version'] or '-'} | {r['reason']} |"
        )
    Path(path).parent.mkdir(exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(offline=False, local=False, min_gain=0.0, dry_run=False):
    from src.training.train_classical import naive_frame  # imported here to keep this module light

    data = load_training_data(offline)
    train, val = time_split(data)
    cols = feature_columns()
    naive = score_all(val, naive_frame(val[cols]))
    registry = get_registry(local)

    train_range = f"{train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}"
    val_range = f"{val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}"
    now_text = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    rows = []
    for metric in METRICS:
        scored = {}
        for kind in CANDIDATE_KINDS:
            bundle = load_candidate(kind, metric, cols)
            if bundle is not None:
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
        }
        if not bundle["info"]["beats_naive"]:
            print(f"[WARNING] {metric}: best candidate does not beat the naive baseline.")
        rows.append(decide(registry, metric, bundle, scores, val, min_gain, dry_run))

    info = (f"Run: {now_text}. Training {train_range}, validation {val_range}. "
            f"Registry: {'local folders' if local else 'Hopsworks'}. "
            f"{'DRY RUN: nothing was registered. ' if dry_run else ''}Minimum gain to replace: {min_gain:.0%}.")
    write_decisions(rows, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    parser.add_argument("--local", action="store_true", help="use local folders instead of Hopsworks")
    parser.add_argument("--dry-run", action="store_true", help="decide but do not register")
    parser.add_argument("--min-gain", type=float, default=0.0, help="e.g. 0.01 = must be 1%% better")
    args = parser.parse_args()
    run(args.offline, args.local, args.min_gain, args.dry_run)