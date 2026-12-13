"""Day 21: controlled retraining. It is DISABLED for automatic use until the project owner enables it.

The Drift Agent only *requests* retraining (drift_log action "retrain_requested", GitHub output
retrain=true). This module decides whether a request may turn into a training run, runs it in an
isolated folder, compares the candidates with the champions using the UNCHANGED rule in
select_best.py, and records what happened.

Stages (each one is recorded; a failure stops the run and nothing is registered after it):
  1. gather   - the latest retrain request, earlier retraining runs, the champions, the training data,
                and the genuine live hours since the champions' data ended
  2. check    - eligibility (see check_eligibility)
  3. train    - train_classical into models/candidates/<run_id>/ (never models/ itself)
  4. compare  - select_best.run on the same validation data: dry run unless --register
  5. record   - logs/retrain_log.jsonl + <run folder>/retrain_record.json
                (+ the Hopsworks table retrain_log, only for a --register run)

Modes:
  plan      (default)       gather + check only. No training, no Hopsworks writes.
  train     (--execute)     + trains candidates and compares them. Nothing is registered.
  register  (--register)    + registers the candidates that beat their champions, then verifies them.
                            Needs approval: it changes the production models.

Triggers:
  drift   (default)  needs a drift retrain request from the last 24 h that is newer than the last
                     training run, enough new live data, AND the switch RETRAIN_ENABLED=true.
                     The switch is off: automatic retraining stays disabled until approved.
  manual             the project owner starts the run; the request and the switch are not needed.
                     The new-live-data check is then reported but does not block.

Run:  python -m src.training.retrain                                       (plan, drift trigger)
      python -m src.training.retrain --trigger manual --offline            (plan)
      python -m src.training.retrain --trigger manual --offline --execute  (train + compare, no registration)
      python -m src.training.retrain --trigger manual --execute --register (needs approval)
"""
import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.training.champions import METRICS
from src.training.data import TrainingDataError

ENABLE_ENV = "RETRAIN_ENABLED"            # "true" turns on automatic (drift-triggered) retraining
MIN_NEW_LIVE_HOURS = 168                  # one week of genuine live hours after the champions' data
REQUEST_MAX_AGE_HOURS = 24                # a drift request older than this is stale
RUN_COOLDOWN_HOURS = 24                   # at most one training run per day
CANDIDATES_DIR = Path("models/candidates")
LOG_DIR = Path("logs")
RETRAIN_LOG = "retrain_log.jsonl"
MODES = ("plan", "train", "register")


def now_utc():
    return pd.Timestamp(datetime.now(timezone.utc)).floor("min")


def retrain_enabled(env=None):
    return str((env if env is not None else os.environ).get(ENABLE_ENV, "")).strip().lower() in ("1", "true", "yes")


# ---------- gather ----------
def champion_data_end(champions):
    """Latest end of the data the champions were trained on (UTC), from their info, or None.
    Day 20+ bundles carry a manifest (val_range); older ones only the text "YYYY-MM-DD to YYYY-MM-DD"."""
    ends = []
    for bundle in champions.values():
        info = (bundle or {}).get("info", {}) if isinstance(bundle, dict) else {}
        manifest = info.get("manifest") or {}
        try:
            if manifest.get("val_range"):
                ends.append(pd.Timestamp(manifest["val_range"][1]))
            elif info.get("val_range") and " to " in str(info["val_range"]):
                ends.append(pd.Timestamp(str(info["val_range"]).split(" to ")[1]) + pd.Timedelta(hours=23))
        except (ValueError, TypeError):
            continue
    ends = [t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC") for t in ends]
    return max(ends) if ends else None


def last_training_run(records):
    """Start time of the newest run that actually trained (mode train/register, reached training)."""
    times = [pd.Timestamp(r["started_at"]) for r in records
             if r.get("mode") in ("train", "register") and r.get("trained")]
    return max(times) if times else None


def read_local_records(log_dir=LOG_DIR):
    path = Path(log_dir) / RETRAIN_LOG
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def read_remote_records():
    """Earlier runs from the Hopsworks table retrain_log (None if the table does not exist yet).
    Raises on a read error: the caller then treats the history as unknown."""
    from src.agents.storage import read_fg_if_exists

    table = read_fg_if_exists("retrain_log")
    if table is None or not len(table):
        return []
    return [{"started_at": str(t), "mode": m, "trained": bool(tr)}
            for t, m, tr in zip(table["started_at"], table["mode"], table["trained"])]


# ---------- check ----------
def check_eligibility(ctx, trigger, now):
    """Pure function. ctx keys:
        enabled, request_time, request_known, last_run, history_known,
        data_error, data_report, champions_error, champion_end, new_live_hours (None = unknown)
    Returns {"eligible", "checks": [{"name", "ok", "required", "detail"}], "blocking": [names]}."""
    now = pd.Timestamp(now)
    checks = []

    def add(name, ok, detail, required=True):
        checks.append({"name": name, "ok": bool(ok), "required": bool(required), "detail": detail})

    if trigger == "drift":
        add("enabled", ctx["enabled"],
            f"{ENABLE_ENV}=true" if ctx["enabled"] else f"automatic retraining is disabled ({ENABLE_ENV} is not true)")
        req, last = ctx["request_time"], ctx["last_run"]
        if not ctx["request_known"]:
            add("drift_request", False, "earlier retrain requests could not be read")
        elif req is None:
            add("drift_request", False, "no retrain request from the Drift Agent")
        elif now - pd.Timestamp(req) > pd.Timedelta(hours=REQUEST_MAX_AGE_HOURS):
            add("drift_request", False, f"newest request {req} is older than {REQUEST_MAX_AGE_HOURS} h")
        elif last is not None and pd.Timestamp(last) >= pd.Timestamp(req):
            add("drift_request", False, f"request {req} was already handled by the run at {last}")
        else:
            add("drift_request", True, f"request at {req}")
    else:
        add("manual_trigger", True, "started by the project owner (no drift request or switch needed)")

    if not ctx["history_known"]:
        add("cooldown", False, "earlier retraining runs could not be read, so the cooldown is unknown")
    elif ctx["last_run"] is not None and now - pd.Timestamp(ctx["last_run"]) < pd.Timedelta(hours=RUN_COOLDOWN_HOURS):
        add("cooldown", False, f"last training run at {ctx['last_run']} (< {RUN_COOLDOWN_HOURS} h ago)")
    else:
        add("cooldown", True, f"last training run: {ctx['last_run'] or 'none'}")

    if ctx["data_error"]:
        add("training_data", False, ctx["data_error"])
    else:
        r = ctx["data_report"] or {}
        add("training_data", True, f"{r.get('rows', '?')} rows valid, {r.get('placeholder_rows_dropped', 0)} "
                                   f"placeholder rows dropped, longest gap {r.get('max_gap_hours', '?')} h")

    if ctx["champions_error"]:
        add("champions", False, ctx["champions_error"])
    else:
        add("champions", True, f"champions read; their data ends {ctx['champion_end'] or 'unknown'}")

    hours = ctx["new_live_hours"]
    required = trigger == "drift"
    if hours is None:
        add("new_live_data", False, "genuine live hours since the champions' data could not be counted", required)
    else:
        add("new_live_data", hours >= MIN_NEW_LIVE_HOURS,
            f"{hours} genuine live hours since the champions' data (need {MIN_NEW_LIVE_HOURS})", required)

    blocking = [c["name"] for c in checks if c["required"] and not c["ok"]]
    return {"eligible": not blocking, "checks": checks, "blocking": blocking}


# ---------- record ----------
def summarize_decisions(rows):
    keep = ("metric", "candidate", "candidate_rmse", "champion_version", "champion_rmse", "beats_naive",
            "action", "new_version", "verified", "reason")
    return [{k: r.get(k) for k in keep} for r in rows]


def outcome_status(mode, eligible, decisions):
    if not eligible:
        return "not_eligible"
    if mode == "plan":
        return "eligible_plan_only"
    if any(d.get("verified") is False for d in decisions):
        return "verification_failed"
    if mode == "register":
        return "registered" if any(d.get("action") == "registered" for d in decisions) else "no_improvement"
    return "candidates_compared"


def record_frame(record):
    """One row for the Hopsworks table retrain_log (fixed, simple types)."""
    frame = pd.DataFrame([{
        "run_id": record["run_id"], "timestamp": pd.Timestamp(record["started_at"]),
        "started_at": pd.Timestamp(record["started_at"]),
        "trigger": record["trigger"], "mode": record["mode"], "status": record["status"],
        "eligible": bool(record["eligible"]), "trained": bool(record["trained"]),
        "registered": ",".join(f"{d['metric']}:v{d['new_version']}" for d in record["decisions"] if d.get("new_version")),
        "details": json.dumps({k: record[k] for k in ("checks", "decisions", "error", "stage")}, default=str)[:20000],
    }])
    for col in ("timestamp", "started_at"):  # write_fg needs the event-time column "timestamp" (UTC)
        frame[col] = pd.to_datetime(frame[col], utc=True)
    return frame


def save_record(record, run_dir, log_dir=LOG_DIR, upload=None):
    """Local copies always; the Hopsworks upload only when `upload` is given (register mode).
    An upload failure is recorded and printed, never swallowed silently."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
    if upload is not None:
        try:
            upload(record_frame(record))
            record["uploaded"] = True
        except Exception as error:
            record["uploaded"] = False
            record["upload_error"] = f"{type(error).__name__}: {error}"[:2000]
            print(f"[ERROR] Could not upload the retrain record (local copy kept): {record['upload_error']}")
    text = json.dumps(record, default=str)
    with open(Path(log_dir) / RETRAIN_LOG, "a", encoding="utf-8") as file:
        file.write(text + "\n")
    if run_dir is not None:
        (Path(run_dir) / "retrain_record.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")


# ---------- the controller ----------
class Services:
    """Everything that touches data, models or Hopsworks. Tests replace these with fakes."""

    def __init__(self, offline=False, local=False):
        self.offline, self.local = offline, local
        self._registry = None

    def registry(self):
        if self._registry is None:
            from src.training.registry import get_registry

            self._registry = get_registry(self.local)
        return self._registry

    def read_request(self):
        if self.offline:
            return None, False
        from src.agents.drift_agent import read_last_retrain_request

        return read_last_retrain_request()

    def read_history(self, log_dir):
        records = read_local_records(log_dir)
        if self.offline:
            return records, True  # offline runs only know the local log
        try:
            return records + read_remote_records(), True
        except Exception as error:
            print(f"[WARNING] Could not read earlier retraining runs ({type(error).__name__}: {error}).")
            return records, False

    def load_champions(self):
        registry = self.registry()
        out = {}
        for metric in METRICS:
            current = registry.latest(metric)
            out[metric] = None if current is None else current[1]
        return out

    def load_data(self):
        from src.training.data import load_training_data

        return load_training_data(self.offline, return_report=True)

    def count_live_hours(self, since, now):
        if self.offline or since is None:
            return None
        from src.agents.drift_agent import read_live_hours

        hours = int((pd.Timestamp(now) - pd.Timestamp(since)) / pd.Timedelta(hours=1))
        live = read_live_hours(now, hours=max(hours, 1))
        return int((live > pd.Timestamp(since)).sum())

    def train(self, data, run_dir):
        from src.training.train_classical import main as train_classical

        return train_classical(models_dir=run_dir, results_path=Path(run_dir) / "training_results.md",
                               save_preds=False, data=data)

    def compare(self, data, run_dir, register, min_gain):
        from src.training.select_best import run as select_best

        return select_best(local=self.local, min_gain=min_gain, dry_run=not register,
                           report=str(Path(run_dir) / "registry_decisions.md"),
                           models_dir=run_dir, data=data, registry=self.registry())

    def upload(self, frame):
        from src.agents.storage import write_fg

        write_fg("retrain_log", frame, ["run_id"], "Every retraining run: trigger, mode, checks, decisions", wait=True)


def run_retraining(services, trigger="drift", mode="plan", now=None, enabled=None, min_gain=0.0,
                   candidates_dir=CANDIDATES_DIR, log_dir=LOG_DIR, run_id=None):
    """Returns the run record (also saved by save_record)."""
    if trigger not in ("drift", "manual"):
        raise ValueError(f"unknown trigger {trigger!r}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    now = pd.Timestamp(now) if now is not None else now_utc()
    run_id = run_id or f"{now:%Y%m%d%H%M}-{uuid.uuid4().hex[:6]}"
    run_dir = Path(candidates_dir) / run_id if mode != "plan" else None
    record = {"run_id": run_id, "started_at": str(now), "trigger": trigger, "mode": mode, "eligible": False,
              "trained": False, "status": None, "stage": "gather", "error": None, "checks": [], "decisions": [],
              "manifest": None, "candidates_dir": None if run_dir is None else run_dir.as_posix(),
              "min_gain": min_gain}
    data = None
    try:
        # 1. gather
        request_time, request_known = services.read_request() if trigger == "drift" else (None, True)
        history, history_known = services.read_history(log_dir)
        ctx = {"enabled": retrain_enabled() if enabled is None else enabled,
               "request_time": request_time, "request_known": request_known,
               "last_run": last_training_run(history), "history_known": history_known,
               "data_error": None, "data_report": None, "champions_error": None, "champion_end": None,
               "new_live_hours": None}
        try:
            data = services.load_data()
            ctx["data_report"] = data[1]
        except TrainingDataError as error:
            ctx["data_error"] = f"training data failed validation: {error}"
        try:
            ctx["champion_end"] = champion_data_end(services.load_champions())
        except Exception as error:
            ctx["champions_error"] = f"champions could not be read ({type(error).__name__}: {error})"
        try:
            ctx["new_live_hours"] = services.count_live_hours(ctx["champion_end"], now)
        except Exception as error:
            print(f"[WARNING] Could not count live hours ({type(error).__name__}: {error}).")

        # 2. check
        record["stage"] = "check"
        result = check_eligibility(ctx, trigger, now)
        record["eligible"], record["checks"] = result["eligible"], result["checks"]
        if not result["eligible"] or mode == "plan":
            record["stage"] = "done"
        else:
            # 3. train (isolated folder; models/ and docs/ are not touched)
            record["stage"] = "train"
            trained = services.train(data, run_dir)
            record["trained"] = True
            record["manifest"] = (trained or {}).get("manifest")
            # 4. compare with the champions (rule unchanged), register only in register mode
            record["stage"] = "compare"
            rows = services.compare(data, run_dir, register=(mode == "register"), min_gain=min_gain)
            record["decisions"] = summarize_decisions(rows or [])
            record["stage"] = "done"
        record["status"] = outcome_status(mode, record["eligible"], record["decisions"])
    except Exception as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"[:2000]
        print(f"[ERROR] Retraining stopped at stage '{record['stage']}': {record['error']}")

    record["finished_at"] = str(now_utc())
    # 5. record (Hopsworks only when this run could change production models)
    save_record(record, run_dir, log_dir, upload=services.upload if mode == "register" else None)
    return record


def print_record(record):
    print(f"\nRetraining run {record['run_id']} | trigger {record['trigger']} | mode {record['mode']}")
    for c in record["checks"]:
        mark = "ok  " if c["ok"] else ("FAIL" if c["required"] else "warn")
        print(f"  [{mark}] {c['name']:<15} {c['detail']}")
    for d in record["decisions"]:
        rmse = "-" if d["champion_rmse"] is None else f"{d['champion_rmse']:.3f}"
        print(f"  {d['metric']:<11} {d['candidate']:<14} {d['candidate_rmse']:.3f} vs champion {rmse}: "
              f"{d['action']} ({d['reason']})")
    print(f"Status: {record['status']}" + (f" | error: {record['error']}" if record["error"] else ""))
    if record["candidates_dir"]:
        print(f"Candidate models and reports: {record['candidates_dir']}")


def set_github_output(record):
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"retrain_status={record['status']}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Controlled retraining (Day 21). Plan only by default.")
    parser.add_argument("--trigger", choices=("drift", "manual"), default="drift")
    parser.add_argument("--execute", action="store_true", help="train candidates and compare them (no registration)")
    parser.add_argument("--register", action="store_true", help="also register the winners (needs approval)")
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    parser.add_argument("--local", action="store_true", help="use the local registry instead of Hopsworks")
    parser.add_argument("--min-gain", type=float, default=0.0, help="same meaning as in select_best (default 0)")
    args = parser.parse_args(argv)
    if args.register and not args.execute:
        parser.error("--register needs --execute")
    mode = "register" if args.register else "train" if args.execute else "plan"
    record = run_retraining(Services(args.offline, args.local), args.trigger, mode, min_gain=args.min_gain)
    print_record(record)
    set_github_output(record)
    return 1 if record["status"] in ("failed", "verification_failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
