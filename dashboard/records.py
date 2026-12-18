"""Reads what the agents, the drift checks, the retraining controller and the hourly runner have recorded.
No Streamlit here, so every rule can be tested offline. Read only: nothing is written anywhere.

Where the records come from:
  local      logs/*.jsonl and logs/hourly/<run>/summary.json on this computer. Every run keeps a copy here,
             test runs (--dry-run) included. The folder is not in Git, so a fresh clone has none.
  Hopsworks  live mode only: the agent tables. Only real runs upload, so they hold fewer rows, but they also hold
             the alerts and reports themselves, which are not kept locally.
  demo       invented records (dashboard/demo.py), labelled as such on the page.
A source that cannot be read leaves its part empty and adds a sentence to `problems`; it never stops the page.
"""
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

LOG_DIR = Path("logs")
HOURLY_DIR = LOG_DIR / "hourly"
# name -> (file in logs/, Hopsworks table, id column, columns kept)
TABLES = {
    "decisions": ("agent_decision_log.jsonl", "agent_decision_log", "decision_id",
                  ["decision_id", "timestamp", "run_id", "agent", "decision", "details"]),
    "calls": ("agent_call_log.jsonl", "agent_call_log", "call_id",   # prompts and answers are not needed here
              ["call_id", "timestamp", "run_id", "agent", "model", "latency_ms", "status", "attempt"]),
    "failures": ("agent_failure_log.jsonl", "agent_failure_log", "call_id",
                 ["call_id", "timestamp", "run_id", "agent", "model", "status", "error", "attempt"]),
    "drift": ("drift_log.jsonl", "drift_log", "event_id",
              ["event_id", "timestamp", "run_id", "metric", "feature_name", "drift_type", "score", "threshold",
               "n_samples", "status", "action", "details"]),
    "retrain": ("retrain_log.jsonl", "retrain_log", "run_id", None),
    "alerts": (None, "alerts", "alert_id", None),
    "reports": (None, "weather_reports", "report_id", None),
}
NAMES = {"decisions": "agent decisions", "calls": "LLM calls", "failures": "failed LLM calls", "drift": "drift checks",
         "retrain": "retraining runs", "alerts": "alerts", "reports": "weather reports", "hourly": "hourly runs"}


@dataclass
class Records:
    """One frame per kind of record, all with a UTC `timestamp` column, newest last."""
    origin: str = "local"                     # local | local+hopsworks | demo | none
    frames: dict = field(default_factory=dict)
    hourly: list = field(default_factory=list)   # hourly runner summaries (dicts)
    problems: list = field(default_factory=list)  # sentences for the visitor
    found: set = field(default_factory=set)       # kinds for which some source answered (even with 0 rows)

    def get(self, kind):
        frame = self.frames.get(kind)
        return frame if frame is not None else empty(kind)

    def newest(self):
        """The time of the newest record of any kind, or None."""
        times = [f["timestamp"].max() for f in self.frames.values() if len(f)]
        times += [_time(h.get("finished_at") or h.get("started_at")) for h in self.hourly]
        times = [t for t in times if t is not None and not pd.isna(t)]
        return max(times) if times else None


def empty(kind):
    columns = TABLES.get(kind, (None, None, None, None))[3] or ["timestamp"]
    frame = pd.DataFrame(columns=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def _time(value):
    try:
        t = pd.Timestamp(str(value).replace(" UTC", ""))
    except (ValueError, TypeError):
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def details(value):
    """The `details` column holds JSON text. Returns a dict; {} when it is missing or broken."""
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value) if isinstance(value, str) and value else {}
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def normalize(kind, frame):
    """Same columns and types whatever the source: UTC times, sorted, one row per id."""
    if frame is None or not len(frame):
        return empty(kind)
    frame = frame.copy()
    _, _, key, columns = TABLES[kind]
    if kind == "retrain":  # the Hopsworks table keeps checks and decisions as JSON in `details`
        if "details" in frame.columns:
            extra = frame["details"].map(details)
            for name in ("checks", "decisions", "error", "stage"):
                if name not in frame.columns:
                    frame[name] = extra.map(lambda d, n=name: d.get(n))
        if "timestamp" not in frame.columns:
            frame["timestamp"] = frame.get("started_at")
    if columns:
        frame = frame.reindex(columns=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce", format="mixed")
    frame = frame.dropna(subset=["timestamp"])
    if key in frame.columns:
        frame = frame.drop_duplicates(subset=[key], keep="last")
    if "run_id" in frame.columns:
        frame["run_id"] = frame["run_id"].astype(str)
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def read_jsonl(path):
    """(rows, number of unreadable lines). A half-written last line is skipped, not fatal."""
    rows, bad = [], 0
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad += 1
    return rows, bad


def read_local(log_dir=None):
    """The records kept on this computer (default: LOG_DIR, read at call time so tests can point it elsewhere)."""
    log_dir = Path(LOG_DIR if log_dir is None else log_dir)
    records = Records(origin="local")
    if not log_dir.exists():
        records.problems.append("There is no logs folder here, so no saved records can be shown. It exists only where the "
                                "agents were run; a deployment has none.")
        return records
    for kind, (file, _, _, _) in TABLES.items():
        if file is None:
            continue
        path = log_dir / file
        if not path.exists():
            continue
        try:
            rows, bad = read_jsonl(path)
        except OSError as error:
            records.problems.append(f"The file {path.as_posix()} cannot be read ({type(error).__name__}).")
            continue
        if bad:
            records.problems.append(f"{bad} damaged line(s) in {path.as_posix()} were skipped.")
        records.frames[kind] = normalize(kind, pd.DataFrame(rows))
        records.found.add(kind)
    records.hourly = read_hourly(log_dir / "hourly", records.problems)
    if records.hourly or (log_dir / "hourly").exists():
        records.found.add("hourly")
    return records


def read_hourly(folder, problems=None):
    """Summaries of the hourly runner (src/workflow/hourly.py), oldest first."""
    found = []
    for path in sorted(Path(folder).glob("*/summary.json")) if Path(folder).exists() else []:
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if problems is not None:
                problems.append(f"The hourly summary {path.parent.name} cannot be read.")
            continue
        if isinstance(summary, dict):
            found.append(summary)
    return sorted(found, key=lambda s: _time(s.get("started_at")) or pd.Timestamp(0, tz="UTC"))


def read_hopsworks():
    """The agent tables from Hopsworks (read only, through get_feature_group: a missing table is not created).
    Returns Records; a table that does not exist yet is simply empty."""
    from src.agents.storage import read_fg_if_exists

    records = Records(origin="hopsworks")
    for kind, (_, table, _, _) in TABLES.items():
        for attempt in (1, 2):  # the first query of a session often times out (cold start)
            try:
                frame = read_fg_if_exists(table)
                break
            except Exception as error:
                print(f"[WARNING] Dashboard: could not read {table} (attempt {attempt}): {type(error).__name__}")
        else:
            records.problems.append(f"The Hopsworks table {table} could not be read.")
            continue
        records.frames[kind] = normalize(kind, frame)
        records.found.add(kind)
    return records


def merge(local, remote):
    """Local and Hopsworks records together, one row per id (the same run is often in both)."""
    merged = Records(origin="local+hopsworks", hourly=local.hourly, problems=local.problems + remote.problems,
                     found=local.found | remote.found)
    for kind in TABLES:
        parts = [r.frames[kind] for r in (local, remote) if kind in r.frames and len(r.frames[kind])]
        if parts:
            merged.frames[kind] = normalize(kind, pd.concat(parts, ignore_index=True))
    return merged


def until(records, now):
    """Only what had been recorded at `now`: a replay must not show the future."""
    now = pd.Timestamp(now)
    kept = Records(origin=records.origin, problems=list(records.problems), found=set(records.found))
    kept.frames = {kind: f[f["timestamp"] <= now].reset_index(drop=True) for kind, f in records.frames.items()}
    kept.hourly = [h for h in records.hourly if (_time(h.get("started_at")) or now) <= now]
    return kept


def read_hopsworks_safely():
    """read_hopsworks() with the dashboard's time limit. Raises data.SourceUnavailable with a safe message."""
    from dashboard.data import SourceUnavailable, describe_failure, with_deadline
    from src.utils.config import HOPSWORKS_API_KEY

    if not HOPSWORKS_API_KEY:
        raise SourceUnavailable("no Hopsworks API key is configured")
    try:
        return with_deadline("records", read_hopsworks)
    except SourceUnavailable:
        raise
    except Exception as error:
        print(f"[WARNING] Dashboard: Hopsworks records failed: {type(error).__name__}")
        raise SourceUnavailable(describe_failure(error)) from error


def for_view(view, local=read_local, remote=read_hopsworks_safely):
    """The records that belong to a screen: invented ones for the demo, the saved logs for saved data and replays,
    and in live mode also the Hopsworks tables. Never raises: a missing source becomes a sentence in `problems`."""
    from dashboard import demo
    from dashboard.data import SourceUnavailable

    if view.source == "demo":
        return until(demo.demo_records(), view.now)
    try:
        found = local()
    except Exception as error:  # a broken folder must not stop the page
        print(f"[WARNING] Dashboard: saved records failed: {type(error).__name__}")
        found = Records(problems=["The saved records on this computer cannot be read."])
    found = replace(found, problems=list(found.problems))   # never change the caller's (cached) object
    if view.source == "live":
        try:
            found = merge(found, remote())
        except SourceUnavailable as error:
            found.problems.append(f"The agent tables in Hopsworks could not be read ({error}). Only the records saved "
                                  "on this computer are shown, so published alerts and reports are missing.")
    return until(found, view.now)
