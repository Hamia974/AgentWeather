"""Day 22: the hourly run, in a fixed order, with retries, timeouts and logs.

The GitHub Actions workflow (.github/workflows/hourly_pipeline.yml) calls only this module, so
the order and the safety rules live in Python, where they are tested offline (hourly_test.py).

Order (each stage is a separate `python -m` process, so one crash cannot corrupt the next):
  1. preflight   the required secrets are present (names only; values are never printed)
  2. fill_gaps   recover hours that missed runs left empty (the last 48 h), BEFORE the pipeline
  3. collect     run_pipeline for the current hour (--wait --keep-existing --require-live)
  4. agents      the LangGraph run: forecast -> record_forecast (the only ledger writer) -> alert
                 -> report -> drift, with an incremental feature read (no full-table download)
  5. retrain_plan  only when the drift step requested retraining: retrain.py in PLAN mode
                 (RETRAIN_ENABLED stays off; this module never passes --execute or --register)

run_forecast is not a separate stage: the graph's forecast and record_forecast nodes do the same
work, and the ledger must have one writer per hour (CLAUDE.md: "Do not run both for the same hour").

Modes (GitHub repository variable AGENTWEATHER_MODE, or the manual run's input):
  off       nothing runs (the default while the variable is unset)
  dry-run   reads only: fill_gaps plan, fetch only, graph --dry-run
  collect   writes DATA: fill_gaps --apply, run_pipeline; the graph still runs --dry-run
  live      as collect, and the graph writes (ledger, alerts, report, logs, drift log)

Retries: a stage is retried (up to its attempts, with a growing wait) only when it failed with a
temporary error (timeout, connection, 429/5xx, Hopsworks "Deadline Exceeded", Kafka, no live
source answered). The live graph is never retried, because alerts and reports must not be sent twice.
A stage whose inputs failed is skipped, and the run exits with code 1 so the failure is visible.

Run:  python -m src.workflow.hourly --mode dry-run
      python -m src.workflow.hourly --mode off --plan     (print the stages, run nothing)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MODES = ("off", "dry-run", "collect", "live")
MODE_VARIABLE = "AGENTWEATHER_MODE"
LOG_ROOT = Path("logs/hourly")

# Names only. The values come from GitHub repository secrets (or .env locally).
SECRETS_BY_STAGE = {
    "fill_gaps": ["HOPSWORKS_API_KEY"],
    "collect": ["HOPSWORKS_API_KEY", "OPENWEATHER_API_KEY", "AQICN_API_KEY"],
    "agents": ["HOPSWORKS_API_KEY"],
    "retrain_plan": ["HOPSWORKS_API_KEY"],
}
OPTIONAL_SECRETS = ["GROQ_API_KEY", "HOPSWORKS_PROJECT", "GROQ_MODEL", "ALERT_WEBHOOK_URL"]
SECRET_NAMES = sorted({n for names in SECRETS_BY_STAGE.values() for n in names} | set(OPTIONAL_SECRETS))

TRANSIENT_PATTERNS = [
    r"timed? ?out", r"timeout", r"deadline exceeded", r"connection (reset|refused|aborted|error)",
    r"connectionerror", r"temporar(y|ily)", r"\b(429|502|503|504)\b", r"too many requests",
    r"service unavailable", r"bad gateway", r"rpc", r"kafka", r"source unavailable",
    r"max retries exceeded", r"remote end closed", r"name resolution",
]


@dataclass
class Stage:
    name: str
    argv: list
    attempts: int = 1          # total tries for a temporary error
    timeout_s: int = 900
    needs: list = field(default_factory=list)  # stages that must have succeeded first
    when_requested: bool = False                # only run if the drift step requested retraining


def build_stages(mode, use_llm=True, gap_hours=48, report_dir=None):
    """The stages for a mode. Pure function (tested offline). report_dir: where fill_gaps writes its
    report (the run's log folder), so the hand-kept docs/gap_recovery_report.md is not overwritten."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if mode == "off":
        return []
    py = [sys.executable, "-m"]
    writes_data = mode in ("collect", "live")
    fill = py + ["src.features.fill_gaps", "--hours", str(gap_hours)] + (["--apply"] if writes_data else [])
    if report_dir is not None:
        fill += ["--report", str(Path(report_dir) / "gap_recovery_report.md")]
    collect = (py + ["src.features.run_pipeline", "--wait", "--keep-existing", "--require-live"] if writes_data
               else py + ["src.features.fetch_data"])
    graph = py + ["src.agents.graph", "--incremental"] + ([] if mode == "live" else ["--dry-run"])
    if not use_llm:
        graph.append("--no-llm")
    return [
        # fill_gaps re-plans from the current table state and inserts only missing keys: safe to retry
        Stage("fill_gaps", fill, attempts=3, timeout_s=1200),
        # with --keep-existing a retry never overwrites the hour the first try saved
        Stage("collect", collect, attempts=3, timeout_s=900),
        # the graph runs even if fill_gaps/collect failed: its freshness check (stale_data) then
        # skips alerts and the report instead of publishing an old forecast as new
        Stage("agents", graph, attempts=1 if mode == "live" else 2, timeout_s=1500),
        Stage("retrain_plan", py + ["src.training.retrain"], attempts=1, timeout_s=1200,
              needs=["agents"], when_requested=True),
    ]


def is_transient(output):
    text = (output or "").lower()
    return any(re.search(p, text) for p in TRANSIENT_PATTERNS)


def redact(text, env=None):
    """Replace any secret value that appears in captured output (logs are kept as artifacts)."""
    env = env if env is not None else os.environ
    for name in SECRET_NAMES:
        value = env.get(name)
        if value and len(value) >= 6:
            text = text.replace(value, f"***{name}***")
    return text


def missing_secrets(stages, env=None):
    env = env if env is not None else os.environ
    needed = sorted({n for s in stages for n in SECRETS_BY_STAGE.get(s.name, [])})
    return [n for n in needed if not env.get(n)]


def run_command(argv, timeout_s, env):
    """Runs one process. Returns (exit code, combined output). A timeout gives code 124."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env,
                              encoding="utf-8", errors="replace")
        return done.returncode, (done.stdout or "") + (done.stderr or "")
    except subprocess.TimeoutExpired as error:
        out = error.stdout or ""
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        return 124, out + f"\n[TIMEOUT] stage stopped after {timeout_s} s (timed out)"


def read_outputs(path):
    """key=value lines written to a GITHUB_OUTPUT-style file."""
    out = {}
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                out[key.strip()] = value.strip()
    return out


def run_hourly(mode, run_command=run_command, sleep=time.sleep, env=None, log_root=LOG_ROOT,
               use_llm=None, retry_wait_s=30, run_id=None, gap_hours=48):
    """Runs every stage and returns the summary dict (also saved as JSON and markdown)."""
    env = dict(env if env is not None else os.environ)
    for name in SECRET_NAMES:  # an unset GitHub secret arrives as "", which would hide code defaults
        if env.get(name, None) == "":
            del env[name]
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(log_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if use_llm is None:
        use_llm = bool(env.get("GROQ_API_KEY"))
    stages = build_stages(mode, use_llm, gap_hours, report_dir=run_dir)
    summary = {"run_id": run_id, "mode": mode, "started_at": datetime.now(timezone.utc).isoformat(),
               "use_llm": use_llm, "stages": [], "status": "ok"}

    missing = missing_secrets(stages, env)
    summary["stages"].append({"name": "preflight", "status": "failed" if missing else "ok", "attempts": 1,
                              "detail": f"missing secrets: {', '.join(missing)}" if missing else
                              f"{len(stages)} stages; LLM {'on' if use_llm else 'off: template text'}"
                              + ("" if use_llm or env.get("GROQ_API_KEY") else " (no GROQ_API_KEY)")})
    if missing:
        print(f"[ERROR] Missing required secrets (names only): {', '.join(missing)}. Nothing was run.")
        summary["status"] = "failed"
        return finish(summary, run_dir)

    outputs_file = run_dir / "graph_outputs.txt"
    results = {}
    for stage in stages:
        record = {"name": stage.name, "command": " ".join(Path(a).name if i == 0 else a for i, a in enumerate(stage.argv)),
                  "attempts": 0, "status": None, "exit_code": None, "detail": ""}
        blocked = [n for n in stage.needs if results.get(n) != "ok"]
        if blocked:
            record.update(status="skipped", detail=f"needs {', '.join(blocked)}")
        elif stage.when_requested and read_outputs(outputs_file).get("retrain") != "true":
            record.update(status="not_needed", detail="the drift step did not request retraining")
        else:
            stage_env = dict(env)
            if stage.name == "agents":  # the drift step writes retrain=true/false here
                stage_env["GITHUB_OUTPUT"] = str(outputs_file)
            for attempt in range(1, stage.attempts + 1):
                record["attempts"] = attempt
                code, output = run_command(stage.argv, stage.timeout_s, stage_env)
                output = redact(output, env)
                with open(run_dir / f"{stage.name}.log", "a", encoding="utf-8") as file:
                    file.write(f"===== attempt {attempt}, exit code {code} =====\n{output}\n")
                record["exit_code"] = code
                if code == 0:
                    record["status"] = "ok"
                    break
                transient = is_transient(output) or code == 124
                tail = [l for l in output.strip().splitlines() if l.strip()][-1:] or [""]
                record["detail"] = f"exit {code}{' (temporary error)' if transient else ''}: {tail[0][:300]}"
                print(f"[WARNING] {stage.name} attempt {attempt}/{stage.attempts} failed: {record['detail']}")
                if not transient or attempt == stage.attempts:
                    record["status"] = "failed"
                    break
                sleep(retry_wait_s * attempt)
        results[stage.name] = record["status"]
        summary["stages"].append(record)
        print(f"[{record['status'].upper()}] {stage.name} ({record['attempts']} attempt(s)) {record['detail']}")

    summary["drift_outputs"] = read_outputs(outputs_file)
    if any(s["status"] == "failed" for s in summary["stages"]):
        summary["status"] = "failed"
    return finish(summary, run_dir)


def summary_markdown(summary):
    lines = [f"## Hourly run {summary['run_id']} (mode: {summary['mode']}): **{summary['status']}**", "",
             "| Stage | Status | Attempts | Detail |", "|---|---|---|---|"]
    for s in summary["stages"]:
        detail = str(s.get("detail", "")).replace("|", "/")
        lines.append(f"| {s['name']} | {s['status']} | {s.get('attempts', '-')} | {detail} |")
    if summary.get("drift_outputs"):
        lines += ["", f"Drift outputs: {summary['drift_outputs']}"]
    return "\n".join(lines) + "\n"


def finish(summary, run_dir):
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    (Path(run_dir) / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = summary_markdown(summary)
    (Path(run_dir) / "summary.md").write_text(text, encoding="utf-8")
    step_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as file:
            file.write(text)
    print(text)
    return summary


def resolve_mode(cli_mode=None, env=None):
    env = env if env is not None else os.environ
    mode = (cli_mode or env.get(MODE_VARIABLE) or "off").strip().lower()
    if mode not in MODES:
        raise ValueError(f"{MODE_VARIABLE}={mode!r} is not one of {MODES}")
    return mode


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hourly AgentWeather run (Day 22)")
    parser.add_argument("--mode", choices=MODES, help=f"default: ${MODE_VARIABLE}, else off")
    parser.add_argument("--plan", action="store_true", help="print the stages and exit")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--gap-hours", type=int, default=48)
    args = parser.parse_args(argv)
    from dotenv import load_dotenv

    load_dotenv()  # local runs read .env (never overrides variables already set, e.g. GitHub secrets)
    mode = resolve_mode(args.mode)
    if args.plan:
        for s in build_stages(mode, not args.no_llm, args.gap_hours):
            print(f"{s.name:<13} attempts={s.attempts} timeout={s.timeout_s}s  {' '.join(s.argv[1:])}")
        return 0
    if mode == "off":
        print(f"[INFO] Mode is 'off' ({MODE_VARIABLE} not set): nothing to do.")
        return 0
    summary = run_hourly(mode, use_llm=False if args.no_llm else None, gap_hours=args.gap_hours)
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
