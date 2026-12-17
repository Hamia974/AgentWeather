"""Day 22 offline checks: the hourly runner, the workflow file, the run_pipeline safety flags and the
incremental feature cache. No API or Hopsworks calls; files go to temporary folders.
Run: python -m src.workflow.hourly_test
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from src.workflow.hourly import (MODES, SECRET_NAMES, build_stages, is_transient, missing_secrets, redact,
                                 resolve_mode, run_hourly)

ENV = {"HOPSWORKS_API_KEY": "hw-secret-value-123", "OPENWEATHER_API_KEY": "ow-secret-value-456",
       "AQICN_API_KEY": "aq-secret-value-789", "GROQ_API_KEY": "gq-secret-value-000"}


def args_of(stage):
    return " ".join(stage.argv[2:])  # without "python -m"


# 1. stages per mode
assert build_stages("off") == []
for mode in MODES[1:]:
    names = [s.name for s in build_stages(mode)]
    assert names == ["fill_gaps", "collect", "agents", "retrain_plan"], names
dry = {s.name: s for s in build_stages("dry-run")}
assert "--apply" not in args_of(dry["fill_gaps"]) and args_of(dry["collect"]) == "src.features.fetch_data"
assert "--dry-run" in args_of(dry["agents"]) and "--incremental" in args_of(dry["agents"])
collect = {s.name: s for s in build_stages("collect")}
assert "--apply" in args_of(collect["fill_gaps"])
assert args_of(collect["collect"]) == "src.features.run_pipeline --wait --keep-existing --require-live"
assert "--dry-run" in args_of(collect["agents"])                                    # agents write only in live
live = {s.name: s for s in build_stages("live")}
assert "--dry-run" not in args_of(live["agents"]) and live["agents"].attempts == 1  # never retried when it writes
assert "--no-llm" in args_of(build_stages("live", use_llm=False)[2])
for mode in MODES:
    for s in build_stages(mode):
        assert "--execute" not in s.argv and "--register" not in s.argv              # retraining never runs here
        assert "src.forecast.run_forecast" not in s.argv                              # one ledger writer: the graph
assert args_of(live["retrain_plan"]) == "src.training.retrain" and live["retrain_plan"].when_requested
order = [s.name for s in build_stages("live")]
assert order.index("fill_gaps") < order.index("collect") < order.index("agents")      # recovery BEFORE the pipeline
try:
    build_stages("everything")
    raise AssertionError("unknown mode accepted")
except ValueError:
    pass
with_report = build_stages("collect", report_dir="logs/hourly/r1")[0].argv
assert with_report[-2:] == ["--report", str(Path("logs/hourly/r1") / "gap_recovery_report.md")]
print("[ok] stages and order per mode")

# 2. temporary vs permanent errors
for text in ("ReadTimeout: HTTPSConnectionPool", "grpc: Deadline Exceeded", "HTTP 503 Service Unavailable",
             "429 Too Many Requests", "KafkaException: Local: Message timed out", "SourceUnavailable: source unavailable",
             "ConnectionError: Max retries exceeded", "RPC listener disconnected"):
    assert is_transient(text), text
for text in ("ValueError: Refusing to overwrite 3 existing raw hour(s)", "KeyError: 'aqi'",
             "RuntimeError: Live observations changed during gap recovery", ""):
    assert not is_transient(text), text
print("[ok] temporary-error detection")

# 3. secrets: names only, values redacted from logs, missing ones stop the run
assert redact("key=hw-secret-value-123 ok", ENV) == "key=***HOPSWORKS_API_KEY*** ok"
assert set(ENV) <= set(SECRET_NAMES)
assert missing_secrets(build_stages("dry-run"), {}) == ["AQICN_API_KEY", "HOPSWORKS_API_KEY", "OPENWEATHER_API_KEY"]
assert missing_secrets(build_stages("live"), ENV) == []
print("[ok] secrets")

# 4. mode resolution: off unless set
assert resolve_mode(None, {}) == "off" and resolve_mode(None, {"AGENTWEATHER_MODE": " Live "}) == "live"
assert resolve_mode("dry-run", {"AGENTWEATHER_MODE": "live"}) == "dry-run"
try:
    resolve_mode(None, {"AGENTWEATHER_MODE": "on"})
    raise AssertionError("bad mode accepted")
except ValueError:
    pass
print("[ok] mode resolution")


# ---------- 5. the runner with a fake process launcher ----------
class FakeRunner:
    def __init__(self, script):
        self.script = script  # stage module -> list of (code, output); last one repeats
        self.calls = []

    def __call__(self, argv, timeout_s, env):
        module = argv[2]
        self.calls.append((module, env))
        replies = self.script.get(module, [(0, "fine")])
        code, out = replies[min(sum(1 for m, _ in self.calls if m == module) - 1, len(replies) - 1)]
        if callable(out):
            out = out(env)
        return code, out


def drift_says(flag):
    def write(env):
        Path(env["GITHUB_OUTPUT"]).write_text(f"retrain={flag}\n", encoding="utf-8")
        return "graph ok"
    return write


def go(mode, script, env=ENV, **kw):
    runner, sleeps, root = FakeRunner(script), [], Path(tempfile.mkdtemp())
    summary = run_hourly(mode, run_command=runner, sleep=sleeps.append, env=dict(env), log_root=root,
                         run_id="r1", retry_wait_s=1, **kw)
    status = {s["name"]: s["status"] for s in summary["stages"]}
    return summary, status, runner, sleeps, root / "r1"


# all good, drift did not request retraining
summary, status, runner, sleeps, run_dir = go("live", {"src.agents.graph": [(0, drift_says("false"))]})
assert summary["status"] == "ok" and status == {"preflight": "ok", "fill_gaps": "ok", "collect": "ok",
                                                "agents": "ok", "retrain_plan": "not_needed"}
assert [m for m, _ in runner.calls] == ["src.features.fill_gaps", "src.features.run_pipeline", "src.agents.graph"]
assert (run_dir / "summary.json").exists() and (run_dir / "agents.log").exists() and not sleeps
assert json.loads((run_dir / "summary.json").read_text())["drift_outputs"] == {"retrain": "false"}
print("[ok] normal run")

# drift requested retraining -> plan only
summary, status, runner, _, _ = go("live", {"src.agents.graph": [(0, drift_says("true"))]})
assert status["retrain_plan"] == "ok" and runner.calls[-1][0] == "src.training.retrain"
print("[ok] retrain plan only when requested")

# a temporary error is retried with a growing wait; a permanent one is not
summary, status, runner, sleeps, run_dir = go("collect", {"src.features.run_pipeline": [
    (1, "SourceUnavailable: source unavailable: no live source answered"), (0, "[OK] Saved hour")]})
assert status["collect"] == "ok" and summary["stages"][2]["attempts"] == 2 and sleeps == [1]
assert "attempt 1, exit code 1" in (run_dir / "collect.log").read_text()
summary, status, runner, sleeps, _ = go("collect", {"src.features.fill_gaps": [(1, "ValueError: Refusing to overwrite")]})
assert status["fill_gaps"] == "failed" and summary["stages"][1]["attempts"] == 1 and not sleeps
assert status["collect"] == "ok" and status["agents"] == "ok"      # later stages still run (graph checks freshness)
assert summary["status"] == "failed"                               # ... but the run is reported as failed
print("[ok] retries: temporary only")

# retries stop at the limit; a timeout (code 124) counts as temporary
summary, status, _, sleeps, _ = go("collect", {"src.features.run_pipeline": [(1, "ReadTimeout")]})
assert status["collect"] == "failed" and summary["stages"][2]["attempts"] == 3 and sleeps == [1, 2]
summary, status, _, sleeps, _ = go("dry-run", {"src.agents.graph": [(124, "[TIMEOUT]"), (0, "ok")]})
assert status["agents"] == "ok" and sleeps == [1]
print("[ok] retry limit and timeouts")

# the live graph is not retried even on a temporary error; a failed graph skips the retrain plan
summary, status, runner, sleeps, _ = go("live", {"src.agents.graph": [(1, "ConnectionError: Kafka")]})
assert status["agents"] == "failed" and status["retrain_plan"] == "skipped" and not sleeps
assert sum(1 for m, _ in runner.calls if m == "src.agents.graph") == 1
print("[ok] live graph not retried")

# missing secrets: nothing runs; secret values never reach the logs
summary, status, runner, _, _ = go("live", {}, env={"GROQ_API_KEY": "x" * 10})
assert summary["status"] == "failed" and status == {"preflight": "failed"} and runner.calls == []
summary, status, runner, _, run_dir = go("dry-run", {"src.features.fetch_data": [(0, "using hw-secret-value-123")]})
assert "hw-secret-value-123" not in (run_dir / "collect.log").read_text()
assert "***HOPSWORKS_API_KEY***" in (run_dir / "collect.log").read_text()
print("[ok] preflight and redaction")

# empty optional secrets are removed (an unset GitHub secret is ""); LLM off without a Groq key
summary, status, runner, _, _ = go("dry-run", {}, env={**{k: v for k, v in ENV.items() if k != "GROQ_API_KEY"},
                                                     "GROQ_MODEL": "", "GROQ_API_KEY": ""})
assert all("GROQ_MODEL" not in env for _, env in runner.calls) and summary["use_llm"] is False
assert "--no-llm" in [c for c in summary["stages"] if c["name"] == "agents"][0]["command"]
print("[ok] empty secrets dropped, template fallback without Groq")

# ---------- 6. the workflow file ----------
wf_path = Path(".github/workflows/hourly_pipeline.yml")
text = wf_path.read_text(encoding="utf-8")
wf = yaml.safe_load(text)
triggers = wf.get("on", wf.get(True))  # YAML 1.1 reads the key `on` as True
assert triggers["schedule"][0]["cron"] == "7 * * * *" and "workflow_dispatch" in triggers
assert triggers["workflow_dispatch"]["inputs"]["mode"]["default"] == "dry-run"
assert wf["permissions"] == {"contents": "read"}
assert wf["concurrency"]["group"] == "hourly-pipeline" and wf["concurrency"]["cancel-in-progress"] is False
job = wf["jobs"]["hourly"]
assert 0 < job["timeout-minutes"] <= 60 and job["env"]["RETRAIN_ENABLED"] == "false"
assert "vars.AGENTWEATHER_MODE != 'off'" in job["if"]                    # scheduled runs are off until enabled
steps = {s.get("name", s.get("uses")): s for s in job["steps"]}
assert steps["actions/setup-python@v5"]["with"]["python-version"] == "3.12"
assert steps["Install dependencies"]["run"] == "pip install -r requirements-hourly.txt -c constraints.txt"
run_step = steps["Run hourly stages"]
assert run_step["run"].startswith("python -m src.workflow.hourly")
assert steps["Keep logs"]["if"] == "always()"
referenced = set(re.findall(r"secrets\.([A-Z_]+)", text))
assert referenced == set(SECRET_NAMES), referenced                       # every secret by name, nothing else
assert all(v == f"${{{{ secrets.{k} }}}}" for k, v in run_step["env"].items())   # values only from secrets
assert "secrets." not in json.dumps(job["env"])                          # secrets only in the step that needs them
assert "--execute" not in text.replace("never passes --execute", "") and "--register" not in text
print("[ok] workflow file")

# ---------- 7. run_pipeline safety flags (fake fetch and fake Hopsworks) ----------
import src.features.run_pipeline as rp

hour = pd.Timestamp("2026-12-20 10:00", tz="UTC")
calls = {}


def install_fakes(record, history_rows=72):
    rp.fetch_all = lambda: dict(record)
    rp.fuse_record = lambda r: r
    hist_idx = pd.date_range(hour - pd.Timedelta(hours=history_rows), periods=history_rows, freq="h")
    base = rp.to_raw_frame(pd.DataFrame({"timestamp": hist_idx, "aqi": 100.0, "temp": 15.0, "humidity": 80.0,
                                         "wind_speed": 1.0, "wind_dir": 90.0, "precip": 0.0, "uv_index": 1.0}))
    rp.read_raw_history = lambda hours: base
    rp.existing_hours = lambda name, start, end=None: set()
    rp.write_raw = lambda df, wait=False: calls.setdefault("raw", []).append((df, wait))
    rp.write_features = lambda df, wait=False: calls.setdefault("features", []).append((df, wait))


live_record = {"timestamp": hour, "aqi": 120.0, "aqicn_aqi": 120.0, "temp": 14.0, "humidity": 85.0, "wind_speed": 1.2,
               "wind_dir": 80.0, "precip": 0.0, "uv_index": 2.0}
install_fakes(live_record)
rp.run(wait=True, keep_existing=True, require_live=True)
assert len(calls["raw"]) == 1 and calls["raw"][0][1] is True and calls["features"][0][1] is True

calls.clear()
rp.existing_hours = lambda name, start, end=None: {hour}                 # the hour is already saved
rp.run(wait=True, keep_existing=True, require_live=True)
assert "raw" not in calls and len(calls["features"]) == 1                # the stored observation is kept

calls.clear()
install_fakes({"timestamp": hour, "uv_index": 2.0})                     # no live source answered
try:
    rp.run(wait=True, keep_existing=True, require_live=True)
    raise AssertionError("expected SourceUnavailable")
except rp.SourceUnavailable as error:
    assert is_transient(f"{type(error).__name__}: {error}") and not calls

calls.clear()
install_fakes(live_record)
rp.existing_hours = lambda name, start, end=None: (_ for _ in ()).throw(ConnectionError("down"))
try:
    rp.run(wait=True, keep_existing=True)
    raise AssertionError("expected a refusal")
except RuntimeError as error:
    assert "nothing written" in str(error) and not calls                # cannot check -> write nothing
assert rp.has_live_values(pd.DataFrame({"aqicn_aqi": [None], "ow_temp": [15.0]}))
assert not rp.has_live_values(pd.DataFrame({"aqicn_aqi": [None], "ow_temp": [None], "uv_index": [3.0]}))
print("[ok] run_pipeline: wait, keep existing, require live")

# ---------- 8. incremental feature cache ----------
from src.training.data import load_features_incremental

idx = pd.date_range("2026-12-01", periods=200, freq="h", tz="UTC")
table = pd.DataFrame({"aqi": range(200), "aqi_imputed": False}, index=idx).rename_axis("timestamp")
reads = []


def read_all():
    reads.append("all")
    return table.copy()


def read_recent(start):
    reads.append(pd.Timestamp(start))
    return table[table.index >= pd.Timestamp(start)].copy()


folder = Path(tempfile.mkdtemp())
cache = folder / "features_cache.csv"
now = idx[-1] + pd.Timedelta(minutes=30)
df, info = load_features_incremental(cache, now, read_recent=read_recent, read_all=read_all)
assert info["mode"] == "full" and len(df) == 200 and reads == ["all"]
assert (folder / "features_cache.meta.json").exists()

# new hours arrive and an old placeholder (inside the overlap) is recovered
table.loc[idx[-10], "aqi"] = -1.0
new_idx = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=3, freq="h", tz="UTC")
table = pd.concat([table, pd.DataFrame({"aqi": [500, 501, 502], "aqi_imputed": False}, index=new_idx)]).rename_axis("timestamp")
df, info = load_features_incremental(cache, now + pd.Timedelta(hours=3), read_recent=read_recent, read_all=read_all)
assert info["mode"] == "incremental" and reads[-1] == idx[-1] - pd.Timedelta(hours=72)
assert len(df) == 203 and df.loc[idx[-10], "aqi"] == -1.0 and df["aqi"].iloc[-1] == 502
assert info["rows_read"] == 76                                          # 73 overlap rows + 3 new, not 203
assert df.index.is_monotonic_increasing and not df.index.duplicated().any() and str(df.index.tz) == "UTC"
assert df["aqi_imputed"].dtype == bool                                  # the CSV round trip keeps the flags boolean
full = table.copy()
assert (df["aqi"].to_numpy() == full["aqi"].to_numpy()).all()           # same as a full read

# an empty read keeps the cache; an old full read forces a full refresh; broken metadata too
df2, info = load_features_incremental(cache, now + pd.Timedelta(hours=4), read_recent=lambda s: table.iloc[0:0],
                                      read_all=read_all)
assert info["mode"] == "incremental" and len(df2) == 203
_, info = load_features_incremental(cache, now + pd.Timedelta(days=8), read_recent=read_recent, read_all=read_all)
assert info["mode"] == "full"
(folder / "features_cache.meta.json").write_text("not json", encoding="utf-8")
_, info = load_features_incremental(cache, now + pd.Timedelta(days=8), read_recent=read_recent, read_all=read_all)
assert info["mode"] == "full"
print("[ok] incremental feature cache")

# ---------- 9. the hourly path does not import the heavy training/explainability libraries ----------
import subprocess

check = ("import sys\n"
         "import src.workflow.hourly, src.features.fill_gaps, src.features.run_pipeline, src.agents.graph, "
         "src.training.retrain, src.training.select_best, src.training.train_classical\n"
         "heavy = [m for m in ('torch', 'shap', 'lime', 'statsmodels', 'matplotlib') if m in sys.modules]\n"
         "print('HEAVY=' + ','.join(heavy))\n")
out = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True).stdout
assert "HEAVY=\n" in out or out.strip().endswith("HEAVY="), out
print("[ok] requirements-hourly.txt is enough for the hourly imports")

print("All hourly workflow checks passed.")
