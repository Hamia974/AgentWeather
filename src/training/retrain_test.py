"""Day 21 offline checks for the retraining controller (src/training/retrain.py).
No API or Hopsworks calls; everything is written to temporary folders.
Run: python -m src.training.retrain_test
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.data import TrainingDataError
from src.training.retrain import (MIN_NEW_LIVE_HOURS, champion_data_end, check_eligibility, last_training_run,
                                  read_local_records, retrain_enabled, run_retraining)

NOW = pd.Timestamp("2026-12-20 12:00", tz="UTC")
REPORT = {"rows": 5000, "placeholder_rows_dropped": 0, "max_gap_hours": 1.0}


def ctx(**changes):
    base = {"enabled": True, "request_time": NOW - pd.Timedelta(hours=2), "request_known": True,
            "last_run": None, "history_known": True, "data_error": None, "data_report": REPORT,
            "champions_error": None, "champion_end": NOW - pd.Timedelta(days=20),
            "new_live_hours": MIN_NEW_LIVE_HOURS}
    base.update(changes)
    return base


def blocking(c, trigger="drift"):
    return check_eligibility(c, trigger, NOW)["blocking"]


# 1. the switch: off unless RETRAIN_ENABLED is true
assert retrain_enabled({}) is False and retrain_enabled({"RETRAIN_ENABLED": "false"}) is False
assert retrain_enabled({"RETRAIN_ENABLED": "true"}) is True and retrain_enabled({"RETRAIN_ENABLED": " TRUE "}) is True
print("[ok] retraining switch is off by default")

# 2. eligibility rules for the drift trigger
assert blocking(ctx()) == []
assert blocking(ctx(enabled=False)) == ["enabled"]
assert blocking(ctx(request_time=None)) == ["drift_request"]
assert blocking(ctx(request_known=False)) == ["drift_request"]
assert blocking(ctx(request_time=NOW - pd.Timedelta(hours=30))) == ["drift_request"]            # stale request
assert blocking(ctx(last_run=NOW - pd.Timedelta(hours=30), request_time=NOW - pd.Timedelta(hours=31))) == ["drift_request"]  # already handled
assert blocking(ctx(last_run=NOW - pd.Timedelta(hours=5))) == ["cooldown"]                       # newer request, but < 24 h
assert blocking(ctx(history_known=False)) == ["cooldown"]                                       # unknown history: no run
assert blocking(ctx(data_error="training data failed validation: too few rows")) == ["training_data"]
assert blocking(ctx(champions_error="registry offline")) == ["champions"]
assert blocking(ctx(new_live_hours=MIN_NEW_LIVE_HOURS - 1)) == ["new_live_data"]
assert blocking(ctx(new_live_hours=None)) == ["new_live_data"]
print("[ok] drift-trigger eligibility")

# 3. manual trigger: no request or switch needed; live-data check is advisory; safety checks still block
assert blocking(ctx(enabled=False, request_time=None), "manual") == []
result = check_eligibility(ctx(enabled=False, new_live_hours=3), "manual", NOW)
assert result["eligible"] and any(c["name"] == "new_live_data" and not c["ok"] and not c["required"] for c in result["checks"])
assert blocking(ctx(last_run=NOW - pd.Timedelta(hours=1)), "manual") == ["cooldown"]
assert blocking(ctx(data_error="bad"), "manual") == ["training_data"]
print("[ok] manual-trigger eligibility")

# 4. helpers: champions' data end (Day 20 manifest or older text), last training run
old = {"info": {"val_range": "2026-11-20 to 2026-12-03"}}
new = {"info": {"manifest": {"val_range": ["2026-11-25 00:00:00+00:00", "2026-12-05 07:00:00+00:00"]}}}
assert champion_data_end({"temp": old}) == pd.Timestamp("2026-12-03 23:00", tz="UTC")
assert champion_data_end({"temp": old, "aqi": new, "uv_index": None}) == pd.Timestamp("2026-12-05 07:00", tz="UTC")
assert champion_data_end({}) is None
records = [{"started_at": "2026-12-18 10:00:00+00:00", "mode": "plan", "trained": False},
           {"started_at": "2026-12-17 10:00:00+00:00", "mode": "train", "trained": True},
           {"started_at": "2026-12-19 10:00:00+00:00", "mode": "register", "trained": False}]  # failed before training
assert last_training_run(records) == pd.Timestamp("2026-12-17 10:00", tz="UTC")
assert last_training_run([]) is None
print("[ok] helpers")


# ---------- the controller with fake services ----------
class Fake:
    def __init__(self, **kw):
        self.calls = []
        self.request = kw.get("request", (NOW - pd.Timedelta(hours=1), True))
        self.history = kw.get("history", ([], True))
        self.data_error = kw.get("data_error")
        self.champions_error = kw.get("champions_error")
        self.live = kw.get("live", MIN_NEW_LIVE_HOURS + 10)
        self.train_error = kw.get("train_error")
        self.decisions = kw.get("decisions", [{"metric": "temp", "candidate": "ridge", "candidate_rmse": 1.0,
                                               "champion_version": 1, "champion_rmse": 1.2, "beats_naive": True,
                                               "action": "registered", "new_version": 2, "verified": True,
                                               "reason": "better on validation"}])
        self.upload_error = kw.get("upload_error")
        self.uploaded = []

    def read_request(self):
        self.calls.append("read_request")
        return self.request

    def read_history(self, log_dir):
        return self.history

    def load_data(self):
        if self.data_error:
            raise TrainingDataError(self.data_error)
        return ("frame", REPORT)

    def load_champions(self):
        if self.champions_error:
            raise ConnectionError(self.champions_error)
        return {"temp": {"info": {"val_range": "2026-11-20 to 2026-12-03"}}}

    def count_live_hours(self, since, now):
        return self.live

    def train(self, data, run_dir):
        self.calls.append("train")
        if self.train_error:
            raise RuntimeError(self.train_error)
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return {"manifest": {"seed": 42}}

    def compare(self, data, run_dir, register, min_gain):
        self.calls.append(f"compare(register={register})")
        rows = [dict(d) for d in self.decisions]
        if not register:
            for r in rows:
                if r["action"] == "registered":
                    r.update(action="would register", new_version=None, verified=None)
        return rows

    def upload(self, frame):
        if self.upload_error:
            raise ConnectionError(self.upload_error)
        self.uploaded.append(frame)


def go(fake, **kw):
    tmp = Path(tempfile.mkdtemp())
    kw.setdefault("enabled", False)
    record = run_retraining(fake, now=NOW, candidates_dir=tmp / "candidates", log_dir=tmp / "logs", run_id="t1", **kw)
    return record, tmp


# 5. default: drift trigger, plan mode, switch off -> not eligible, nothing trained or uploaded
fake = Fake()
record, tmp = go(fake)
assert record["status"] == "not_eligible" and "train" not in fake.calls and not fake.uploaded
assert [c["name"] for c in record["checks"] if not c["ok"]] == ["enabled"]
assert not (tmp / "candidates").exists()
saved = read_local_records(tmp / "logs")
assert len(saved) == 1 and saved[0]["status"] == "not_eligible" and saved[0]["trained"] is False
print("[ok] disabled by default: plan only, nothing trained")

# 6. eligible plan run: still no training
fake = Fake()
record, _ = go(fake, enabled=True)
assert record["status"] == "eligible_plan_only" and "train" not in fake.calls
print("[ok] eligible plan run trains nothing")

# 7. train mode: candidates trained in an isolated folder and compared; nothing registered or uploaded
fake = Fake()
record, tmp = go(fake, trigger="manual", mode="train")
assert fake.calls == ["train", "compare(register=False)"] and not fake.uploaded
assert record["status"] == "candidates_compared" and record["trained"] is True
assert record["decisions"][0]["action"] == "would register" and record["decisions"][0]["new_version"] is None
assert record["candidates_dir"].endswith("candidates/t1")
assert json.loads((tmp / "candidates" / "t1" / "retrain_record.json").read_text())["status"] == "candidates_compared"
assert "read_request" not in fake.calls                                       # a manual run needs no drift request
print("[ok] train mode compares without registering")

# 8. register mode: winners registered and verified, record uploaded
fake = Fake()
record, _ = go(fake, trigger="drift", mode="register", enabled=True)
assert record["status"] == "registered" and record["decisions"][0]["new_version"] == 2 and len(fake.uploaded) == 1
row = fake.uploaded[0].iloc[0]
assert row["registered"] == "temp:v2" and row["trained"] and row["mode"] == "register"
print("[ok] register mode")

# 9. nothing better -> no_improvement; a failed verification is reported as a failure
fake = Fake(decisions=[{"metric": "temp", "candidate": "ridge", "candidate_rmse": 1.3, "champion_version": 1,
                        "champion_rmse": 1.2, "beats_naive": True, "action": "kept current champion",
                        "new_version": None, "verified": None, "reason": "not better than the current champion"}])
assert go(fake, trigger="manual", mode="register")[0]["status"] == "no_improvement"
bad = dict(Fake().decisions[0], verified=False, reason="better on validation; VERIFICATION FAILED: x")
assert go(Fake(decisions=[bad]), trigger="manual", mode="register")[0]["status"] == "verification_failed"
print("[ok] no improvement / verification failure")

# 10. failures: ineligible data or champions block training; a training error stops before comparing
for fake in (Fake(data_error="too few rows"), Fake(champions_error="registry offline")):
    record, _ = go(fake, trigger="manual", mode="register")
    assert record["status"] == "not_eligible" and "train" not in fake.calls
fake = Fake(train_error="disk full")
record, _ = go(fake, trigger="manual", mode="register")
assert record["status"] == "failed" and record["stage"] == "train" and "disk full" in record["error"]
assert fake.calls == ["train"] and record["decisions"] == [] and len(fake.uploaded) == 1   # the failure is recorded
print("[ok] failure handling")

# 11. an upload failure is recorded locally, not hidden
fake = Fake(upload_error="Kafka timeout")
record, tmp = go(fake, trigger="manual", mode="register")
assert record["uploaded"] is False and "Kafka timeout" in record["upload_error"]
assert read_local_records(tmp / "logs")[0]["upload_error"].startswith("ConnectionError")
print("[ok] upload failure recorded")

# 12. cooldown from history and unknown history
fake = Fake(history=([{"started_at": str(NOW - pd.Timedelta(hours=3)), "mode": "train", "trained": True}], True))
assert go(fake, trigger="manual", mode="train")[0]["status"] == "not_eligible" and "train" not in fake.calls
fake = Fake(history=([], False))
assert go(fake, trigger="manual", mode="train")[0]["status"] == "not_eligible"
print("[ok] cooldown")

# ---------- 13. real training + comparison on synthetic data, local registry, temp folders ----------
from src.features.targets import TARGET_COLUMNS
from src.training.champions import METRICS
from src.training.data import feature_columns
from src.training.registry import LocalRegistry
from src.training.retrain import Services

rng = np.random.default_rng(1)
cols, n = feature_columns(), 1100
idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
frame = pd.DataFrame(rng.normal(size=(n, len(cols) + len(TARGET_COLUMNS))), index=idx, columns=cols + TARGET_COLUMNS)
frame["is_raining"] = (rng.random(n) < 0.2).astype(float)
frame["target_rain_24h"] = (rng.random(n) < 0.2).astype(float)


class OfflineServices(Services):
    """The real train/compare code; only the inputs are synthetic and the registry is a temp folder."""
    def __init__(self, root):
        super().__init__(offline=True, local=True)
        self._registry = LocalRegistry(root)

    def load_data(self):
        return frame, {"rows": n, "placeholder_rows_dropped": 0, "max_gap_hours": 1.0}

    def count_live_hours(self, since, now):
        return None

    def read_request(self):
        raise AssertionError("an offline test must not read Hopsworks")

    def read_history(self, log_dir):
        return [], True  # a fresh registry has no earlier runs (the cooldown is tested above)

    def upload(self, frame):  # never Hopsworks in a test
        self.uploaded = frame


root = Path(tempfile.mkdtemp())
record, tmp = go(OfflineServices(root / "registry"), trigger="manual", mode="register")
assert record["status"] == "registered", record
assert {d["metric"] for d in record["decisions"]} == set(METRICS)
assert all(d["action"] == "registered" and d["verified"] is True for d in record["decisions"])   # no champions yet
run_dir = tmp / "candidates" / "t1"
assert (run_dir / "training_manifest.json").exists() and (run_dir / "registry_decisions.md").exists()
assert (run_dir / "training_results.md").exists() and (run_dir / "ridge_temp.joblib").exists()
assert record["manifest"]["seed"] == 42
print("[ok] real train + register into an empty local registry")

services = OfflineServices(root / "registry")
frame_row = __import__("src.training.retrain", fromlist=["record_frame"]).record_frame(record)
assert {"timestamp", "run_id", "registered"} <= set(frame_row.columns) and str(frame_row["timestamp"].dt.tz) == "UTC"

# a second run on the same data: every candidate scores the same as its champion (to float noise).
# Random Forest uses all CPU cores, so its sums can differ in the last digit (Day 20), and the unchanged
# strict rule ("better" = lower RMSE) may then register a copy. --min-gain is the existing guard for that.
record, _ = go(OfflineServices(root / "registry"), trigger="manual", mode="register")
assert all(abs(d["candidate_rmse"] - d["champion_rmse"]) <= 1e-9 * max(1.0, d["champion_rmse"]) for d in record["decisions"])
assert all(d["action"] in ("kept current champion", "registered") for d in record["decisions"])
record, _ = go(OfflineServices(root / "registry"), trigger="manual", mode="register", min_gain=0.001)
assert record["status"] == "no_improvement", record["status"]
assert all(d["action"] == "kept current champion" for d in record["decisions"])
print("[ok] same-data rerun: equal scores; with --min-gain 0.001 every champion is kept")

# ---------- 14. the command line (Day 23): plan is the default, registration needs both flags ----------
import src.training.retrain as rt

modes = []


def fake_run(services, trigger, mode, min_gain=0.0):
    modes.append((trigger, mode, min_gain))
    return {"run_id": "t", "trigger": trigger, "mode": mode, "checks": [], "decisions": [], "status": status,
            "error": None, "candidates_dir": None}


rt.run_retraining, rt.set_github_output = fake_run, lambda record: None
status = "not_eligible"
assert rt.main([]) == 0 and modes[-1] == ("drift", "plan", 0.0)
assert rt.main(["--trigger", "manual", "--execute"]) == 0 and modes[-1][:2] == ("manual", "train")
rt.main(["--execute", "--register", "--min-gain", "0.001"])
assert modes[-1] == ("drift", "register", 0.001)
count = len(modes)
try:
    rt.main(["--register"])                                   # alone it is refused before anything runs
    raise AssertionError("--register was accepted without --execute")
except SystemExit as error:
    assert error.code == 2 and len(modes) == count
for status in ("failed", "verification_failed"):
    assert rt.main([]) == 1
print("[ok] command line")

print("All retraining checks passed.")
