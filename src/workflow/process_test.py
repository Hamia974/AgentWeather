"""Day 23 offline checks for the hourly runner with REAL child processes (hourly_test.py fakes them).
The children are tiny inline Python scripts; no project stage is started.
Run: python -m src.workflow.process_test
"""
import json
import os
import sys
import tempfile
from pathlib import Path

from src.workflow import hourly
from src.workflow.hourly import Stage, is_transient, main, run_command, run_hourly

ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
py = lambda code: [sys.executable, "-c", code]

# 1. exit code and both output streams are captured
code, out = run_command(py("import sys; print('to stdout'); print('to stderr', file=sys.stderr); sys.exit(3)"), 60, ENV)
assert code == 3 and "to stdout" in out and "to stderr" in out
code, out = run_command(py("raise ValueError('bad input')"), 60, ENV)
assert code == 1 and "ValueError: bad input" in out and not is_transient(out)
assert run_command(py("print('24 °C')"), 60, ENV) == (0, "24 °C\n")
print("[ok] exit codes and output")

# 2. a stage that hangs is stopped: code 124, what it printed is kept, and it counts as temporary
code, out = run_command(py("import time; print('started', flush=True); time.sleep(60)"), 3, ENV)
assert code == 124 and "started" in out and "[TIMEOUT]" in out and is_transient(out)
print("[ok] timeout")

# 3. what is worth retrying. Hopsworks prints "Connection closed." on every normal exit, so that line
#    must not turn a permanent error into a temporary one (first GitHub collect run, 2026-12-13).
shutdown = "INFO: Closing external client and cleaning up certificates.\nINFO: Connection closed.\n"
assert not is_transient(shutdown)
hudi = ("org.apache.hudi.exception.HoodieUpsertException: Error upserting bucketType UPDATE for partition :0\n"
        "Caused by: java.lang.ArrayIndexOutOfBoundsException: Index 9 out of bounds for length 7\n")
assert not is_transient(hudi + shutdown)
assert is_transient("ConnectionResetError: Connection reset by peer\n" + shutdown)
print("[ok] temporary and permanent errors")

# 4. a whole run with real processes: the first stage fails once with a temporary error, the second
#    always fails for good; the third still runs, and the run is red
root = Path(tempfile.mkdtemp())
marker = root / "tried"
flaky = (f"import pathlib, sys; p = pathlib.Path({str(marker)!r})\n"
         "if not p.exists():\n    p.touch(); sys.exit('ReadTimeout: slow API')\nprint('recovered')")
stages = [Stage("fill_gaps", py(flaky), attempts=3, timeout_s=60),
          Stage("collect", py("import os; print('key', os.environ['AQICN_API_KEY']); raise KeyError('aqi')"), attempts=3, timeout_s=60),
          Stage("agents", py("import os; open(os.environ['GITHUB_OUTPUT'], 'a').write('retrain=false\\n')"), timeout_s=60),
          Stage("retrain_plan", py("raise SystemExit('must not run')"), needs=["agents"], when_requested=True)]
hourly.build_stages = lambda *args, **kwargs: stages
secrets = {"HOPSWORKS_API_KEY": "hw-secret-123", "OPENWEATHER_API_KEY": "ow-secret-123", "AQICN_API_KEY": "aq-secret-123"}
waits = []
summary = run_hourly("collect", sleep=waits.append, env={**ENV, **secrets}, log_root=root, run_id="r", retry_wait_s=5)
result = {s["name"]: (s["status"], s["attempts"]) for s in summary["stages"]}
assert result == {"preflight": ("ok", 1), "fill_gaps": ("ok", 2), "collect": ("failed", 1), "agents": ("ok", 1),
                  "retrain_plan": ("not_needed", 0)}, result
assert summary["status"] == "failed" and waits == [5]
log = (root / "r" / "collect.log").read_text(encoding="utf-8")
assert "KeyError: 'aqi'" in log and "***AQICN_API_KEY***" in log       # the full error is in the log ...
for file in (root / "r").iterdir():
    assert not any(v in file.read_text(encoding="utf-8") for v in secrets.values()), file   # ... the key is in no file
assert json.loads((root / "r" / "summary.json").read_text(encoding="utf-8"))["status"] == "failed"
print("[ok] a run with real processes")

# 5. the command line: off does nothing; a failed run gives exit code 1
hourly.run_hourly = lambda mode, **kwargs: {"status": status}
assert main(["--mode", "off"]) == 0
for status, expected in (("ok", 0), ("failed", 1)):
    assert main(["--mode", "dry-run"]) == expected
print("[ok] exit code of the run")

print("All process checks passed.")
