"""Day 23 offline checks: the test runner, the network guard, the CI workflow, the pinned
requirements, and that every module can be imported without a network connection.
Run: python -m src.ci.ci_test
"""
import importlib
import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from src.ci import run_tests as rt
from src.ci.offline_guard import EXIT_NETWORK, is_local

# ---------- 1. the runner on a small fake project ----------
fake = Path(tempfile.mkdtemp())
(fake / "src" / "ci").mkdir(parents=True)
shutil.copy(rt.ROOT / "src" / "ci" / "offline_guard.py", fake / "src" / "ci")
scripts = {
    "good": "print('fine')",
    "broken": "assert 1 == 2, 'one is not two \\x1b[31m'",
    # the code under test swallows the error, but the attempt still fails the module
    "sneaky": "import requests\ntry:\n    requests.get('https://example.com', timeout=5)\nexcept Exception:\n    pass\nprint('all fine')",
    "local": "import socket\ns = socket.create_server(('127.0.0.1', 0))\nsocket.create_connection(s.getsockname()).close()",
    "secrets": "import os\nassert os.environ['HOPSWORKS_API_KEY'] == '' and 'GITHUB_STEP_SUMMARY' not in os.environ\n"
               "assert __debug__ and os.environ['RETRAIN_ENABLED'] == 'false'",
}
for name, code in scripts.items():
    (fake / "src" / f"{name}_test.py").write_text(code, encoding="utf-8")
(fake / "src" / "not_a_test_file.py").write_text("raise SystemExit(1)", encoding="utf-8")
assert rt.discover(fake) == sorted(f"src.{n}_test" for n in scripts)
assert rt.discover(fake, only=["good", "local"]) == ["src.good_test", "src.local_test"]
os.environ.update(HOPSWORKS_API_KEY="real-key", GITHUB_STEP_SUMMARY="x", PYTHONOPTIMIZE="1")
results = {r["module"].split(".")[1]: r for r in (rt.run_module(m, root=fake) for m in rt.discover(fake))}
for name in ("HOPSWORKS_API_KEY", "GITHUB_STEP_SUMMARY", "PYTHONOPTIMIZE"):
    del os.environ[name]
assert {n: r["passed"] for n, r in results.items()} == {
    "good_test": True, "broken_test": False, "sneaky_test": False, "local_test": True, "secrets_test": True}, results
assert results["sneaky_test"]["exit_code"] == EXIT_NETWORK and "example.com" in results["sneaky_test"]["output"]
assert "AssertionError: one is not two" in results["broken_test"]["output"]
(fake / "src" / "slow_test.py").write_text("import time\nprint('begin', flush=True)\ntime.sleep(60)", encoding="utf-8")
slow = rt.run_module("src.slow_test", timeout_s=5, root=fake)
assert not slow["passed"] and slow["exit_code"] == 124 and "[TIMEOUT]" in slow["output"]
assert is_local("127.0.0.1") and is_local("localhost") and is_local(None) and not is_local("api.groq.com")
print("[ok] runner and network guard")

# ---------- 2. reports ----------
listed = list(results.values())
xml = ET.fromstring(rt.junit_xml(listed))
assert xml.get("tests") == "5" and xml.get("failures") == "2" and len(xml.findall("testcase/failure")) == 2
text = rt.summary_markdown(listed)
assert "3 passed, 2 failed" in text and "| src.broken_test | FAILED (exit 1) |" in text
rt.write_reports(listed, fake / "reports")
assert (fake / "reports" / "junit.xml").exists() and (fake / "reports" / "src.good_test.log").read_text().strip() == "fine"
assert rt.main(["--only", "no-such-module"]) == 1          # zero tests is an error, not a success
found = rt.discover()
assert "src.ci.ci_test" in found and "src.agents.graph_test" in found and "dashboard.dashboard_test" in found
print("[ok] reports")

# ---------- 3. the workflow: no secrets, no schedule, read-only, apart from the hourly workflow ----------
raw = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
wf = yaml.safe_load(raw)
triggers = wf.get("on", wf.get(True))  # YAML 1.1 reads the key `on` as True
assert set(triggers) == {"push", "pull_request", "workflow_dispatch"}
assert wf["permissions"] == {"contents": "read"} and "secrets." not in raw and "AGENTWEATHER_MODE" not in raw
hourly = yaml.safe_load(Path(".github/workflows/hourly_pipeline.yml").read_text(encoding="utf-8"))
assert wf["concurrency"]["group"] != hourly["concurrency"]["group"]
commands = "\n".join(step.get("run", "") for job in wf["jobs"].values() for step in job["steps"])
started = set(re.findall(r"python -m (\S+)", commands))
assert started == {"compileall", "src.ci.run_tests"}, started      # no pipeline, agent or training command
assert all("timeout-minutes" in job for job in wf["jobs"].values())
versions = {step["with"]["python-version"] for job in [*wf["jobs"].values(), *hourly["jobs"].values()]
            for step in job["steps"] if "setup-python" in step.get("uses", "")}
assert versions == {"3.12"}
print("[ok] CI workflow")

# ---------- 4. requirements: exact versions, the same ones in the constraints file ----------
PIN = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[a-z,]+\])?==([A-Za-z0-9_.-]+)\s*(?:;.*)?$")
canonical = lambda name: re.sub(r"[-_.]+", "-", name).lower()


def pins(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split(" #")[0].strip()
        if not line or line.startswith(("#", "-r ")):
            continue
        match = PIN.match(line)
        assert match, f"{path}: not an exact version: {line!r}"
        out.setdefault(canonical(match[1]), set()).add(match[2])
    return out


fixed = pins("constraints.txt")
for path in ("requirements.txt", "requirements-hourly.txt", "dashboard/requirements.txt"):
    for name, version in pins(path).items():
        assert version <= fixed.get(name, set()), f"{path}: {name} {version} is not in constraints.txt ({fixed.get(name)})"
for path in (".github/workflows/ci.yml", ".github/workflows/hourly_pipeline.yml"):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "pip install" in line and "requirements-ci.txt" not in line:
            assert "-c constraints.txt" in line, f"{path}: install without constraints: {line.strip()}"
pins("requirements-ci.txt")
print("[ok] pinned requirements")

# ---------- 5. every module imports (a fresh clone has no missing file), and importing does nothing online ----------
modules = [".".join(p.relative_to(rt.ROOT).with_suffix("").parts) for folder in rt.TEST_FOLDERS for p in (rt.ROOT / folder).rglob("*.py")
           if not p.name.endswith("_test.py") and p.name != "__init__.py"
           and p != rt.ROOT / "dashboard" / "app.py"]  # app.py draws when it runs: dashboard_test runs it
for name in sorted(modules):
    importlib.import_module(name)
assert len(modules) > 30 and "src.agents.graph" in sys.modules
print(f"[ok] {len(modules)} modules import")

print("All CI checks passed.")
