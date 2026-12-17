"""Day 23: runs every offline test module and reports the result.

The project's tests are print-and-assert scripts named *_test.py, each run as `python -m <module>`.
This runner finds them all (a new test file is picked up automatically), runs each one in its own
process and writes a report. GitHub Actions (.github/workflows/ci.yml) and a local run use the
same command.

Safety: each test process gets empty API keys (so a local .env cannot leak in), retraining and the
hourly mode switched off, and no network (src/ci/offline_guard.py).

Run:  python -m src.ci.run_tests                          (all modules)
      python -m src.ci.run_tests --only drift --only graph  (modules whose name contains the text)
      python -m src.ci.run_tests --report-dir reports       (also junit.xml, summary.md, one log per module)
"""
import argparse
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SECRETS = ["HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "OPENWEATHER_API_KEY", "AQICN_API_KEY", "GROQ_API_KEY",
           "ALERT_WEBHOOK_URL"]
# Not inherited: GitHub's files (tests would write fake results into the real run page) and
# PYTHONOPTIMIZE (python -O removes every assert, so broken tests would pass).
DROPPED = ["GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "PYTHONOPTIMIZE"]
TIMEOUT_S = 600
TEST_FOLDERS = ["src", "dashboard"]  # the dashboard since Day 25


def discover(root=ROOT, only=()):
    """Test module names, sorted. `only` keeps names containing any of the given texts."""
    root = Path(root)
    names = sorted(".".join(p.relative_to(root).with_suffix("").parts)
                   for folder in TEST_FOLDERS for p in (root / folder).rglob("*_test.py"))
    return [n for n in names if not only or any(text in n for text in only)]


def safe_env(env=None):
    """The environment of a test process. Secrets are set to "" and not removed: python-dotenv
    never overrides a variable that exists, so the values in a local .env stay out."""
    env = dict(env if env is not None else os.environ)
    for name in DROPPED:
        env.pop(name, None)
    env.update({name: "" for name in SECRETS})
    env.update(RETRAIN_ENABLED="false", AGENTWEATHER_MODE="off", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    return env


def run_module(name, timeout_s=TIMEOUT_S, root=ROOT):
    """Runs one module. stderr goes into stdout, so a traceback stays next to the output before it."""
    started = time.perf_counter()
    try:
        done = subprocess.run([sys.executable, "-m", "src.ci.offline_guard", name], cwd=root, env=safe_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s,
                              text=True, encoding="utf-8", errors="replace")
        code, output = done.returncode, done.stdout or ""
    except subprocess.TimeoutExpired as error:
        out = error.stdout or ""
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        code, output = 124, f"{out}\n[TIMEOUT] stopped after {timeout_s} s"
    return {"module": name, "passed": code == 0, "exit_code": code, "seconds": time.perf_counter() - started,
            "output": output}


def junit_xml(results):
    """The JUnit format that CI tools read."""
    suite = ET.Element("testsuite", name="agentweather-offline", tests=str(len(results)),
                       failures=str(sum(not r["passed"] for r in results)),
                       time=f"{sum(r['seconds'] for r in results):.1f}")
    for r in results:
        case = ET.SubElement(suite, "testcase", classname="offline", name=r["module"], time=f"{r['seconds']:.1f}")
        if not r["passed"]:
            # XML 1.0 forbids control characters such as the escape code of coloured output
            text = "".join(c for c in r["output"][-5000:] if c in "\n\t" or ord(c) >= 32)
            ET.SubElement(case, "failure", message=f"exit code {r['exit_code']}").text = text
    return ET.tostring(suite, encoding="unicode")


def summary_markdown(results):
    failed = [r for r in results if not r["passed"]]
    lines = [f"## Offline tests: {len(results) - len(failed)} passed, {len(failed)} failed", "",
             "| Module | Result | Seconds |", "|---|---|---|"]
    lines += [f"| {r['module']} | {'passed' if r['passed'] else 'FAILED (exit ' + str(r['exit_code']) + ')'} | "
              f"{r['seconds']:.1f} |" for r in results]
    return "\n".join(lines) + "\n"


def write_reports(results, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "junit.xml").write_text(junit_xml(results), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    for r in results:
        (folder / f"{r['module']}.log").write_text(r["output"], encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the offline tests (Day 23)")
    parser.add_argument("--only", action="append", default=[], help="keep modules whose name contains this text")
    parser.add_argument("--jobs", type=int, default=2, help="modules run at the same time (default 2)")
    parser.add_argument("--report-dir", help="write junit.xml, summary.md and one log per module here")
    args = parser.parse_args(argv)

    modules = discover(only=args.only)
    if not modules:
        print("[ERROR] No test module found.")  # "0 tests, all passed" must not look like success
        return 1
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for r in pool.map(run_module, modules):
            results.append(r)
            print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['module']} ({r['seconds']:.1f} s)", flush=True)
            if not r["passed"]:
                print("\n".join("    " + line for line in r["output"].splitlines()[-40:]))
    failed = [r["module"] for r in results if not r["passed"]]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed, {len(results)} modules"
          + (f": {', '.join(failed)}" if failed else ""))
    if args.report_dir:
        write_reports(results, args.report_dir)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
            file.write(summary_markdown(results))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
