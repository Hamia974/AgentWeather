"""Day 28 offline checks for a hosted dashboard: the secrets bridge, safe failure messages, missing local folders,
slow or refused Hopsworks reads, and the page itself without a key, logs, saved data or models.
No Hopsworks login, no network; credentials are cleared. Run: python -m dashboard.hosting_test
"""
import os
import tempfile
import time
from pathlib import Path

import src.utils.config as config
from dashboard import data, hosting, records
from dashboard.test_doubles import ENGINE, TABLE, quiet, view_of

config.HOPSWORKS_API_KEY = ""
for name in hosting.ALLOWED:
    os.environ.pop(name, None)

# 1. the secrets bridge copies only the dashboard's settings, never overwrites, and survives a broken store
env = {"HOPSWORKS_PROJECT": "from_dotenv"}
store = {"HOPSWORKS_API_KEY": " k1 ", "HOPSWORKS_PROJECT": "from_secrets", "AGENTWEATHER_DASHBOARD_MODE": "live",
         "GROQ_API_KEY": "g", "OPENWEATHER_API_KEY": "o", "AQICN_API_KEY": "a"}
copied = hosting.apply_secrets(store, env)
assert copied == ["HOPSWORKS_API_KEY", "AGENTWEATHER_DASHBOARD_MODE"], copied
assert env == {"HOPSWORKS_PROJECT": "from_dotenv", "HOPSWORKS_API_KEY": "k1", "AGENTWEATHER_DASHBOARD_MODE": "live"}
assert hosting.apply_secrets({"HOPSWORKS_API_KEY": "  "}, {}) == [] and hosting.apply_secrets(None, {}) == []


class Broken:
    def get(self, name):
        raise FileNotFoundError("no secrets.toml")


assert hosting.apply_secrets(Broken(), env := {}) == [] and env == {}
assert set(hosting.ALLOWED) == {"HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "AGENTWEATHER_DASHBOARD_MODE"}
source = Path("dashboard/hosting.py").read_text(encoding="utf-8")
assert "print(" not in source and "logging" not in source                  # values are never written anywhere
app_source = Path("dashboard/app.py").read_text(encoding="utf-8")
assert app_source.index("apply_secrets(st.secrets)") < app_source.index("from dashboard import data")
print("[ok] secrets bridge")

# 2. failure messages: a refused key, a slow service and anything else differ, and never show the error text
secret = "https://c.app.hopsworks.ai/p/12345 key=abc"
cases = {"Hopsworks did not accept the API key": [RuntimeError(f"401 Unauthorized {secret}"),
                                                    Exception("Forbidden: invalid API key"), PermissionError("403")],
         "Hopsworks did not answer in time": [TimeoutError(), RuntimeError(f"Deadline Exceeded {secret}"),
                                              OSError("read timed out")],
         "Hopsworks could not be reached": [ConnectionError(secret), ValueError("something else")]}
for expected, errors in cases.items():
    for error in errors:
        text = data.describe_failure(error)
        assert text == expected and "12345" not in text and "abc" not in text, (error, text)
print("[ok] failure messages")

# 3. live reads: no key, a refused key, a crash in the model load and a slow read all become a safe fallback
try:
    data.live_features()
    raise SystemExit("a missing key must be refused")
except data.SourceUnavailable as error:
    assert str(error) == "no Hopsworks API key is configured"
original = data.load_engine
try:
    def refused(source):
        raise RuntimeError("401 Unauthorized")
    data.load_engine = refused
    try:
        quiet(data.live_engine)
        raise SystemExit("a failed model load must become SourceUnavailable")
    except data.SourceUnavailable as error:
        assert str(error) == "Hopsworks did not accept the API key"
finally:
    data.load_engine = original
start = time.monotonic()
try:
    data.with_deadline("hosting-test", lambda: time.sleep(5), seconds=0.2)
    raise SystemExit("a slow read must be stopped")
except data.SourceUnavailable as error:
    assert str(error) == "Hopsworks did not answer in time" and time.monotonic() - start < 3


def refused_features():
    raise data.SourceUnavailable(data.describe_failure(RuntimeError("401 Unauthorized")))


sources = data.Sources(live_features=refused_features, live_engine=lambda: ENGINE,
                       saved_features=lambda: TABLE, saved_engine=lambda: ENGINE)
view = quiet(data.build_view, "live", sources)
assert view.mode == "live" and view.source != "live"
assert any("did not accept the API key" in n.text for n in view.notices), [n.text for n in view.notices]
print("[ok] refused, failed and slow reads")

# 4. a deployment has no data/: replay is not offered, and the default mode follows the setting
with tempfile.TemporaryDirectory() as tmp:
    none, saved = Path(tmp) / "none.csv", Path(tmp) / "saved.csv"
    saved.write_text("x", encoding="utf-8")
    assert data.available_modes(none) == ["live", "demo"] and data.available_modes(saved) == list(data.MODES)
    assert data.default_mode(none) == "demo" and data.default_mode(saved) == "replay"
    for wanted, expect_none, expect_saved in (("live", "live", "live"), ("replay", "demo", "replay"),
                                              ("demo", "demo", "demo"), ("nonsense", "demo", "replay")):
        os.environ["AGENTWEATHER_DASHBOARD_MODE"] = wanted
        assert (data.default_mode(none), data.default_mode(saved)) == (expect_none, expect_saved), wanted
    del os.environ["AGENTWEATHER_DASHBOARD_MODE"]

    # 5. no logs folder: a clear sentence, no invented records; one failed source does not hide the other
    missing = records.read_local(Path(tmp) / "logs")
    assert any("no logs folder" in p for p in missing.problems)
    live_view = view_of(mode="live")
    found = records.for_view(live_view, local=lambda: missing,
                             remote=lambda: (_ for _ in ()).throw(data.SourceUnavailable("Hopsworks did not answer in time")))
    assert len(found.problems) == 2 and "did not answer in time" in found.problems[1]
    assert all(not len(frame) for frame in found.frames.values()) and not found.hourly, "nothing may be invented"
    demo_view = quiet(data.build_view, "demo", data.Sources(saved_features=lambda: TABLE, saved_engine=lambda: ENGINE,
                                                             live_features=lambda: TABLE, live_engine=lambda: ENGINE))
    assert demo_view.source == "demo"
print("[ok] no saved data or logs")

# 6. the real page, hosted style: live mode, no key, no network. Every page opens and says why data is missing.
from streamlit.testing.v1 import AppTest  # noqa: E402

os.environ["AGENTWEATHER_DASHBOARD_MODE"] = "live"
try:
    app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=120).run)
    assert not app.exception, [e.value for e in app.exception]
    offered = [str(o) for o in app.sidebar.radio[0].options]
    assert ("Saved data (replay)" in offered) == data.CACHE_PATH.exists() and "Live (Hopsworks)" in offered, offered
    html = "".join(str(h.proto.body) for h in app.get("html"))
    assert "no Hopsworks API key is configured" in html, "the reason must be on the page"
    for name in ("Forecast", "Monitoring", "Overview"):
        quiet(app.button_group(key="page").set_value(name).run)
        assert not app.exception, (name, [e.value for e in app.exception])
        page = "".join(str(h.proto.body) for h in app.get("html")) + "".join(c.value for c in app.caption)
        assert "no Hopsworks API key is configured" in page, name
finally:
    del os.environ["AGENTWEATHER_DASHBOARD_MODE"]
print("[ok] the hosted page runs without a key, saved data or logs")

print("All hosting checks passed.")
