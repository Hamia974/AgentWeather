"""Checks for the rules, templates, LLM client, validation, fallbacks and logging (no network)."""
import json
import tempfile
from pathlib import Path

import pandas as pd
import requests

from src.agents import alert_agent, llm, logs
from src.agents.alert_rules import evaluate_rules, render_template
from src.agents.llm import LLMResult, parse_json
from src.agents.logs import AgentLogger

ORIGIN = pd.Timestamp("2026-12-06 06:00", tz="UTC")
HOURS = pd.date_range(ORIGIN + pd.Timedelta(hours=1), periods=24, freq="h")
NORMAL = {"aqi": 80, "temp": 20, "precip": 0.0, "rain_prob": 0.1, "humidity": 50,
          "uv_index": 2, "wind_speed": 3, "wind_dir": 90}


def make_curve(**overrides):
    """24 forecast rows per metric. A list overrides the values hour by hour."""
    rows = []
    for metric, base in {**NORMAL, **overrides}.items():
        values = base if isinstance(base, list) else [base] * 24
        for ts, v in zip(HOURS, values):
            rows.append({"origin_time": ORIGIN, "target_time": ts, "metric": metric, "forecast_value": float(v)})
    return pd.DataFrame(rows)


def rules_of(curve):
    return {h["rule_id"]: h["level"] for h in evaluate_rules(curve)}


# 1. thresholds at the boundaries
assert rules_of(make_curve()) == {}
assert rules_of(make_curve(aqi=100)) == {}
assert rules_of(make_curve(aqi=101)) == {"aqi": 1}
assert rules_of(make_curve(aqi=151)) == {"aqi": 2}
assert rules_of(make_curve(aqi=250)) == {"aqi": 3}
assert rules_of(make_curve(temp=3)) == {"cold": 1}
assert rules_of(make_curve(temp=0)) == {"cold": 3}
assert rules_of(make_curve(temp=39)) == {"heat": 1}
assert rules_of(make_curve(uv_index=9)) == {"uv": 2}
assert rules_of(make_curve(wind_speed=18)) == {"wind": 3}
assert rules_of(make_curve(precip=8))["heavy_rain"] == 2
assert rules_of(make_curve(rain_prob=0.55)) == {"rain_likely": 1}
assert rules_of(make_curve(rain_prob=0.9)) == {"rain_likely": 2}  # no level 3 for rain probability

# 2. the worst hour of the day is used, and shown in Pakistan time
aqi = [100] * 24
aqi[9] = 190
hazard = evaluate_rules(make_curve(aqi=aqi))[0]
assert hazard["when"] == HOURS[9] and hazard["value"] == 190
assert hazard["when_text"] == (HOURS[9].tz_convert("Asia/Karachi")).strftime("%a %H:%M")

# 3. compound rules need both conditions in the SAME hour
assert rules_of(make_curve(humidity=92, temp=12)) == {"fog": 1}
assert rules_of(make_curve(humidity=92, temp=20)) == {}
assert rules_of(make_curve(temp=36, humidity=65)) == {"humid_heat": 1}
mixed = make_curve(temp=[12] * 12 + [25] * 12, humidity=[50] * 12 + [95] * 12)  # never together
assert rules_of(mixed) == {}

# 4. wind direction appears as context
wind = evaluate_rules(make_curve(wind_speed=15, wind_dir=315))[0]
assert "north-west" in wind["fact"]

# 5. every rule family has complete templates without leftover placeholders
everything = make_curve(aqi=250, temp=[3] * 12 + [40] * 12, uv_index=9, wind_speed=15, precip=8, rain_prob=0.8,
                        humidity=[93] * 12 + [70] * 12)
all_hazards = evaluate_rules(everything)
assert {h["family"] for h in all_hazards} >= {"aqi", "heat", "cold", "uv", "wind", "rain", "fog", "humid_heat"}
for h in all_hazards:
    texts = render_template(h)
    assert set(texts) == {"general", "sensitive", "workers"}
    assert all(t.strip() and "{" not in t for t in texts.values()), h["rule_id"]

# 6. number guard
assert alert_agent.numbers_in("Wear an N95 mask; AQI 187 at Mon 14:00") == {187.0, 14.0, 0.0}
good = {"rule_id": "aqi", "general": "AQI 190 is expected; stay indoors.", "sensitive": "Stay in.", "workers": "Wear an N95 mask."}
h_aqi = evaluate_rules(make_curve(aqi=aqi))[0]
assert alert_agent.validate_entry(good, h_aqi)[0]
bad = dict(good, general="AQI 250 is expected.")
ok, reason = alert_agent.validate_entry(bad, h_aqi)
assert not ok and "250" in reason
assert not alert_agent.validate_entry(dict(good, workers=""), h_aqi)[0]
assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}

# ---------- agent with a fake LLM ----------
curve = make_curve(aqi=aqi, temp=39)  # hazards: aqi (level 2), heat (level 1)
hazards = evaluate_rules(curve)
ids = [h["rule_id"] for h in hazards]


def fake_llm(reply):
    def call(agent, system, prompt, logger=None, **kwargs):
        res = reply if isinstance(reply, LLMResult) else LLMResult(True, reply, "success", "", 5.0, 1)
        if logger:
            logger.log_call(agent, "fake", prompt, res.text, res.latency_ms, res.status, 1, res.error)
        return res
    return call


def llm_alerts(items):
    return json.dumps({"alerts": items})


def entry(rule_id, general):
    return {"rule_id": rule_id, "general": general, "sensitive": "Take care.", "workers": "Take breaks."}


def run_with(reply, **kwargs):
    alert_agent.call_llm = fake_llm(reply)
    logger = AgentLogger("test")
    return alert_agent.run_alert_agent(curve, logger, **kwargs), logger


# 7. LLM text accepted
all_ok = llm_alerts([entry("aqi", "Air quality will hit AQI 190."), entry("heat", "Heat of 39.0 °C is expected.")])
out, logger = run_with(all_ok)
assert {a["rule_id"]: a["text_source"] for a in out["alerts"]} == {"aqi": "llm", "heat": "llm"} and out["used_llm"]
assert len(logger.calls) == 1 and not logger.failures

# 8. invalid JSON, failed call, and --no-llm all fall back to templates
for reply in ("not json at all", LLMResult(False, "", "timeout", "slow", 30000.0, 3, )):
    out, logger = run_with(reply)
    assert [a["text_source"] for a in out["alerts"]] == ["template", "template"] and not out["used_llm"]
    assert any(d["decision"].startswith("llm_") for d in logger.decisions)
out, logger = run_with(all_ok, use_llm=False)
assert all(a["text_source"] == "template" for a in out["alerts"]) and not logger.calls

# 9. one invented number rejects only that alert; a missing alert uses its template
mixed_reply = llm_alerts([entry("aqi", "AQI 300 is expected."), entry("heat", "Heat of 39.0 °C is expected.")])
out, logger = run_with(mixed_reply)
assert {a["rule_id"]: a["text_source"] for a in out["alerts"]} == {"aqi": "template", "heat": "llm"}
assert any(d["decision"] == "llm_text_rejected_use_template" for d in logger.decisions)
out, _ = run_with(llm_alerts([entry("heat", "Heat of 39.0 °C is expected.")]))
assert {a["rule_id"]: a["text_source"] for a in out["alerts"]} == {"aqi": "template", "heat": "llm"}

# 10. no hazards -> no LLM call at all
alert_agent.call_llm = fake_llm(all_ok)
logger = AgentLogger("test")
out = alert_agent.run_alert_agent(make_curve(), logger)
assert out["alerts"] == [] and not logger.calls and logger.decisions[0]["decision"] == "no_hazards"

# 11. "new alert" logic
alert_agent.call_llm = fake_llm(all_ok)
levels = {a["rule_id"]: a["level"] for a in alert_agent.run_alert_agent(curve, AgentLogger("t"))["alerts"]}
new = lambda prev: {a["rule_id"] for a in alert_agent.run_alert_agent(curve, AgentLogger("t"), previous_levels=prev)["new_alerts"]}
assert new(None) == set(levels) and new({}) == set(levels)
assert new(levels) == set()                                  # nothing changed
assert new({**levels, "aqi": levels["aqi"] - 1}) == {"aqi"}  # it got worse
assert new({**levels, "aqi": levels["aqi"] + 1}) == set()    # it got better

# ---------- the LLM client with a fake network ----------
class FakeResponse:
    def __init__(self, status=200, payload=None, text="", headers=None, bad_json=False):
        self.status_code, self._payload, self.text, self.headers, self._bad = status, payload, text, headers or {}, bad_json

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._payload


def ok_payload(text="hello"):
    return {"choices": [{"message": {"content": text}}]}


def run_client(responses, key="gsk_test"):
    """responses: list of FakeResponse or exceptions, used one per call."""
    calls, sleeps = [], []
    queue = list(responses)

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    llm.requests.post, llm.GROQ_API_KEY = fake_post, key
    logger = AgentLogger("test")
    result = llm.call_llm("test_agent", "sys", "prompt", logger, sleep=sleeps.append)
    return result, logger, calls, sleeps


r, lg, calls, _ = run_client([FakeResponse(200, ok_payload("hi"))])
assert r.ok and r.text == "hi" and len(calls) == 1 and lg.calls[0]["status"] == "success" and not lg.failures
assert "SYSTEM" in lg.calls[0]["prompt"] and lg.calls[0]["latency_ms"] >= 0

r, lg, calls, sleeps = run_client([FakeResponse(429, text="slow down", headers={"retry-after": "1"}), FakeResponse(200, ok_payload())])
assert r.ok and len(calls) == 2 and sleeps == [1.0] and len(lg.failures) == 1 and lg.failures[0]["status"] == "http_429"

r, lg, calls, _ = run_client([FakeResponse(401, text="bad key")])           # wrong key: no pointless retries
assert not r.ok and r.status == "http_401" and len(calls) == 1 and len(lg.failures) == 1

r, lg, calls, _ = run_client([requests.Timeout("t")] * 3)                    # timeouts: retried, then give up
assert not r.ok and r.status == "timeout" and len(calls) == 3 and len(lg.failures) == 3

r, lg, calls, _ = run_client([requests.ConnectionError("down"), FakeResponse(200, ok_payload())])
assert r.ok and len(calls) == 2 and lg.failures[0]["status"] == "connection_error"

r, lg, calls, _ = run_client([FakeResponse(200, {"choices": []})] * 3)       # empty answers
assert not r.ok and r.status == "empty_response" and len(calls) == 3

r, lg, calls, _ = run_client([FakeResponse(200, bad_json=True)])
assert not r.ok and r.status == "bad_response" and len(calls) == 1

r, lg, calls, _ = run_client([], key="")                                     # no key: no network call
assert not r.ok and r.status == "no_api_key" and not calls and lg.failures[0]["status"] == "no_api_key"

# ---------- logger ----------
logs.LOG_DIR = Path(tempfile.mkdtemp())
lg = AgentLogger("run1")
lg.log_call("a", "m", "p", "r", 12.0, "success", 1)
lg.log_call("a", "m", "p", "", 30.0, "timeout", 1, "slow")
lg.log_decision("a", "demo", {"x": 1})
frames = lg.frames()
assert len(frames["agent_call_log"]) == 2 and len(frames["agent_failure_log"]) == 1 and len(frames["agent_decision_log"]) == 1
assert set(frames["agent_call_log"].columns) >= {"prompt", "response", "latency_ms", "status"}
assert lg.flush(upload=False) == {"agent_call_log": 2, "agent_failure_log": 1, "agent_decision_log": 1}
assert len((logs.LOG_DIR / "agent_call_log.jsonl").read_text().strip().splitlines()) == 2
assert not lg.calls  # cleared after a flush


# ---------- Day 16: publish only from a usable future curve ----------
ok_status = {"ok": True, "reason": "ok", "future_hours": 24, "age_hours": 0.5, "max_age_hours": 3, "min_future_hours": 18}
lg2 = AgentLogger("run2")
assert alert_agent.curve_usable(ok_status, lg2, "alert_agent") is True
assert alert_agent.curve_usable({**ok_status, "ok": False, "reason": "stale_data", "age_hours": 7.0}, lg2, "alert_agent") is False
assert alert_agent.curve_usable({**ok_status, "ok": False, "reason": "low_coverage", "future_hours": 9}, lg2, "alert_agent") is False
assert [d["decision"] for d in lg2.decisions] == ["forecast_curve_ok", "skipped_stale_data", "skipped_low_coverage"]

print("All alert agent checks passed.")
