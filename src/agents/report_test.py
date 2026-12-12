"""Checks for the Weather Report Agent: facts, template, validation, LLM fallbacks, daily trigger."""
import json

import pandas as pd

from src.agents import report_agent as r
from src.agents.llm import LLMResult
from src.agents.logs import AgentLogger

ORIGIN = pd.Timestamp("2026-12-06 06:00", tz="UTC")
HOURS = pd.date_range(ORIGIN + pd.Timedelta(hours=1), periods=24, freq="h")


def make_curve(**overrides):
    base = {"aqi": [150 + i for i in range(24)], "temp": [8 + i * 0.5 for i in range(24)], "humidity": [60.0] * 24,
            "uv_index": [0.0] * 12 + [3.0] * 12, "wind_speed": [2.0] * 24, "precip": [0.0] * 24,
            "rain_prob": [0.1] * 24, "wind_dir": [350.0] * 12 + [10.0] * 12}
    rows = []
    for metric, values in {**base, **overrides}.items():
        for ts, v in zip(HOURS, values):
            rows.append({"origin_time": ORIGIN, "target_time": ts, "metric": metric, "forecast_value": float(v)})
    return pd.DataFrame(rows)


def alert(rule_id="aqi", family="aqi", level=2, value_text="AQI 173", general="Warning: Air quality will be poor."):
    return {"rule_id": rule_id, "family": family, "level": level, "level_name": {1: "advisory", 2: "warning", 3: "severe"}[level],
            "value_text": value_text, "target_time": HOURS[23], "general": general}


curve = make_curve()
summary = r.summarize_curve(curve)

# 1. summary: extremes and a circular prevailing wind direction (350 and 10 degrees -> north, not south)
assert summary["aqi"]["min"] == 150 and summary["aqi"]["max"] == 173
assert summary["temp"]["max"] == 19.5 and summary["rain_prob"]["max"] == 0.1
assert summary["wind_dir"]["prevailing"] == "north"

# 2. facts contain the numbers and the alerts
alerts = [alert()]
facts = r.build_facts(summary, alerts, {"temp": 9.0, "humidity": 70.0, "aqi": 160.0, "wind_speed": 1.5}, ORIGIN)
text = "\n".join(facts)
assert "AQI 150 to 173" in text and "8.0 °C to 19.5 °C" in text and "ALERT (warning)" in text and "Now: 9.0 °C" in text
assert "Now:" not in "\n".join(r.build_facts(summary, [], {"temp": float("nan")}, ORIGIN))

# 3. template report: complete, no placeholders, mentions the alert; calm day has a plain headline
headline, body = r.template_report(summary, alerts)
assert "Air quality warning for Lahore" in headline and "Warning: Air quality will be poor." in body
assert len(body.split()) >= 40 and "{" not in body and "None" not in body
calm_headline, calm_body = r.template_report(summary, [])
assert calm_headline.startswith("Lahore weather:") and "mostly dry" in calm_headline and "Alerts in effect" not in calm_body
assert "rain likely" in r.template_report(r.summarize_curve(make_curve(rain_prob=[0.8] * 24)), [])[0]

# 4. validation
filler = "The city will see steady conditions through the day and residents can plan ordinary outdoor activities with care. " * 4
good = {"headline": "Poor air quality expected in Lahore", "body": f"Air quality will reach AQI 173 around the evening. {filler}"}
assert r.validate_report(good, text, alerts)[0]
ok, why = r.validate_report({**good, "body": good["body"] + " Temperatures will reach 31 degrees."}, text, alerts)
assert not ok and "31" in why                                                     # invented number
assert not r.validate_report({**good, "body": "Too short."}, text, alerts)[0]
assert not r.validate_report({"headline": "Calm", "body": filler}, text, alerts)[0]   # forgot the air quality alert
assert not r.validate_report({**good, "headline": "x" * 200}, text, alerts)[0]
assert not r.validate_report({"headline": "", "body": filler}, text, alerts)[0]
assert r.validate_report({"headline": "Calm day", "body": filler}, text, [])[0]       # no alert, nothing to mention


# ---------- the agent with a fake LLM ----------
def fake(reply):
    def call(agent, system, prompt, logger=None, **kwargs):
        res = reply if isinstance(reply, LLMResult) else LLMResult(True, reply, "success", "", 5.0, 1)
        if logger:
            logger.log_call(agent, "fake", prompt, res.text, res.latency_ms, res.status, 1, res.error)
        return res
    return call


def run(reply, **kwargs):
    r.call_llm = fake(reply)
    logger = AgentLogger("t")
    return r.run_report_agent(curve, alerts, {"temp": 9.0}, logger, **kwargs), logger


report, logger = run(json.dumps(good))
assert report["text_source"] == "llm" and report["headline"] == good["headline"] and report["report_id"].endswith("_daily")
assert len(logger.calls) == 1 and not logger.failures

for reply in ("not json", LLMResult(False, "", "http_429", "rate limited", 100.0, 3), json.dumps({"headline": "Calm", "body": filler})):
    report, logger = run(reply)
    assert report["text_source"] == "template" and "Air quality warning" in report["headline"]
    assert any(d["decision"].startswith("llm_") for d in logger.decisions)

report, logger = run(json.dumps(good), use_llm=False, trigger="new_alert")
assert report["text_source"] == "template" and not logger.calls and report["report_id"].endswith("_new_alert")
assert report["alert_count"] == 1 and logger.decisions[-1]["decision"] == "report_written"

# 5. when does the report run?
tz = "UTC"
at = lambda text: pd.Timestamp(text, tz=tz)
assert r.report_needed(at("2026-12-06 10:00"), at("2026-12-06 08:00"), [alert()]) == (True, "new_alert")   # new alert always
assert r.report_needed(at("2026-12-05 23:30"), None, []) == (False, "")                                    # 04:30 in Pakistan: too early
assert r.report_needed(at("2026-12-06 02:00"), None, []) == (True, "daily")                                # 07:00 in Pakistan, none yet
assert r.report_needed(at("2026-12-06 08:00"), at("2026-12-06 02:30"), []) == (False, "daily")             # already written today
assert r.report_needed(at("2026-12-06 08:00"), at("2026-12-05 08:00"), []) == (True, "daily")              # last one was yesterday
assert r.report_needed(at("2026-12-06 20:00"), at("2026-12-06 02:30"), [])[0] is False                      # one per day

# 6. Day 16: the "Now" line says WHEN the data is from; partial coverage is stated as a fact
now_facts = "\n".join(r.build_facts(summary, [], {"temp": 9.0, "humidity": 70.0, "aqi": 160.0, "wind_speed": 1.5,
                                                    "observed_at": ORIGIN}, ORIGIN, coverage=20))
assert "Now (latest data, Sun 11:00 Pakistan time): 9.0 °C" in now_facts, now_facts
assert "The forecast covers 20 of the next 24 hours" in now_facts
full = "\n".join(r.build_facts(summary, [], None, ORIGIN, coverage=24))
assert "Now" not in full and "covers" not in full          # no current data -> no Now line; full coverage -> no note

print("All report agent checks passed.")