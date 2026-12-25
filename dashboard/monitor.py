"""The calculations of the Monitoring page (Day 27): what the recorded runs, drift checks, retraining runs and
models say, in plain words. Pure functions on dashboard.records.Records and the View: no Streamlit, no I/O
except reading the explanation files in docs/explain/ (part of the repository).

Rules:
  - Only what was recorded is shown. A missing value is "not recorded", never a guessed status.
  - A drift check without enough data is "not assessed", never "no drift" (older records said "no drift").
  - A retraining request, a retraining run, training and registration are four different things.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard import formatting as fmt
from dashboard.records import _time, details
from src.agents.drift_agent import (LIVE_WINDOW_HOURS, MIN_FORECAST_ORIGINS, MIN_LIVE_HOURS, MIN_RESOLVED,
                                    MODEL_WINDOW_HOURS)
from src.forecast.forecast import MAX_AGE_HOURS

EXPLAIN_DIR = Path("docs/explain")
STALE_HOURS = MAX_AGE_HOURS        # the system is meant to run every hour: older records do not describe it now

# state -> (word on the page, colour role). Every state is written out; the colour only repeats it.
STATES = {
    "done": ("Completed", "good"), "skipped": ("Skipped", "warning"), "failed": ("Failed", "error"),
    "not_run": ("Not run", "muted"), "unknown": ("Not recorded", "muted"), "test": ("Test run", "info"),
    "ok": ("No drift", "good"), "warning": ("Small change", "warning"), "drift": ("Drift", "error"),
    "insufficient_data": ("Not enough data", "muted"), "not_assessed": ("Not assessed", "muted"),
    "partly": ("Partly assessed", "warning"), "template": ("Template used", "warning"),
}
NODES = {  # the graph's nodes in execution order (src/agents/graph.py), in plain words
    "load_data": "Read the data", "forecast": "Make the forecast", "record_forecast": "Record the forecast",
    "alert": "Alert Agent", "plan_report": "Decide on a report", "report": "Report Agent",
    "drift": "Drift Agent", "finish": "Save the logs",
}
AGENTS = {"graph": "Agent graph", "alert_agent": "Alert Agent", "report_agent": "Report Agent",
          "drift_agent": "Drift Agent", "forecast_ledger": "Forecast Ledger"}
SKIP_REASONS = {"stale_data": "the newest data was too old", "low_coverage": "too few hours could be forecast",
                "forecast_failed": "the forecast failed", "not built": "no forecast was made"}
REJECTED = {"stale_origin": "the data was too old", "future_origin": "the time was in the future",
            "bad_horizon": "the horizon was not 24 hours", "unknown_metric": "an unknown metric",
            "not_finite": "a missing or infinite value", "duplicate": "a repeat in the same batch"}
LEVEL_WORDS = {"advisory": "advisory", "warning": "warning", "severe": "severe"}
RULES = {"aqi": "Air quality", "fog": "Fog", "heat": "Heat", "cold": "Cold", "rain": "Rain", "uv": "UV",
         "wind": "Wind"}
RETRAIN_STATUS = {
    "not_eligible": ("Not eligible", "The checks did not allow retraining. Nothing was trained."),
    "eligible_plan_only": ("Eligible, plan only", "Retraining would be allowed, but this run only checked. Nothing was trained."),
    "candidates_compared": ("Trained, not registered", "New models were trained and compared. None was registered."),
    "no_improvement": ("Trained, none better", "New models were trained, but none beat the models in use."),
    "registered": ("New model registered", "A new model version was registered and replaces the one in use."),
    "verification_failed": ("Registration not verified", "A new version could not be read back correctly."),
    "failed": ("Failed", "The run stopped with an error."),
}
RETRAIN_MODES = {"plan": "Checks only", "train": "Train and compare", "register": "Train, compare and register"}
CHECKS = {
    "enabled": "Automatic retraining switched on", "drift_request": "Recent request from the Drift Agent",
    "manual_trigger": "Started by the project owner", "cooldown": "No training run in the last 24 hours",
    "training_data": "Training data is valid", "champions": "Models in use can be read",
    "new_live_data": "Enough new live data",
}


# ---------- small helpers ----------
def state_word(state):
    return STATES.get(state, STATES["unknown"])[0]


def count(n, word):
    """'1 live hour', '3 live hours'."""
    return f"{n} {word}" + ("" if n == 1 else "s")


def age_hours(then, now):
    return None if then is None or pd.isna(then) else (pd.Timestamp(now) - pd.Timestamp(then)) / pd.Timedelta(hours=1)


def _int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def freshness(records, now):
    """(newest record time, age in hours, is old). None values when nothing is recorded."""
    newest = records.newest()
    age = age_hours(newest, now)
    return newest, age, age is None or age > STALE_HOURS


# ---------- drift, as recorded by drift_check_finished ----------
def drift_outcome(info):
    """What one drift_check_finished record really says. Returns (state, sentence).
    Records before Day 17 lack the counts and used a method that also counted recovered hours."""
    if not info:
        return "unknown", "Not recorded."
    events = _int(info.get("drift_events")) or 0
    if info.get("retrain") in (True, "True", "true"):
        verdict = "Drift found; a retraining check was requested."
    elif events:
        verdict = f"Drift found in {events} check(s); no retraining was requested."
    else:
        verdict = ""
    if "live_hours" not in info:
        older = "Recorded with the method used before 12 Dec 2026, which also counted recovered hours."
        return ("drift" if events else "unknown"), f"{verdict or 'No drift recorded.'} {older}"

    live, resolved = _int(info.get("live_hours")), _int((info.get("forecasts") or {}).get("resolved"))
    data_ok = live is not None and live >= MIN_LIVE_HOURS
    model_ok = resolved is not None and resolved >= MIN_RESOLVED
    data = ("Data drift: live hours could not be counted." if live is None else
            f"Data drift: {count(live, 'live hour')} (need {MIN_LIVE_HOURS})." if not data_ok else
            f"Data drift: assessed on {count(live, 'live hour')}.")
    model = ("Model drift: the Forecast Ledger could not be read." if resolved is None else
             f"Model drift: {count(resolved, 'forecast')} with a known outcome (need {MIN_RESOLVED})." if not model_ok else
             f"Model drift: assessed on {count(resolved, 'forecast')}.")
    if events:
        return "drift", f"{verdict} {data} {model}"
    if not data_ok and not model_ok:
        return "not_assessed", f"Not assessed: not enough data. {data} {model}"
    if not (data_ok and model_ok):
        return "partly", f"No drift found where there was enough data. {data} {model}"
    return "ok", f"No drift found. {data} {model}"


# ---------- runs ----------
def _decisions(records):
    frame = records.get("decisions")
    if not len(frame):
        return frame
    return frame.assign(info=frame["details"].map(details))


def runs(records):
    """One row per recorded run, newest first: run_id, start, end, kind, state, test (True/False/None), summary."""
    frame = _decisions(records)
    out = []
    for run_id, group in frame.groupby("run_id", sort=False):
        out.append(describe_run(run_id, group))
    table = pd.DataFrame(out, columns=["run_id", "start", "end", "kind", "state", "test", "summary"])
    return table.sort_values("start", ascending=False, kind="stable").reset_index(drop=True)


def _test_run(group, info):
    """True = a test (--dry-run): nothing was published. None = not recorded (older runs)."""
    if "dry_run" in info:
        return bool(info["dry_run"])
    if (group["decision"] == "ledger_dry_run").any():
        return True
    if group["decision"].isin(["ledger_written", "drift_log_saved"]).any():
        return False
    return None


def describe_run(run_id, group):
    group = group.sort_values("timestamp", kind="stable")
    by = {d: i for d, i in zip(group["decision"], group["info"])}   # the last record of each decision
    start, end = group["timestamp"].min(), group["timestamp"].max()
    agents = list(dict.fromkeys(group["agent"]))
    finished = by.get("run_finished")
    if "graph" in agents or finished is not None:
        kind = "graph"
        test = _test_run(group, finished or {})
        if finished is None:
            state, summary = "unknown", "The run did not record its end."
        elif finished.get("errors") or "node_failed" in by:
            failed = [e.get("node", "?") for e in finished.get("errors") or [] if isinstance(e, dict)]
            state, summary = "failed", f"Failed in: {fmt.join_words([NODES.get(n, n) for n in failed]) or 'a step'}."
        elif finished.get("curve", "ok") != "ok":
            state = "skipped"
            summary = f"No forecast, alerts or report: {SKIP_REASONS.get(finished.get('curve'), 'the forecast was not usable')}."
        else:
            state = "done"
            summary = f"{finished.get('alerts', 0)} alert(s), " + ("a report." if finished.get("report") else "no report.")
        if "drift_check_finished" in by:
            summary += " " + drift_outcome(by["drift_check_finished"])[1].split(".")[0] + "."
        return [run_id, start, end, kind, state, test, summary]

    kind = agents[0]
    test = _test_run(group, {})
    if any(d.startswith("skipped_") for d in by):
        reason = next(d for d in by if d.startswith("skipped_"))[len("skipped_"):]
        return [run_id, start, end, kind, "skipped", test, f"Skipped: {SKIP_REASONS.get(reason, reason)}."]
    if "alerts_written" in by:
        state, summary = "done", alert_sentence(by["alerts_written"])
        if "report_written" in by:
            summary += " " + report_sentence(by["report_written"])
    elif "report_written" in by:
        state, summary = "done", report_sentence(by["report_written"])
    elif "no_hazards" in by:
        state, summary = "done", "No hazards: no alert was needed."
    elif "no_report_needed" in by:
        state, summary = "done", "No report was needed."
    elif "drift_check_finished" in by:
        state, summary = drift_outcome(by["drift_check_finished"])
        state = "done" if state in ("ok", "drift", "partly") else state
    else:
        state, summary = "unknown", f"Recorded: {fmt.join_words(sorted(by))}."
    return [run_id, start, end, kind, state, test, summary]


def alert_sentence(info):
    alerts = [a for a in info.get("alerts") or [] if isinstance(a, dict)]
    if not alerts:
        return "No alerts."
    names = [f"{RULES.get(a.get('rule'), str(a.get('rule')).title())} {LEVEL_WORDS.get(a.get('level'), a.get('level'))}"
             for a in alerts]
    return f"{len(alerts)} alert(s): {fmt.join_words(names)}."


def report_sentence(info):
    source = {"llm": "by the LLM", "template": "from a template"}.get(info.get("text_source"), "")
    return f"A report was written {source}".strip() + "."


def steps(records, run_id):
    """The graph's steps of one run in execution order: [(node, title, state, text)].
    A node missing from the record did not run; the reason comes from the graph's routing rules."""
    frame = _decisions(records)
    group = frame[frame["run_id"] == str(run_id)]
    if not len(group):
        return []
    by = {d: i for d, i in zip(group["decision"], group["info"])}
    finished = by.get("run_finished")
    if finished is None:
        return []
    done = {}
    for step in finished.get("steps") or []:
        node, _, detail = str(step).partition(":")
        done[node] = detail
    errors = {e.get("node"): e.get("error", "") for e in finished.get("errors") or [] if isinstance(e, dict)}
    curve = finished.get("curve", "not built")
    out = []
    for node, title in NODES.items():
        if node in errors or done.get(node) == "failed":
            out.append((node, title, "failed", f"Error: {errors.get(node) or 'not recorded'}"))
        elif node == "finish":
            test = _test_run(group, finished)
            out.append((node, title, "done", "Kept on this computer only (test run)." if test else
                        "Saved." if test is False else "Saved; whether uploaded is not recorded."))
        elif node in done:
            out.append((node, title, *_step_text(node, done[node], by)))
        else:
            out.append((node, title, "not_run", _why_not(node, curve, done)))
    return out


def _step_text(node, detail, by):
    if node == "load_data":
        rows = re.match(r"(\d+)", detail)
        return "done", f"{int(rows.group(1)):,} hourly rows read." if rows else detail
    if node == "forecast":
        if detail == "ok":
            return "done", "The forecast could be used."
        info = by.get(f"skipped_{detail}", {})
        age = _float(info.get("age_hours"))
        extra = f" ({fmt.duration(age)} old; limit {MAX_AGE_HOURS} h)" if age is not None and detail == "stale_data" else ""
        return "skipped", f"Not used: {SKIP_REASONS.get(detail, detail)}{extra}."
    if node == "record_forecast":
        status = detail.split(" ")[0]
        info = by.get(f"ledger_{status}", {})
        numbers = re.findall(r"(\d+) (written|new)", detail)          # "written (8 written, 8 new)"
        given = {word: int(n) for n, word in numbers}
        written, new = info.get("written", given.get("written")), info.get("to_write", given.get("new"))
        if status == "written":
            return "done", (f"{count(written, 'forecast')} written to the Forecast Ledger" if written is not None
                            else "Written to the Forecast Ledger") + (" (all were already there)." if written == 0 else ".")
        if status == "dry_run":
            return "test", f"Test run: {count(new, 'forecast') if new is not None else 'the forecasts'} would have been written; none were."
        if status == "disabled":
            return "not_run", "Turned off for this run."
        rejected = info.get("rejected") or {}
        why = fmt.join_words([f"{count(_int(n) or 0, 'forecast')} rejected because {REJECTED.get(k, k)}" for k, n in rejected.items()])
        if status == "nothing_valid":
            return "skipped", f"Nothing recorded: {why or 'no valid forecast'}."
        return "skipped", f"Nothing recorded ({status.replace('_', ' ')})."
    if node == "alert":
        info = by.get("alerts_written")
        return "done", alert_sentence(info) if info else "No hazards: no alert was needed."
    if node == "plan_report":
        return "done", "No report was needed." if detail == "not needed" else f"A report was needed ({detail.replace('_', ' ')})."
    if node == "report":
        return "done", report_sentence({"text_source": detail})
    if node == "drift":
        info = by.get("drift_check_finished")
        state, text = drift_outcome(info) if info else ("unknown", detail)
        return ("done" if state in ("ok", "drift", "partly") else state), text
    return "done", detail


def _why_not(node, curve, done):
    if node in ("alert", "plan_report", "report") and curve != "ok":
        return f"Skipped because {SKIP_REASONS.get(curve, 'there was no usable forecast')}."
    if node == "plan_report" and "alert" in done:
        return "Skipped because the Alert Agent failed."
    if node == "report" and done.get("plan_report") == "not needed":
        return "No report was needed."
    if node == "drift":
        return "Turned off for this run."
    if node in ("forecast", "record_forecast") and "load_data" not in done:
        return "Skipped because no data was read."
    return "Not recorded."


# ---------- agents and the LLM ----------
def agent_history(records, agent, limit=8):
    """Recent decisions of the Alert or Report Agent: [(time, state, text)], newest first."""
    frame = _decisions(records)
    frame = frame[frame["agent"] == agent].iloc[::-1].sort_values("timestamp", ascending=False, kind="stable")
    out = []
    for _, row in frame.iterrows():
        d, info = row["decision"], row["info"]
        if d == "alerts_written":
            out.append((row["timestamp"], "done", alert_sentence(info)))
        elif d == "report_written":
            out.append((row["timestamp"], "done", report_sentence(info).replace("A report was", "Report")))
        elif d == "no_hazards":
            out.append((row["timestamp"], "done", "No hazards: no alert was needed."))
        elif d == "no_report_needed":
            out.append((row["timestamp"], "done", "No report was needed."))
        elif d.startswith("skipped_"):
            out.append((row["timestamp"], "skipped", f"Skipped: {SKIP_REASONS.get(d[8:], d[8:])}."))
        elif d.startswith("llm_"):
            out.append((row["timestamp"], "template", "The LLM text was not used: " + _llm_reason(d, info)))
        if len(out) >= limit:
            break
    return out


def _llm_reason(decision, info):
    if "failed" in decision:
        return f"the call failed ({info.get('status', 'no status')}); a template was used."
    if "invalid_json" in decision:
        return "the answer was not valid JSON; a template was used."
    return f"{info.get('reason', 'the text did not pass the checks')}; a template was used."


def llm_summary(records):
    """Counts of LLM calls and of texts written from templates, from the call log and the decisions."""
    calls = records.get("calls")
    status = calls["status"].astype(str) if len(calls) else pd.Series(dtype=str)
    texts = []
    for _, row in _decisions(records).iterrows():
        if row["decision"] == "alerts_written":
            texts += [a.get("text_source") for a in row["info"].get("alerts") or [] if isinstance(a, dict)]
        elif row["decision"] == "report_written":
            texts.append(row["info"].get("text_source"))
    latency = pd.to_numeric(calls.get("latency_ms", pd.Series(dtype=float)), errors="coerce").dropna()
    return {"calls": int(len(calls)), "success": int((status == "success").sum()), "failed": int((status != "success").sum()),
            "median_seconds": float(latency.median() / 1000) if len(latency) else None,
            "texts": len(texts), "from_llm": texts.count("llm"), "from_template": texts.count("template"),
            "last_call": calls["timestamp"].max() if len(calls) else None}


def llm_by_agent(records):
    calls = records.get("calls")
    if not len(calls):
        return pd.DataFrame(columns=["Agent", "Calls", "Successful", "Failed", "Last call"])
    rows = []
    for agent, group in calls.groupby("agent"):
        ok = (group["status"].astype(str) == "success").sum()
        rows.append({"Agent": AGENTS.get(agent, agent), "Calls": len(group), "Successful": int(ok),
                     "Failed": int(len(group) - ok), "Last call": fmt.clock(group["timestamp"].max())})
    return pd.DataFrame(rows)


def failures(records, limit=5):
    frame = records.get("failures").sort_values("timestamp", ascending=False, kind="stable").head(limit)
    return [(row["timestamp"], AGENTS.get(row["agent"], row["agent"]), str(row.get("status") or ""),
             str(row.get("error") or "No error text recorded")[:300]) for _, row in frame.iterrows()]


def active_alerts(records, now):
    """Published alerts (the Hopsworks table `alerts`) whose hazard time is still ahead and whose forecast is at most
    24 hours old. Test runs publish nothing, so they never appear here."""
    frame = records.get("alerts")
    if not len(frame) or "target_time" not in frame.columns:
        return frame.iloc[0:0]
    target = pd.to_datetime(frame["target_time"], utc=True, errors="coerce")
    keep = (target > now) & (frame["timestamp"] > pd.Timestamp(now) - pd.Timedelta(hours=24))
    return frame[keep].assign(target_time=target[keep]).sort_values("target_time")


def latest_report(records):
    frame = records.get("reports")
    return None if not len(frame) else frame.sort_values("timestamp").iloc[-1]


# ---------- drift checks ----------
def latest_drift(records):
    """The rows of the newest saved drift check (the table drift_log), or an empty frame."""
    frame = records.get("drift")
    if not len(frame):
        return frame
    newest = frame.loc[frame["timestamp"].idxmax(), "run_id"]
    return frame[frame["run_id"] == newest].reset_index(drop=True)


def drift_rows(rows, kind):
    """The checks of one kind ('data' or 'model') as a table in plain words."""
    rows = rows[rows["drift_type"] == kind] if len(rows) else rows
    out = []
    for _, r in rows.iterrows():
        status = str(r.get("status"))
        score, threshold, n = _float(r.get("score")), _float(r.get("threshold")), _int(r.get("n_samples"))
        end = r["timestamp"]
        hours = LIVE_WINDOW_HOURS if kind == "data" else MODEL_WINDOW_HOURS
        need = f"{MIN_LIVE_HOURS} live hours" if kind == "data" else f"{MIN_RESOLVED} forecasts from {MIN_FORECAST_ORIGINS} hours"
        name = fmt.METRICS.get(r.get("metric"), (str(r.get("metric")),))[0]
        feature = str(r.get("feature_name") or "")
        if feature.startswith("wind_dir_"):
            name += " (east–west part)" if feature.endswith("sin") else " (north–south part)"
        out.append({
            "Check": name,
            "Result": state_word(status if status in STATES else "unknown"),
            "Score": fmt.NO_VALUE if score is None else f"{score:.2f}",
            "Drift from": fmt.NO_VALUE if threshold is None else f"{threshold:g}",
            "Data used": fmt.NO_VALUE if n is None else f"{count(n, 'live hour' if kind == 'data' else 'forecast')} (need {need})",
            "Window": f"{fmt.clock(end - pd.Timedelta(hours=hours))} to {fmt.clock(end)}",
            "Reason": str(r.get("details") or "Not recorded"),
        })
    return pd.DataFrame(out)


def drift_scores(rows, kind):
    """For the chart: the score of each check that was really assessed. Checks without enough data have no score and
    are left out (the table lists them), so they never look like a score of 0."""
    rows = rows[(rows["drift_type"] == kind) & (rows["status"].astype(str) != "insufficient_data")] if len(rows) else rows
    table = drift_rows(rows, kind)
    if not len(table):
        return pd.DataFrame(columns=["label", "value"])
    return pd.DataFrame({"label": table["Check"], "value": pd.to_numeric(rows["score"], errors="coerce").to_numpy()}).dropna()


def drift_verdict(rows):
    """(state, sentence) for one saved drift check. Insufficient data is never counted as 'no drift'."""
    if not len(rows):
        return "unknown", "No drift check has been saved."
    status = rows["status"].astype(str)
    drift, short = int((status == "drift").sum()), int((status == "insufficient_data").sum())
    assessed = len(rows) - short
    if drift:
        return "drift", f"Drift in {drift} of {len(rows)} checks."
    if not assessed:
        return "not_assessed", f"Not assessed: none of the {len(rows)} checks had enough data."
    if short:
        return "partly", f"No drift in {assessed} checks; {short} could not be assessed (not enough data)."
    return "ok", f"No drift in any of the {len(rows)} checks."


def later_checks(records, after):
    """Drift checks recorded after the newest saved one (test runs keep no table rows), newest first."""
    frame = _decisions(records)
    frame = frame[frame["decision"] == "drift_check_finished"]
    if after is not None:
        frame = frame[frame["timestamp"] > after]
    return [(row["timestamp"], *drift_outcome(row["info"])) for _, row in
            frame.sort_values("timestamp", ascending=False, kind="stable").iterrows()]


# ---------- retraining ----------
def retrain_requests(records):
    """Times at which the Drift Agent asked for a retraining check (newest first). A request trains nothing."""
    times = set()
    drift = records.get("drift")
    if len(drift) and "action" in drift.columns:
        times |= set(drift.loc[drift["action"] == "retrain_requested", "timestamp"])
    for _, row in _decisions(records).iterrows():
        if row["decision"] == "drift_check_finished" and row["info"].get("retrain") in (True, "True", "true"):
            times.add(row["timestamp"])
    return sorted(times, reverse=True)


def retrain_runs(records):
    """Recorded retraining runs, newest first, in plain words."""
    frame = records.get("retrain")
    out = []
    for _, r in frame.sort_values("timestamp", ascending=False, kind="stable").iterrows():
        status = str(r.get("status"))
        word, text = RETRAIN_STATUS.get(status, ("Not recorded", "The result was not recorded."))
        checks = [c for c in (r.get("checks") if isinstance(r.get("checks"), list) else []) if isinstance(c, dict)]
        decisions = [d for d in (r.get("decisions") if isinstance(r.get("decisions"), list) else []) if isinstance(d, dict)]
        out.append({
            "time": r["timestamp"], "trigger": {"drift": "Drift request", "manual": "Project owner"}.get(r.get("trigger"), "Not recorded"),
            "mode": RETRAIN_MODES.get(r.get("mode"), "Not recorded"), "result": word, "text": text,
            "trained": bool(r.get("trained")) if r.get("trained") is not None else None,
            "registered": [f"{fmt.METRICS.get(d.get('metric'), (d.get('metric'),))[0]} v{d['new_version']}"
                           for d in decisions if d.get("action") == "registered" and d.get("new_version")],
            "checks": [(CHECKS.get(c.get("name"), str(c.get("name"))), bool(c.get("ok")), bool(c.get("required", True)),
                        str(c.get("detail") or "")) for c in checks],
            "error": r.get("error") if isinstance(r.get("error"), str) else "",
        })
    return out


def retrain_ladder(records):
    """The four steps, counted separately so a request is never read as a new model."""
    runs_ = retrain_runs(records)
    return {"requests": len(retrain_requests(records)), "runs": len(runs_),
            "trained": sum(bool(r["trained"]) for r in runs_), "registered": sum(len(r["registered"]) for r in runs_)}


# ---------- models ----------
def model_table(view, drift_rows_=None):
    """The models in use, with the errors stored in the model files and, when assessed, the recent model-drift ratio."""
    from dashboard.explore import model_facts

    recent = {}
    if drift_rows_ is not None and len(drift_rows_):
        for _, r in drift_rows_[drift_rows_["drift_type"] == "model"].iterrows():
            recent[r["metric"]] = r
    out = []
    for metric in fmt.METRICS:
        facts = model_facts(view, metric)
        status = view.result.models.get(metric, {})
        evaluation = status.get("evaluation") or {}
        live = recent.get(metric)
        if live is None:
            recent_text = "No check saved"
        elif str(live.get("status")) == "insufficient_data":
            recent_text = f"Not enough data ({_int(live.get('n_samples')) or 0} of {MIN_RESOLVED} forecasts)"
        else:
            ratio = _float(live.get("score"))
            recent_text = (f"{ratio:.2f} × the tested error ({state_word(str(live.get('status')))})" if ratio is not None
                           else "Not recorded")
        out.append({
            "Metric": fmt.METRICS[metric][0],
            "Model": (str(facts["model_type"]).replace("_", " ").capitalize() if facts["model_type"] else fmt.NO_VALUE)
            + (f" v{facts['version']}" if facts["version"] is not None else ""),
            "State": {"ok": "Loaded", "unavailable": "Not loaded"}.get(status.get("status"), str(status.get("status") or "Not recorded").capitalize()),
            "Trained": fmt.day(facts["trained_at"]),
            "Tested error (RMSE)": fmt.amount(metric, evaluation.get("rmse")) if "rmse" in evaluation else "Not recorded",
            "Simple rule (RMSE)": fmt.amount(metric, evaluation.get("naive_rmse")) if "naive_rmse" in evaluation else "Not recorded",
            "Better than the rule": fmt.NO_VALUE if facts["better_by"] is None else f"{facts['better_by']:.0f}%",
            "Recent error": recent_text,
        })
    return pd.DataFrame(out)


def improvement_rows(view):
    """For the bar chart: by how much each model's tested error is below the simple rule (%), only where both are stored."""
    from dashboard.explore import model_facts

    rows = [(fmt.METRICS[m][0], model_facts(view, m)["better_by"]) for m in fmt.METRICS]
    return pd.DataFrame([(n, b) for n, b in rows if b is not None], columns=["metric", "better_by"])


# ---------- explanations (SHAP, docs/explain/) ----------
PARTS = {"roll_3h": "average of the last 3 h", "roll_24h": "average of the last 24 h", "diff_1h": "change in the last hour",
         "diff_3h": "change in the last 3 h", "lag_24h": "24 h earlier"}
SPECIAL = {"hour_sin": "Time of day (part 1)", "hour_cos": "Time of day (part 2)", "is_raining": "Raining now",
           "wind_dir_sin": "Wind direction (east–west)", "wind_dir_cos": "Wind direction (north–south)"}


def feature_label(name):
    """'aqi_roll_3h' -> 'Air quality index, average of the last 3 h'."""
    if name in SPECIAL:
        return SPECIAL[name]
    for metric in sorted(fmt.METRICS, key=len, reverse=True):
        if name == metric:
            return f"{fmt.METRICS[metric][0]} now"
        if name.startswith(metric + "_") and name[len(metric) + 1:] in PARTS:
            return f"{fmt.METRICS[metric][0]}, {PARTS[name[len(metric) + 1:]]}"
    return name


def explained_versions(folder=EXPLAIN_DIR):
    """metric -> (model type, registry version) for which the explanations were made, from explain_summary.md."""
    path = Path(folder) / "explain_summary.md"
    if not path.exists():
        return {}
    found = re.findall(r"^## (\w+): (\w+) \(registry version (\d+)\)", path.read_text(encoding="utf-8"), re.M)
    return {metric: (kind, int(version)) for metric, kind, version in found}


def shap_top(metric, n=8, folder=EXPLAIN_DIR):
    """The n inputs with the largest average effect on the forecast of one metric, as a share of all effects (%).
    Wind direction is predicted in two parts (sin, cos); their effects are added. Empty when there is no file."""
    path = Path(folder) / "shap_importance.csv"
    if not path.exists():
        return pd.DataFrame(columns=["feature", "label", "share"])
    table = pd.read_csv(path)
    table = table[table["metric"] == metric]
    if not len(table):
        return pd.DataFrame(columns=["feature", "label", "share"])
    effect = table.groupby("feature")["mean_abs_shap"].sum()
    share = (effect / effect.sum() * 100).sort_values(ascending=False).head(n)
    return pd.DataFrame({"feature": share.index, "label": [feature_label(f) for f in share.index], "share": share.values})


def explanation_note(view, metric, folder=EXPLAIN_DIR):
    """Which model the explanation describes, and whether that is still the model in use."""
    made_for = explained_versions(folder).get(metric)
    if made_for is None:
        return "It is not recorded which model version these explanations describe."
    kind, version = made_for
    current = view.result.models.get(metric, {})
    text = f"Computed for the {kind.replace('_', ' ')} model, version {version}."
    if current.get("version") is not None and current["version"] != version:
        text += f" The model in use is version {current['version']}, so this may be out of date."
    elif current.get("version") is None:
        text += " The version of the model in use is not known here, so check that they match."
    return text


# ---------- LIME: why one saved forecast came out as it did (docs/explain/lime_latest.csv) ----------
# Made once by src/explain/explain.py (Day 12) for the newest complete data hour at that time. The dashboard only reads
# the saved result: making a new one needs the lime package and the full training data, which a deployment does not have.
LIME_FILE = "lime_latest.csv"
LIME_COLUMNS = ["metric", "estimator", "origin_time", "rule", "weight"]
LIME_PARTS = {"wind_dir": ["wind_dir_sin", "wind_dir_cos"]}
# What one unit of a LIME weight means for each explained output (models forecast the 24-hour change; the rain model
# gives the chance of rain itself, so its weights are in probability).
LIME_UNITS = {"aqi": ("US AQI points", 1), "temp": ("°C", 1), "humidity": ("percentage points of humidity", 1),
              "precip": ("mm/h", 1), "rain_prob": ("percentage points of chance of rain", 100),
              "uv_index": ("UV index points", 1), "wind_speed": ("m/s", 1),
              "wind_dir_sin": ("on the east–west part (which runs from −1 to 1)", 1),
              "wind_dir_cos": ("on the north–south part (which runs from −1 to 1)", 1)}
LIME_PART_TITLES = {"wind_dir_sin": "East–west part of the wind direction", "wind_dir_cos": "North–south part of the wind direction"}
_NUMBER = r"-?\d+(?:\.\d+)?"
_RULES = [  # LIME's rule formats -> words
    (re.compile(rf"^({_NUMBER}) < (\w+) <= ({_NUMBER})$"), lambda m: (m[2], f"between {m[1]} and {m[3]}")),
    (re.compile(rf"^(\w+) <= ({_NUMBER})$"), lambda m: (m[1], f"at most {m[2]}")),
    (re.compile(rf"^(\w+) < ({_NUMBER})$"), lambda m: (m[1], f"below {m[2]}")),
    (re.compile(rf"^(\w+) > ({_NUMBER})$"), lambda m: (m[1], f"above {m[2]}")),
    (re.compile(rf"^(\w+) >= ({_NUMBER})$"), lambda m: (m[1], f"at least {m[2]}")),
    (re.compile(r"^(\w+)=(\d)$"), lambda m: (m[1], "yes" if m[2] == "1" else "no")),
]


def parse_rule(rule):
    """'aqi_roll_3h > 178.00' -> ('aqi_roll_3h', 'above 178.00'); None for a format LIME does not write."""
    for pattern, words in _RULES:
        found = pattern.match(str(rule).strip())
        if found:
            return words(found)
    return None


def rule_text(rule):
    """The rule in words: 'Air quality index, average of the last 3 h: above 178.00'."""
    parsed = parse_rule(rule)
    if parsed is None:
        return str(rule)
    feature, condition = parsed
    return f"{feature_label(feature)}: {condition}"


def lime_reasons(metric, folder=EXPLAIN_DIR, known=None):
    """(rows, problems). rows: estimator, rule, weight, feature, label, text, one row per saved LIME condition of `metric`
    that passes every check; problems: what was left out and why, in words. Nothing is changed or re-weighted.
    Checks: the file and its columns exist, the part belongs to the metric, one data hour, a finite weight, and a rule
    that names one of the model's input features."""
    from src.training.data import feature_columns

    empty = pd.DataFrame(columns=["estimator", "rule", "weight", "feature", "label", "text"])
    path = Path(folder) / LIME_FILE
    if not path.exists():
        return empty, [f"No LIME file was found ({path.as_posix()})."]
    try:
        table = pd.read_csv(path)
    except Exception as error:
        return empty, [f"The LIME file cannot be read ({type(error).__name__})."]
    missing = [c for c in LIME_COLUMNS if c not in table.columns]
    if missing:
        return empty, ["The LIME file is missing the columns " + ", ".join(missing) + "."]
    table = table[table["metric"] == metric].copy()
    if not len(table):
        return empty, [f"The LIME file has no explanation for {fmt.METRICS.get(metric, (metric,))[0].lower()}."]
    known = set(feature_columns()) if known is None else set(known)
    problems = []
    parts = LIME_PARTS.get(metric, [metric])
    wrong_part = ~table["estimator"].isin(parts)
    if wrong_part.any():
        problems.append(f"{int(wrong_part.sum())} rows belong to another model part and are not shown.")
    if table["origin_time"].nunique() > 1:
        return empty, ["The LIME file mixes explanations of different hours for this output, so none is shown."]
    table["weight"] = pd.to_numeric(table["weight"], errors="coerce")
    bad_weight = ~np.isfinite(table["weight"].to_numpy(float, na_value=np.nan))
    if bad_weight.any():
        problems.append(f"{int(bad_weight.sum())} rows have no valid weight and are not shown.")
    parsed = table["rule"].map(parse_rule)
    table["feature"] = parsed.map(lambda p: p[0] if p else None)
    unknown = table["feature"].isna() | ~table["feature"].isin(known)
    if (unknown & ~wrong_part & ~bad_weight).any():
        problems.append(f"{int((unknown & ~wrong_part & ~bad_weight).sum())} rows name an input the model does not "
                        "use and are not shown.")
    table = table[~wrong_part & ~bad_weight & ~unknown]
    table["label"] = [feature_label(f) for f in table["feature"]]
    table["text"] = [rule_text(r) for r in table["rule"]]
    return table[["estimator", "rule", "weight", "feature", "label", "text"]].reset_index(drop=True), problems


def lime_origin(folder=EXPLAIN_DIR):
    """The data hour (UTC) the saved LIME explanations describe, or None when the file is missing or mixes hours."""
    path = Path(folder) / LIME_FILE
    if not path.exists():
        return None
    try:
        times = pd.to_datetime(pd.read_csv(path, usecols=["origin_time"])["origin_time"], utc=True, errors="coerce")
    except Exception:
        return None
    times = times.dropna().unique()
    return pd.Timestamp(times[0]) if len(times) == 1 else None


def lime_effect(estimator, weight):
    """'pushed the forecast up by 62.2 US AQI points' (weights rounded for reading; the table keeps them exact)."""
    unit, scale = LIME_UNITS.get(estimator, ("", 1))
    size = abs(float(weight)) * scale
    digits = 3 if size < 0.1 else 2 if size < 10 else 1
    direction = "up" if weight > 0 else "down"
    return f"pushed the forecast {direction} by {size:.{digits}f} {unit}".strip()


def lime_chart_rows(rows, estimator):
    """For charts.effect_chart: label, value (in the unit of LIME_UNITS), text."""
    unit, scale = LIME_UNITS.get(estimator, ("", 1))
    part = rows[rows["estimator"] == estimator]
    values = part["weight"].astype(float) * scale
    return pd.DataFrame({"label": part["text"].to_numpy(), "value": values.to_numpy(),
                         "text": [f"{v:+.{3 if abs(v) < 0.1 else 2 if abs(v) < 10 else 1}f}" for v in values]})


def lime_context(view, metric, folder=EXPLAIN_DIR):
    """The facts an examiner needs next to a LIME chart: method, model, which forecast, and the target."""
    origin = lime_origin(folder)
    made_for = explained_versions(folder).get(metric)
    model = (f"{made_for[0].replace('_', ' ').capitalize()}, version {made_for[1]}" if made_for else
             "Not recorded which model version")
    target = origin + pd.Timedelta(hours=24) if origin is not None else None
    explains = ("the chance of rain at the target hour" if metric == "rain_prob" else
                "the forecast change over 24 hours (forecast = value at the data hour + change)")
    return {"model": model, "origin": origin, "target": target, "explains": explains,
            "note": explanation_note(view, metric, folder)}


# ---------- the hourly runner ----------
STAGES = {"preflight": "Check settings", "fill_gaps": "Recover missing hours", "collect": "Collect new data",
          "agents": "Run the agent graph", "retrain_plan": "Plan retraining"}
STAGE_STATES = {"ok": "done", "failed": "failed", "skipped": "skipped", "not_needed": "not_run"}
RUN_MODES = {"dry-run": "Test run (nothing written)", "collect": "Collect data", "live": "Collect data and publish",
             "off": "Off"}


def latest_hourly(records):
    """The newest hourly runner summary in plain words, or None."""
    if not records.hourly:
        return None
    s = records.hourly[-1]
    stages = [(STAGES.get(st.get("name"), str(st.get("name"))), STAGE_STATES.get(st.get("status"), "unknown"),
               str(st.get("detail") or ""), _int(st.get("attempts"))) for st in s.get("stages") or [] if isinstance(st, dict)]
    return {"run_id": s.get("run_id"), "start": _time(s.get("started_at")), "end": _time(s.get("finished_at")),
            "mode": RUN_MODES.get(s.get("mode"), str(s.get("mode") or "Not recorded")),
            "state": STAGE_STATES.get(s.get("status"), "unknown"), "stages": stages,
            "errors": [(name, detail) for name, state, detail, _ in stages if state == "failed"]}
