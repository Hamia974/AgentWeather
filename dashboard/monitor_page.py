"""The Monitoring page (Day 27): what the agents did, whether the data or the models drifted, which models are in use
and why, whether retraining was asked for or done, and how the hourly runs went.

Only recorded facts are shown (dashboard/records.py); the plain-word interpretation is in dashboard/monitor.py.
Every section works on its own: a missing source gives a sentence, not an error.
"""
import pandas as pd
import streamlit as st

from dashboard import charts, monitor
from dashboard import components as ui
from dashboard import formatting as fmt
from src.agents.drift_agent import MIN_LIVE_HOURS, MIN_RESOLVED, PSI_DRIFT, RATIO_DRIFT

TABS = ["Agent runs", "Alerts and reports", "Drift", "Models", "Retraining", "Pipeline"]


def render(view, colors, records):
    _status(view, records)
    st.html(_summary(view, records))
    tabs = st.tabs(TABS)
    for tab, section in zip(tabs, (_runs, _alerts, _drift, _models, _retraining, _pipeline)):
        with tab:
            section(view, records, colors)


# ---------- top ----------
def _status(view, records):
    newest, age, old = monitor.freshness(records, view.now)
    where = {"demo": "Invented example records, not a record of any real run",
             "local": "Records saved on this computer", "local+hopsworks": "Records from Hopsworks and this computer",
             }.get(records.origin, "Records")
    seen = "before the time shown" if view.mode == "replay" or view.source == "demo" else "ago"
    facts = [where, "nothing recorded" if newest is None else
             f"newest {fmt.clock(newest)} ({fmt.duration(age)} {seen})" if age >= 1 / 60 else f"newest {fmt.clock(newest)}"]
    tone = "info" if view.source == "demo" else "error" if old else "good"
    st.html(f'<div class="aw-line"><span class="aw-dot" style="background:var(--aw-{tone})"></span>'
            f'<span>{ui.escape(" · ".join(facts))}</span></div>')
    if newest is not None and old and view.source != "demo":
        st.html(ui.note(f"The newest record is {fmt.duration(age)} old. The agents have not run since then, so this page "
                        "describes the system as it was, not as it is now."))
    for problem in records.problems:
        st.html(ui.note(problem))


def _summary(view, records):
    runs = monitor.runs(records)
    drift = monitor.latest_drift(records)
    drift_state, _ = monitor.drift_verdict(drift)
    later = monitor.later_checks(records, drift["timestamp"].max() if len(drift) else None)
    if later:  # a newer check (not saved in detail) says more about the present
        drift_state = later[0][1]
    hourly = monitor.latest_hourly(records)
    loaded = sum(s.get("status") == "ok" for s in view.result.models.values())
    ladder = monitor.retrain_ladder(records)
    return '<div class="aw-strip five">' + "".join([
        ui.card("Last agent run", monitor.state_word(runs.iloc[0]["state"]) if len(runs) else "None recorded", "",
                fmt.clock(runs.iloc[0]["start"]) if len(runs) else "No agent run is recorded"),
        ui.card("Drift", monitor.state_word(drift_state) if (len(drift) or later) else "No check recorded", "",
                f"Checked {fmt.clock(later[0][0] if later else drift['timestamp'].max())}" if (len(drift) or later) else ""),
        ui.card("Models", f"{loaded} of {len(view.result.models)} loaded", "",
                "Read from the Model Registry" if view.source == "live" else "Local copies of the registered models"),
        ui.card("Retraining", f"{ladder['registered']} registered", "",
                f"{monitor.count(ladder['requests'], 'request')}, {monitor.count(ladder['runs'], 'run')}, "
                f"{ladder['trained']} trained"),
        ui.card("Last hourly run", monitor.state_word(hourly["state"]) if hourly else "None recorded", "",
                f"{hourly['mode']}, {fmt.clock(hourly['start'])}" if hourly else "No summary on this computer"),
    ]) + "</div>"


def _missing(records, kind, text):
    """A clear empty state that tells 'nothing happened' from 'nothing could be read'."""
    from dashboard.records import NAMES

    st.caption(text if kind in records.found else f"No records of {NAMES.get(kind, kind)} are available here.")


def _hopsworks_only(view, records, kind, what, empty_text):
    """Alerts and reports are kept in Hopsworks only. Say why they are missing: not live, or not readable."""
    if kind in records.found:
        st.caption(empty_text)
    elif view.source == "live":
        st.caption(f"The published {what} could not be read from Hopsworks (see the note at the top).")
    else:
        st.caption(f"Published {what} are kept in Hopsworks only. Choose Live (Hopsworks) to see them.")


# ---------- tabs ----------
def _runs(view, records, colors):
    runs = monitor.runs(records)
    st.html(ui.section("Recent agent runs", "One run is one start of the agent graph or of a single agent, newest first"))
    if not len(runs):
        _missing(records, "decisions", "No agent run is recorded.")
        return
    shown = runs.head(30)
    st.dataframe(pd.DataFrame({
        "Started (Pakistan)": [fmt.clock(t) for t in shown["start"]],
        "What ran": [monitor.AGENTS.get(k, k) for k in shown["kind"]],
        "Result": [monitor.state_word(s) for s in shown["state"]],
        "Test run": ["Yes" if t is True else "No" if t is False else "Not recorded" for t in shown["test"]],
        "What happened": shown["summary"],
    }), hide_index=True, width="stretch", height=min(38 + 35 * len(shown), 420),
        column_config={"What happened": st.column_config.TextColumn(width="large")})
    st.caption("A test run (--dry-run) publishes nothing: no alert, report, forecast or log reaches Hopsworks. "
               "Older runs did not record whether they were tests.")

    graph_runs = runs[runs["kind"] == "graph"]
    if not len(graph_runs):
        return
    st.html(ui.section("Steps of one run", "The agent graph runs these steps in this order; some are skipped on purpose"))
    choice = st.selectbox("Run", list(graph_runs["run_id"]), key="run_choice",
                          format_func=lambda r: _run_label(graph_runs[graph_runs["run_id"] == r].iloc[0]))
    steps = monitor.steps(records, choice)
    if steps:
        st.html(ui.step_list(steps))
    else:
        st.caption("This run did not record its steps.")


def _run_label(row):
    return f"{fmt.clock(row['start'])} · {monitor.state_word(row['state'])}" + (" · test" if row["test"] is True else "")


def _alerts(view, records, colors):
    st.html(ui.section("Active alerts", "Published alerts whose hazard is still ahead"))
    active = monitor.active_alerts(records, view.now)
    if len(active):
        st.html(ui.alert_cards(active))
    else:
        _hopsworks_only(view, records, "alerts", "alerts", "There is no active alert. Alerts from test runs are never "
                        "published, so they do not appear here.")

    st.html(ui.section("Latest weather report"))
    report = monitor.latest_report(records)
    if report is not None:
        st.html(ui.report_card(report))
    else:
        _hopsworks_only(view, records, "reports", "reports", "No report has been published.")

    left, right = st.columns(2)
    for column, agent in ((left, "alert_agent"), (right, "report_agent")):
        with column:
            st.html(ui.section(monitor.AGENTS[agent], "What it did in its recent runs"))
            history = monitor.agent_history(records, agent)
            if history:
                st.html(ui.entry_list(history))
            else:
                _missing(records, "decisions", "No activity is recorded.")

    st.html(ui.section("Language model (LLM)", "The agents ask an LLM for the wording only; fixed rules decide the alerts"))
    llm = monitor.llm_summary(records)
    st.html('<div class="aw-strip">' + "".join([
        ui.card("LLM calls", str(llm["calls"]), "", f"Last: {fmt.clock(llm['last_call'])}" if llm["last_call"] is not None else "None recorded"),
        ui.card("Successful", str(llm["success"]), "", "Answered in time" if llm["calls"] else ""),
        ui.card("Failed", str(llm["failed"]), "", "Timeouts and errors; a template was used" if llm["failed"] else "None"),
        ui.card("Texts written by the LLM", f"{llm['from_llm']} of {llm['texts']}", "",
                "The others come from templates: the LLM was off, failed, or its text was rejected" if llm["from_template"] else ""),
    ]) + "</div>")
    table = monitor.llm_by_agent(records)
    if len(table):
        st.dataframe(table, hide_index=True, width="stretch")
    failed = monitor.failures(records)
    if failed:
        st.html(ui.entry_list([(t, "failed", f"{agent}: {status}. {error}") for t, agent, status, error in failed]))
    st.caption("A text is rejected when it contains a number that is not in the facts; the agent then uses a template.")


def _drift(view, records, colors):
    rows = monitor.latest_drift(records)
    state, sentence = monitor.drift_verdict(rows)
    st.html(ui.section("Latest saved drift check", fmt.clock(rows["timestamp"].max()) if len(rows) else ""))
    if not len(rows):
        _missing(records, "drift", "No drift check has been saved yet.")
    else:
        st.html(f'<div class="aw-line">{ui.chip(state)}<span>{ui.escape(sentence)}</span></div>')
        st.html(ui.note(
            "Data drift asks whether the recent weather is unlike the same season in the training data. Model drift asks "
            "whether the recent forecasts are worse than when the models were tested. 'Not enough data' means the "
            "question could not be answered. It does not mean that nothing changed."))
        data_tab, model_tab = st.tabs(["Data drift", "Model drift"])
        with data_tab:
            st.caption(f"Score: how different the recent values are (PSI). 0 means the same; from {PSI_DRIFT} it counts as "
                       f"drift. It needs at least {MIN_LIVE_HOURS} hours that were really measured, not filled in or recovered.")
            _scores(rows, "data", PSI_DRIFT, colors)
            _table(monitor.drift_rows(rows, "data"), "No data drift checks in this record.")
        with model_tab:
            st.caption(f"Score: the recent error divided by the error measured when the model was tested. From {RATIO_DRIFT} "
                       f"it counts as drift. It needs at least {MIN_RESOLVED} recorded forecasts whose outcome is known.")
            _scores(rows, "model", RATIO_DRIFT, colors)
            _table(monitor.drift_rows(rows, "model"), "No model drift checks in this record.")
    later = monitor.later_checks(records, rows["timestamp"].max() if len(rows) else None)
    if later:
        st.html(ui.section("Later checks", "Test runs keep only a summary, no table rows"))
        st.html(ui.entry_list(later[:8]))


def _scores(rows, kind, threshold, colors):
    scores = monitor.drift_scores(rows, kind)
    if not len(scores):
        st.caption("No check of this kind had enough data, so there are no scores to draw.")
        return
    with st.container(border=True, key=f"card_drift_{kind}"):
        st.altair_chart(charts.bar_chart(scores, colors, unit="", decimals=2, limit=(threshold, f"Drift from {threshold:g}"),
                                         description=f"{kind} drift score per check, with the drift threshold"),
                        width="stretch", theme=None, key=f"drift_{kind}")


def _table(frame, empty_text):
    if len(frame):
        st.dataframe(frame, hide_index=True, width="stretch")
    else:
        st.caption(empty_text)


def _models(view, records, colors):
    st.html(ui.section("Models in use", "One model per metric, chosen on Day 10 because it beat the others on the same test data"))
    st.dataframe(monitor.model_table(view, monitor.latest_drift(records)), hide_index=True, width="stretch")
    st.caption("Tested error: root mean square error 24 hours ahead, stored in the model file when it was registered. "
               "The simple rule is “same as the day before”. Recent error: from the drift check, once enough forecasts "
               "have a known outcome. No number on this page is estimated by the dashboard.")
    improvement = monitor.improvement_rows(view)
    if len(improvement):
        st.html(ui.section("How much better than the simple rule", "Lower tested error than “same as the day before”, in percent"))
        with st.container(border=True, key="card_improvement"):
            st.altair_chart(charts.bar_chart(improvement.rename(columns={"metric": "label", "better_by": "value"}), colors,
                                             description="Percent lower error than the simple rule, per metric"),
                            width="stretch", theme=None, key="improvement")
    else:
        st.caption("The model files do not record their tested errors, so no comparison can be shown.")

    st.html(ui.section("What the models look at", "The inputs with the largest average effect on the forecast (SHAP)"))
    metric = st.pills("Explained metric", list(fmt.METRICS), default="aqi", required=True, key="explain_metric",
                      format_func=lambda m: fmt.METRICS[m][0])
    top = monitor.shap_top(metric)
    if not len(top):
        st.caption("No explanation file was found (docs/explain/shap_importance.csv).")
    else:
        with st.container(border=True, key="card_shap"):
            st.altair_chart(charts.bar_chart(top.rename(columns={"share": "value"}), colors,
                                             description=f"Share of the total effect per input, {fmt.METRICS[metric][0]}"),
                            width="stretch", theme=None, key="shap")
        st.caption(f"{monitor.explanation_note(view, metric)} The models forecast the change over 24 hours, so a large share "
                   "means the input moves that change a lot. It says what the model uses, not what causes the weather."
                   + (" Wind direction is forecast in two parts; their effects are added." if metric == "wind_dir" else ""))
    _lime(view, metric, colors)


def _lime(view, metric, colors):
    """LIME: the reasons behind one saved forecast, read from docs/explain/lime_latest.csv. Nothing is computed here."""
    st.html(ui.section("Why one past forecast came out as it did (LIME)",
                       "A saved explanation of one historical forecast, not of the forecast now"))
    rows, problems = monitor.lime_reasons(metric)
    if not len(rows):
        st.caption(" ".join(problems) or "No LIME explanation is available for this output.")
        return
    c = monitor.lime_context(view, metric)
    st.html('<div class="aw-strip">' + "".join([
        ui.card("Method", "LIME", "", "A simple model fitted around one forecast, to see which conditions moved it"),
        ui.card("Model", c["model"], "", c["note"]),
        ui.card("Forecast made from data of", fmt.clock(c["origin"]), "", "Pakistan time. Historical, not current"),
        ui.card("Forecast for", fmt.clock(c["target"]), "", f"LIME explains {c['explains']}"),
    ]) + "</div>")
    st.html(ui.effect_legend(colors))
    for part in monitor.LIME_PARTS.get(metric, [metric]):
        part_rows = monitor.lime_chart_rows(rows, part)
        if not len(part_rows):
            continue
        with st.container(border=True, key=f"card_lime_{part}"):
            unit = monitor.LIME_UNITS.get(part, ("", 1))[0]
            st.html(ui.plain_chart_title(monitor.LIME_PART_TITLES.get(part, fmt.METRICS[metric][0]), f"Weights in {unit}"))
            st.altair_chart(charts.effect_chart(part_rows, colors, description=f"LIME weights for {part}: positive pushed the "
                                                "forecast up, negative pushed it down"),
                            width="stretch", theme=None, key=f"lime_{part}")
        strongest = rows[rows["estimator"] == part].head(3)
        st.markdown("\n".join(f"- **{r.text}** {monitor.lime_effect(part, r.weight)}." for r in strongest.itertuples()))
    st.caption("How to read it: each bar is a condition that was true at that hour. LIME tried many small changes to the "
               "inputs and fitted a simple model to the answers; the weight is how much that condition moved this one "
               "forecast. The weights are approximate, describe only this forecast, and need not add up to it. "
               "The explanation was made once (Day 12) with the saved models and was checked to be reproducible; the "
               "dashboard does not make new ones." + (" Wind direction is forecast in two parts, explained separately; "
                                                       "their weights cannot be added." if metric == "wind_dir" else ""))
    if problems:
        st.caption(" ".join(problems))


def _retraining(view, records, colors):
    ladder = monitor.retrain_ladder(records)
    st.html(ui.section("From a request to a new model", "Four separate steps; each one needs the one before"))
    st.html('<div class="aw-strip">' + "".join([
        ui.card("1. Requests", str(ladder["requests"]), "", "The Drift Agent asked for a check. Nothing is trained."),
        ui.card("2. Runs", str(ladder["runs"]), "", "The controller checked whether retraining is allowed."),
        ui.card("3. Trained", str(ladder["trained"]), "", "New candidate models were trained and compared."),
        ui.card("4. Registered", str(ladder["registered"]), "", "A new version replaced a model in use."),
    ]) + "</div>")
    runs = monitor.retrain_runs(records)
    if not runs:
        _missing(records, "retrain", "No retraining run is recorded.")
    else:
        last = runs[0]
        st.html(ui.section("Latest retraining run", f"{fmt.clock(last['time'])} · {last['trigger']} · {last['mode']}"))
        st.html(f'<div class="aw-line">{ui.chip("done" if last["result"] == "New model registered" else "skipped" if not last["trained"] else "test", last["result"])}'
                f'<span>{ui.escape(last["text"])}</span></div>')
        if last["checks"]:
            st.html(ui.check_list(last["checks"]))
        if last["registered"]:
            st.html(ui.note("Registered: " + fmt.join_words(last["registered"]) + "."))
        if last["error"]:
            st.html(ui.note(f"Error: {last['error']}"))
        if len(runs) > 1:
            st.dataframe(pd.DataFrame([{"Started (Pakistan)": fmt.clock(r["time"]), "Started by": r["trigger"], "Mode": r["mode"],
                                        "Result": r["result"]} for r in runs]), hide_index=True, width="stretch")
    requests = monitor.retrain_requests(records)
    if requests:
        st.caption("Requests from the Drift Agent: " + ", ".join(fmt.clock(t) for t in requests[:5])
                   + (" and earlier." if len(requests) > 5 else ".")
                   + " Requests from before 12 Dec 2026 came from the older drift method.")


def _pipeline(view, records, colors):
    st.html(ui.section("Data", "The weather data behind this screen"))
    st.html(ui.status_line(view))
    hourly = monitor.latest_hourly(records)
    st.html(ui.section("Latest hourly run", "Recover missing hours, collect new data, run the agents"))
    if hourly is None:
        _missing(records, "hourly", "No hourly run has left a summary on this computer.")
    else:
        st.html(f'<div class="aw-line">{ui.chip(hourly["state"])}<span>{ui.escape(hourly["mode"])} · '
                f'{ui.escape(fmt.clock(hourly["start"]))}</span></div>')
        st.html(ui.step_list([(name, name, state, detail or ("Done" if state == "done" else "Not recorded"))
                              for name, state, detail, _ in hourly["stages"]]))
        for name, detail in hourly["errors"]:
            st.html(ui.note(f"{name} failed: {detail or 'no error text recorded'}"))
    st.caption("Only runs started on this computer leave a summary here (logs/hourly/). Runs on GitHub keep theirs as "
               "workflow artifacts on GitHub.")
