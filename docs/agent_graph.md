# Agent orchestration with LangGraph (Day 18)

Until Day 17 the three agents (Alert, Weather Report, Drift) were separate scripts, and each one loaded the data and built the forecast curve itself. From Day 18, `src/agents/graph.py` runs them as **one LangGraph graph**:
- the data is loaded once;
- the forecast curve is built once;
- the agents share their results through one state object;
- the routing decides which agents run.

## 1. Files

| File | Purpose |
|---|---|
| `src/agents/state.py` | `AgentState`: the shared state (a `TypedDict`). |
| `src/agents/graph.py` | The nodes, the routing functions, `build_graph`, `run_graph`, the `Services` I/O object and the CLI. |
| `src/agents/graph_test.py` | Offline tests, using fake services. |

## 2. The graph

```mermaid
graph TD;
    START([start]) --> load_data
    load_data -. data loaded .-> forecast
    load_data -. load failed .-> finish
    forecast --> record_forecast
    record_forecast -. curve usable .-> alert
    record_forecast -. stale data / low coverage / failed .-> drift
    alert -. ok .-> plan_report
    alert -. failed .-> drift
    plan_report -. report needed .-> report
    plan_report -. not needed .-> drift
    report --> drift
    drift --> finish
    finish --> END([end])
```

Dotted arrows are conditional edges. When the run is started with `run_drift=False` (`--no-drift`), every arrow into `drift` goes to `finish` instead. `python -m src.agents.graph --mermaid` prints the diagram generated from the code.

| Node | Wraps (existing code, not rewritten) | Writes to the state |
|---|---|---|
| `load_data` | `training.data.load_features_any` + `prepare_features`, `forecast.load_champions` | `features`, `champions` |
| `forecast` | `forecast.future_curve`, `alert_agent.curve_usable` (logs `forecast_curve_ok` / `skipped_<reason>`) | `curve`, `curve_status` |
| `record_forecast` (Day 19) | `forecast.make_forecast(n_origins=1)` (the rows `run_forecast` writes), `ledger.plan_ledger_write`, `ledger.existing_ledger_keys`, `ledger.write_ledger(wait=True)` | `ledger` (a report: status, valid, rejected, champion, naive_fallback, already_in_ledger, written) |
| `alert` | `alert_agent.run_alert_agent`, `read_previous_levels`, `save_alerts` | `alerts`, `new_alerts` |
| `plan_report` | `report_agent.report_needed`, `read_last_report_time` | `report_trigger` |
| `report` | `report_agent.run_report_agent`, `forecast.current_conditions`, `save_report` | `report` |
| `drift` | `drift_agent.run_drift_checks` (extracted from `drift_agent.main` on Day 18; same behaviour) | `drift` |
| `finish` | `AgentLogger.flush`: **one** flush per run | — |

## 3. Routing rules
- **Unusable forecast curve → no alerts, no report.** `future_curve` returns status `stale_data` (newest row more than 3 h old) or `low_coverage` (fewer than 18 future hours). Publishing from such a curve would describe the past or a partial day. The drift step still runs, because monitoring does not depend on a usable forecast.
- **Report trigger.**
  - `--trigger auto` (the default) uses the existing rule: write a report after a new or escalated alert, or once per Pakistan day after 06:00.
  - `manual`, `daily` and `new_alert` always write a report.
  - In a dry run, earlier reports and alerts are not read, so every alert counts as new.
- **Failures are contained.**
  - Each node is wrapped by `guarded(name, on_error)`. An exception becomes an entry in `state["errors"]` and a `node_failed` decision, and the node returns safe default values.
  - A failed load goes to `finish`.
  - A failed forecast counts as an unusable curve.
  - A failed alert step skips the report, because a report without its hazards would be wrong, but drift still runs.
  - A failed drift step still reaches `finish`.
- **Forecast Ledger (Day 19):** `record_forecast` runs on every run that has data, whether or not the curve is usable.
  - **Validation** (`validate_ledger_rows`): rows are rejected for an origin in the future or more than 3 h old (`stale_origin`, which would be a retro-computed forecast), a target other than origin + 24 h, an unknown metric, a missing or non-finite value, or a repeated (origin, metric) among the valid rows.
  - **Duplicates:** an insert upserts on `(city, origin_key, metric)`. `existing_ledger_keys` reads only `origin_key` and `metric` for those origins, filtered on the Hopsworks side, and keys already present are never re-sent. So a graph run never overwrites a row from `run_forecast` or from an earlier run in the same hour.
  - **Fail safe:** when the keys cannot be read (offline, or a read error), nothing is written. A failed read or insert is contained like any node failure, and alerts and reports still run.
  - Naive fallbacks are written with their `naive_fallback` label (as `run_forecast` does), so the ledger records what the system really forecast. Model drift excludes them, and also excludes invalid rows (`drift_agent.eligible_forecasts`, `invalid` count).
  - The node logs one `ledger_<status>` decision: `written`, `dry_run`, `duplicate`, `nothing_valid`, `not_checked` or `disabled`.
- **Logs:** a single `AgentLogger` is shared by all nodes and flushed once in `finish`. `finish` also logs a `run_finished` decision with the steps and errors, and since Day 27 `dry_run` (true for a test run), which the Monitoring page shows.

## 4. State
- `steps` and `errors` use the `operator.add` reducer, so each node appends to them.
- Every other key is overwritten by the node that returns it.
- The state lives in memory for one run (no checkpointer), so it can hold DataFrames and the logger.

## 5. Testing without Hopsworks
- Every read and write goes through a `Services` dataclass: `load_features`, `load_champions`, `future_curve`, `current_conditions`, `read_previous_levels`, `save_alerts`, `read_last_report_time`, `save_report`, `run_drift`.
- `Services.default(local)` connects the real functions.
- `graph_test.py` passes fakes that record calls, and a `FakeLogger` that records flushes instead of writing files.
- It also runs one case through the real `forecast.future_curve`.

## 6. Commands

```
python -m src.agents.graph_test                                  # offline tests
python -m src.agents.graph --offline --local --dry-run --no-llm  # local cache, writes nothing to Hopsworks
python -m src.agents.graph --dry-run --no-llm                    # reads Hopsworks, writes nothing
python -m src.agents.graph --mermaid                             # print the diagram
python -m src.agents.graph --no-ledger --dry-run --no-llm       # without the ledger node
python -m src.agents.graph                                       # live: saves ledger rows, alerts, report, drift log (needs approval)
```

The standalone agents (`alert_agent`, `report_agent`, `drift_agent`) still work unchanged.

## 7. Known limits (for Days 19 and 22)
- `load_data` reads the whole `weather_features` table, because drift needs the training baseline. That read is slow and can hit the "Deadline Exceeded" cold-start error.
- `run_forecast` still writes without these checks. In the hourly workflow (Day 22), use the graph's `record_forecast` instead of `run_forecast`, or run `run_forecast` before the graph so the graph skips its keys as duplicates.
- Still open on Day 19: a verified end-to-end run that generates alerts and a report on fresh data, which needs the approved data refresh.
