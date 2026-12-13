"""Shared state passed between the LangGraph nodes (Day 18).

LangGraph runs one node at a time. Each node reads what it needs from the state and returns
a dict with only the keys it changed; LangGraph merges that dict into the state. Two keys,
`steps` and `errors`, are lists that ACCUMULATE (the `operator.add` reducer appends), so every
node can add to them without overwriting what earlier nodes wrote.

The state lives in memory for one run only (no checkpointer), so it may hold DataFrames and
the AgentLogger.
"""
import operator
from typing import Annotated, Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # ---- run settings (set once by run_graph) ----
    run_id: str
    now: Any                      # pd.Timestamp (UTC) of this run
    dry_run: bool                 # True: nothing is written to Hopsworks or GitHub outputs
    use_llm: bool                 # False: templates only
    offline: bool                 # True: local feature cache, no Hopsworks reads
    trigger: str                  # report trigger: "auto" (daily / new alert), "manual", "daily", "new_alert"
    run_drift: bool               # False: skip the drift node
    logger: Any                   # one AgentLogger for the whole run, flushed once at the end

    # ---- data ----
    features: Any                 # prepared weather_features frame (index = UTC hour)
    champions: dict               # {metric: (model, meta) or None}

    # ---- forecast ----
    curve: Any                    # future-only 24 h forecast rows (forecast.future_curve)
    curve_status: dict            # {"ok", "reason", "future_hours", "age_hours", ...}

    # ---- forecast ledger (Day 19) ----
    record_ledger: bool           # False: skip the ledger write
    ledger: dict                  # plan_ledger_write report + "status" and "written"

    # ---- alert agent ----
    alerts: list                  # every alert dict of this run
    new_alerts: list              # alerts that are new or escalated since the previous run

    # ---- report agent ----
    report_trigger: str           # the trigger actually used ("" when no report is needed)
    report: Optional[dict]        # the weather report dict, or None

    # ---- drift agent ----
    drift: Optional[dict]         # {"outcome", "forecast_counts", "live_hours"} from run_drift_checks

    # ---- bookkeeping (accumulating lists) ----
    steps: Annotated[list, operator.add]    # "node:result" entries, in execution order
    errors: Annotated[list, operator.add]   # {"node", "error"} for every failed node
