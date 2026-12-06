"""Agent logging: every LLM call, every failed call, and every agent decision.

Rows are collected in memory during a run and written ONCE at the end (one insert
per feature group), because every Hopsworks insert starts a background job.
A local copy is always appended to logs/*.jsonl as a backup.
"""
import uuid
from pathlib import Path

import pandas as pd

LOG_DIR = Path("logs")

TABLES = {  # name -> (primary key, description)
    "agent_call_log": (["call_id"], "Every LLM call: prompt, response, latency, status"),
    "agent_failure_log": (["call_id"], "Every failed LLM call with its error"),
    "agent_decision_log": (["decision_id"], "Every agent decision with details"),
}


def _now():
    return pd.Timestamp.now(tz="UTC")


class AgentLogger:
    def __init__(self, run_id):
        self.run_id = run_id
        self.calls, self.failures, self.decisions = [], [], []

    def log_call(self, agent, model, prompt, response, latency_ms, status, attempt, error=""):
        call_id = uuid.uuid4().hex
        row = {
            "call_id": call_id, "timestamp": _now(), "run_id": self.run_id, "agent": agent,
            "model": model, "prompt": prompt, "response": response or "",
            "latency_ms": float(latency_ms), "status": status, "attempt": int(attempt),
        }
        self.calls.append(row)
        if status != "success":
            self.failures.append({
                "call_id": call_id, "timestamp": row["timestamp"], "run_id": self.run_id,
                "agent": agent, "model": model, "status": status, "error": error or "",
                "attempt": int(attempt),
            })
        return call_id

    def log_decision(self, agent, decision, details=None):
        import json

        self.decisions.append({
            "decision_id": uuid.uuid4().hex, "timestamp": _now(), "run_id": self.run_id,
            "agent": agent, "decision": decision, "details": json.dumps(details or {}, default=str),
        })

    def frames(self):
        return {
            "agent_call_log": pd.DataFrame(self.calls),
            "agent_failure_log": pd.DataFrame(self.failures),
            "agent_decision_log": pd.DataFrame(self.decisions),
        }

    def flush(self, upload=True):
        """Save a local backup, then (optionally) upload each table once. Never crashes the run."""
        LOG_DIR.mkdir(exist_ok=True)
        counts = {}
        for name, df in self.frames().items():
            counts[name] = len(df)
            if df.empty:
                continue
            with open(LOG_DIR / f"{name}.jsonl", "a", encoding="utf-8") as file:
                file.write(df.to_json(orient="records", lines=True, date_format="iso") + "\n")
            if upload:
                try:
                    from src.agents.storage import write_fg

                    key, description = TABLES[name]
                    write_fg(name, df, key, description)
                except Exception as error:
                    print(f"[WARNING] Could not upload {name} to Hopsworks (local backup kept): {error}")
        self.calls, self.failures, self.decisions = [], [], []
        return counts