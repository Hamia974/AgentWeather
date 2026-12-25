"""Past forecasts: the genuine rows of the Forecast Ledger, shown as what they are (historical). No Streamlit here.

The live forecast (data.build_view) needs data from the last 3 hours and is hidden otherwise. This module does not
touch that rule. It reads forecasts that were saved when they were made, checks every row, and groups them by run:

  run     one execution of the forecast job (run_id), with one or more origin hours
  origin  the hour of the newest data a forecast was made from; its target is 24 hours later

Nothing is filled in: an hour or a metric that is not in the ledger is reported as missing, never estimated.
Read only: the ledger is read through storage.read_fg_if_exists, which never creates a table.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dashboard import formatting as fmt
from dashboard.data import SourceUnavailable, describe_failure, with_deadline
from src.forecast.forecast import HORIZON_HOURS, MAX_AGE_HOURS
from src.training.champions import METRICS

LEDGER_NAME = "forecast_ledger"
REQUIRED = ["origin_time", "target_time", "metric", "forecast_value", "model_type", "run_id", "created_at"]
# Values outside these limits cannot be a real forecast of Lahore's weather: the row is left out, not corrected.
LIMITS = {"aqi": (0, 1000), "temp": (-30, 60), "humidity": (0, 100), "precip": (0, 500), "rain_prob": (0, 1),
          "uv_index": (0, 20), "wind_speed": (0, 80), "wind_dir": (0, 360)}
REASONS = {
    "bad_time": "a time is missing, or the forecast was saved before its data existed",
    "bad_horizon": f"the target is not {HORIZON_HOURS} hours after the data",
    "unknown_metric": "the metric is not one of the eight forecast outputs",
    "invalid_value": "the value is missing or not a number",
    "out_of_range": "the value is impossible for this metric",
    "repeated": "the same run has more than one value for the same hour and metric",
}
MODEL_WORDS = {"ridge": "Ridge regression", "random_forest": "Random forest",
               "naive_fallback": "Fallback (same as the day before)"}
FALLBACK = "naive_fallback"


def read_ledger(read=None, seconds=None):
    """The whole forecast_ledger table (it is small), read only. An empty frame when the table does not exist.
    Raises SourceUnavailable with a safe reason; the error text itself is never shown (data.describe_failure)."""
    if read is None:
        from src.agents.storage import read_fg_if_exists
        from src.utils.config import HOPSWORKS_API_KEY

        if not HOPSWORKS_API_KEY:   # without a key the Hopsworks client would ask for one in the terminal
            raise SourceUnavailable("no Hopsworks API key is configured")
        read = lambda: read_fg_if_exists(LEDGER_NAME)  # noqa: E731
    try:
        frame = with_deadline("ledger", read, seconds)
    except SourceUnavailable:
        raise
    except Exception as error:
        print(f"[WARNING] Dashboard: Forecast Ledger read failed: {type(error).__name__}")
        raise SourceUnavailable(describe_failure(error)) from error
    return pd.DataFrame(columns=REQUIRED) if frame is None else frame


@dataclass
class Checked:
    rows: pd.DataFrame                                  # the rows that passed every check
    rejected: dict = field(default_factory=dict)        # reason -> number of rows left out
    missing_columns: list = field(default_factory=list)


def check_ledger(frame):
    """Keeps only rows that are certainly a forecast: known metric, finite and possible value, target exactly 24 h after
    its data hour, saved after that hour, and one value per (run, hour, metric). The first failed check names the reason."""
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        return Checked(pd.DataFrame(columns=REQUIRED), {}, missing)
    rows = frame.copy().reset_index(drop=True)
    for col in ("origin_time", "target_time", "created_at"):
        rows[col] = pd.to_datetime(rows[col], utc=True, errors="coerce")
    rows["forecast_value"] = pd.to_numeric(rows["forecast_value"], errors="coerce")
    rows["metric"] = rows["metric"].astype(str)
    rows["run_id"] = rows["run_id"].astype(str)
    value = rows["forecast_value"].to_numpy(float, na_value=np.nan)
    low = rows["metric"].map(lambda m: LIMITS.get(m, (np.nan, np.nan))[0]).to_numpy(float)
    high = rows["metric"].map(lambda m: LIMITS.get(m, (np.nan, np.nan))[1]).to_numpy(float)
    horizon = rows["target_time"] - rows["origin_time"] != pd.Timedelta(hours=HORIZON_HOURS)
    if "horizon_hours" in rows.columns:
        horizon |= pd.to_numeric(rows["horizon_hours"], errors="coerce") != HORIZON_HOURS
    checks = [  # first failing check wins
        (rows[["origin_time", "target_time", "created_at"]].isna().any(axis=1)
         | (rows["created_at"] < rows["origin_time"]), "bad_time"),
        (horizon, "bad_horizon"),
        (~rows["metric"].isin(METRICS), "unknown_metric"),
        (~np.isfinite(value), "invalid_value"),
        ((value < low) | (value > high), "out_of_range"),
    ]
    reason = pd.Series("", index=rows.index, dtype=object)
    for mask, name in checks:
        reason[(reason == "").to_numpy() & np.asarray(mask, dtype=bool)] = name
    passed = reason == ""
    # two values for one (run, hour, metric): there is no way to know which one is right, so neither is shown
    repeat = rows[passed].duplicated(["run_id", "origin_time", "metric"], keep=False)
    reason[repeat[repeat].index] = "repeated"
    counts = reason[reason != ""].value_counts().to_dict()
    return Checked(rows[reason == ""].reset_index(drop=True), {k: int(v) for k, v in counts.items()}, [])


@dataclass
class Run:
    run_id: str
    created: pd.Timestamp            # when the forecasts were saved
    first_origin: pd.Timestamp
    last_origin: pd.Timestamp        # the newest data the run used
    origins: int
    full_hours: list                 # target hours with all eight metrics
    window_missing: list             # hours of the 24 after last_origin without all eight metrics
    partial_hours: list              # target hours with some but not all metrics
    models: dict                     # model type -> number of values
    versions: list                   # model versions, as stored
    fallback: int                    # values made by the fallback rule

    @property
    def first_target(self):
        return self.first_origin + pd.Timedelta(hours=HORIZON_HOURS)

    @property
    def last_target(self):
        return self.last_origin + pd.Timedelta(hours=HORIZON_HOURS)

    @property
    def covered(self):
        """How many of the 24 hours after the newest data hour have a forecast for all eight metrics."""
        return HORIZON_HOURS - len(self.window_missing)

    @property
    def complete(self):
        return not self.window_missing

    @property
    def delay_hours(self):
        """Hours between the newest data and the moment the forecasts were saved."""
        return (self.created - self.last_origin) / pd.Timedelta(hours=1)

    @property
    def retro(self):
        """Computed later from older data (more than 3 h after its newest data hour), not when the data was new."""
        return self.delay_hours > MAX_AGE_HOURS

    @property
    def bootstrap(self):
        return self.run_id.startswith("bootstrap")

    @property
    def from_models(self):
        return sum(n for m, n in self.models.items() if m != FALLBACK)


def runs(rows):
    """One Run per run_id, the most useful first: most complete hours, then the newest."""
    found = []
    for run_id, part in rows.groupby("run_id"):
        per_hour = part.groupby("target_time")["metric"].nunique()
        full = sorted(per_hour[per_hour == len(METRICS)].index)
        last = part["origin_time"].max()
        window = pd.date_range(last + pd.Timedelta(hours=1), last + pd.Timedelta(hours=HORIZON_HOURS), freq="h")
        versions = sorted({int(v) for v in pd.to_numeric(part.get("model_version", pd.Series(dtype=float)),
                                                          errors="coerce").dropna()})
        found.append(Run(run_id, part["created_at"].max(), part["origin_time"].min(), last, part["origin_time"].nunique(),
                         full, [t for t in window if t not in set(full)], sorted(per_hour[per_hour < len(METRICS)].index),
                         part["model_type"].astype(str).value_counts().to_dict(), versions,
                         int((part["model_type"] == FALLBACK).sum())))
    return sorted(found, key=lambda r: (-len(r.full_hours), -r.created.value))


def run_table(rows, run_id):
    """One row per target hour of the run: the data hour it was made from, a column per metric, <metric>_fallback
    and <metric>_model. Only hours that are in the ledger; a metric that is missing stays empty (NaN)."""
    part = rows[rows["run_id"] == run_id]
    if not len(part):
        return pd.DataFrame()
    values = part.pivot(index="target_time", columns="metric", values="forecast_value").reindex(columns=METRICS)
    models = part.pivot(index="target_time", columns="metric", values="model_type").reindex(columns=METRICS)
    table = values.copy()
    for metric in METRICS:
        table[f"{metric}_fallback"] = (models[metric] == FALLBACK).to_numpy()
        table[f"{metric}_model"] = models[metric]
    origins = part.groupby("target_time")["origin_time"].first().rename("origin_time")
    return pd.concat([origins, table], axis=1).sort_index()


def chart_rows(table, metric):
    """Long table for charts.hourly_chart: every value is a forecast; nothing observed is mixed in."""
    if metric not in table.columns:
        return pd.DataFrame(columns=["time", "value", "kind", "fallback", "text"])
    part = table[[metric, f"{metric}_fallback"]].dropna(subset=[metric])
    frame = pd.DataFrame({"time": pd.to_datetime(part.index, utc=True), "value": part[metric].to_numpy(),
                          "kind": "Forecast", "fallback": part[f"{metric}_fallback"].astype(bool).to_numpy()})
    frame["text"] = [fmt.with_unit(metric, v) for v in frame["value"]]
    frame["value"] = pd.array([fmt.display_value(metric, v) for v in frame["value"]], dtype=float)
    return frame


def hour_table(table):
    """The numbers as text, for the table tab. '*' marks a fallback value; '–' a value that is not in the ledger."""
    out = []
    for t, row in table.iterrows():
        out.append({"Target hour (Pakistan)": fmt.clock(t), "Input data hour": fmt.clock(row["origin_time"]),
                    **{fmt.heading(m): fmt.number(m, row[m]) + ("*" if row[f"{m}_fallback"] else "") for m in METRICS}})
    return pd.DataFrame(out)


# ---------- words ----------
# Three times describe every forecast row and are always named separately:
#   input data hour   origin_time: the newest data the forecast was made from
#   computed / saved  created_at: when the job actually ran and stored the value
#   target hour       target_time: the hour the value is a forecast for (input data hour + 24 h)
RETRO_TITLE = "Retrospective historical forecast reconstruction"


def kind(run):
    """What the run is: a reconstruction computed later from older data, or a forecast saved when its data was new."""
    return RETRO_TITLE if run.retro else "Historical forecast"


def warning_parts(run):
    """(title, text) of the notice above every past forecast. Shown together, for a run computed at the time:
    'Historical forecast — generated on <time> (Pakistan time). These values do not represent current weather.'
    A run computed later says so in the title and names its input data as well."""
    if run.retro:
        return (f"{RETRO_TITLE} — computed on {fmt.clock(run.created)} (Pakistan time) from input data up to "
                f"{fmt.clock(run.last_origin)}",
                "These values do not represent current weather, and they were not available at the time of that data.")
    return (f"Historical forecast — generated on {fmt.clock(run.created)} (Pakistan time)",
            "These values do not represent current weather.")


def warning_text(run):
    return ". ".join(warning_parts(run))


def run_label(run):
    """For the run picker: when it was computed, its coverage, who made it, and what kind of run it is."""
    made = "fallback only" if not run.from_models else "models" if not run.fallback else "models and fallback"
    return (f"Computed {fmt.clock(run.created)} · {run.covered} of {HORIZON_HOURS} hours · {made}"
            f"{' · retrospective reconstruction' if run.retro else ''}")


def made_by(run):
    """'Ridge regression and Random forest, version 1'."""
    names = [MODEL_WORDS.get(m, m) for m in sorted(run.models, key=lambda m: -run.models[m])]
    version = [v for v in run.versions if v > 0]
    return fmt.join_words(names) + (f", version {fmt.join_words([str(v) for v in version])}" if version else "")


def input_hours(run):
    """'Thu 3 Dec 2026, 13:00 to Fri 4 Dec 2026, 11:00 (23 hours)' or one hour."""
    if run.origins == 1:
        return fmt.clock(run.last_origin)
    return f"{fmt.clock(run.first_origin)} to {fmt.clock(run.last_origin)} ({run.origins} hours)"


def how_made(run):
    """How and when the run was made, keeping input data hours, computation time and target hours apart."""
    coverage = f"It covers {run.covered} of the {HORIZON_HOURS} hours after its newest input hour"
    if run.retro:
        models = (f"the saved models ({made_by(run)})" if run.from_models else "the fallback rule")
        text = (f"This is a retrospective reconstruction, not an operational forecast. Its input data hours are "
                f"{input_hours(run)}. The values were computed and saved on {fmt.clock(run.created)}, "
                f"{fmt.duration(run.delay_hours)} after the newest input hour, with {models}"
                + (", in a one-off run that filled the ledger once when it was set up" if run.bootstrap else "")
                + f". Each value uses only the data of its own input hour and the hours before it. {coverage}; a missing "
                  "hour stays missing. This shows that the saved models reproduce historical forecasts; it does not show "
                  "that a forecast was available at the time, or that the system was forecasting in real time.")
    else:
        text = (f"This run was computed and saved on {fmt.clock(run.created)} from the input data of "
                f"{input_hours(run)}, when that data was new. {coverage}.")
    if run.fallback and not run.from_models:
        text += (" Every value is a fallback, not a model forecast: the models could not be used, so each value "
                 "repeats the value 24 hours before its target hour.")
    elif run.fallback:
        text += f" {run.fallback} values are fallbacks (marked)."
    return text


def missing_text(run):
    """What is missing from the 24 hours after the newest data hour, or ''."""
    if run.complete:
        return ""
    hours = run.window_missing
    shown = ", ".join(fmt.clock(t) for t in hours[:4]) + (f" and {len(hours) - 4} more" if len(hours) > 4 else "")
    if len(hours) == 1:
        why = f"Its input data hour, {fmt.clock(hours[0] - pd.Timedelta(hours=HORIZON_HOURS))}, is not in this run."
    elif len(hours) < HORIZON_HOURS:
        why = "The input data hours they would have been made from are not in this run."
    else:
        why = ""
    verb = "has" if run.covered == 1 else "have"
    return (f"Only {run.covered} of the {HORIZON_HOURS} hours after the newest input hour ({fmt.clock(run.last_origin)}) "
            f"{verb} a forecast for all eight outputs. Missing target hours: {shown}. {why} Nothing is filled in.").replace("  ", " ").strip()


def rejected_text(checked):
    if not checked.rejected:
        return ""
    parts = [f"{n} because {REASONS.get(r, r)}" for r, n in checked.rejected.items()]
    return f"{sum(checked.rejected.values())} saved rows are not shown: " + "; ".join(parts) + "."
