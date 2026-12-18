"""Gets the data for one screen. No Streamlit here, so every rule can be tested offline.

Three modes:
  live    read-only Hopsworks (features + Model Registry). If it cannot be reached, the saved data of
          this computer is shown instead, and if there is none, the demo data. The screen always
          says which one it is.
  replay  saved data (data/features_cache.csv) seen from a chosen past hour. No network.
  demo    invented numbers (dashboard/demo.py). No network.

All forecasting is done by src/forecast/inference.py. build_view() returns a View: the inference
result, the observed history, and the notices the visitor must see.
"""
import os
import threading
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from dashboard import demo
from dashboard import formatting as fmt
from src.forecast.forecast import HORIZON_HOURS, MAX_AGE_HOURS
from src.forecast.inference import FeatureError, load_engine, validate_features
from src.training.data import CACHE_PATH, _as_bool, read_feature_cache

MODES = {"replay": "Saved data (replay)", "live": "Live (Hopsworks)", "demo": "Demo data"}
OBSERVED = ["aqi", "temp", "humidity", "precip", "uv_index", "wind_speed", "wind_dir"]
HISTORY_HOURS = 24       # observed hours drawn before the forecast
CONTEXT_HOURS = 96       # rows handed to the models: 24 h of origins + 24 h for the lags + spare
LIVE_TIMEOUT_S = 120     # a first Hopsworks read normally takes 30-60 s
LEVELS = ("error", "warning", "info")


class SourceUnavailable(RuntimeError):
    """A data source cannot be used. The message is safe to show on the screen."""


AUTH_WORDS = ("401", "403", "unauthorized", "unauthorised", "forbidden", "api key", "apikey", "api_key",
              "authentication", "not authorized", "invalid key")
TIMEOUT_WORDS = ("deadline exceeded", "timed out", "timeout")


def describe_failure(error):
    """A short, safe reason for a failed Hopsworks read (Day 28). The error text itself is never shown: it can
    contain addresses and project details. A wrong key and a slow service need different actions."""
    text = f"{type(error).__name__} {error}".lower()
    if any(word in text for word in AUTH_WORDS):
        return "Hopsworks did not accept the API key"
    if isinstance(error, TimeoutError) or any(word in text for word in TIMEOUT_WORDS):
        return "Hopsworks did not answer in time"
    return "Hopsworks could not be reached"


@dataclass
class Notice:
    level: str       # error | warning | info
    title: str
    text: str


@dataclass
class View:
    """Everything one screen needs."""
    mode: str                        # what the visitor chose
    source: str                      # what is really shown: live | saved | demo
    now: pd.Timestamp                # the moment the screen describes
    result: object                   # inference.ForecastResult
    observed: pd.DataFrame           # hourly, UTC, NaN where nothing was observed
    notices: list = field(default_factory=list)
    # replay only: what was observed in the 24 hours after `now`. Never mixed into `observed`.
    outcome: pd.DataFrame = field(default_factory=lambda: _no_observations())
    station: pd.Series = field(default_factory=lambda: pd.Series(dtype=bool))  # see station_hours()

    @property
    def newest(self):
        """The last row with at least one observed value (a pandas Series), or None."""
        rows = self.observed.dropna(how="all")
        return rows.iloc[-1] if len(rows) else None

    @property
    def observation_age(self):
        return None if self.newest is None else (self.now - self.newest.name) / pd.Timedelta(hours=1)

    @property
    def is_stale(self):
        age = self.observation_age
        return age is None or age > MAX_AGE_HOURS

    @property
    def observed_hours(self):
        """Of the 24 hours up to now, how many have an observation."""
        recent = self.observed[self.observed.index > self.now - pd.Timedelta(hours=HISTORY_HOURS)]
        return int(recent.notna().any(axis=1).sum())

    def period(self, past=HISTORY_HOURS, ahead=HORIZON_HOURS):
        """(start, end) of a chart: `past` observed hours, then `ahead` forecast hours when there is a forecast.
        Old data keeps its own last hours; otherwise the charts would be empty."""
        until = self.newest.name if self.newest is not None and self.is_stale else self.now
        end = self.now + pd.Timedelta(hours=ahead) if self.result.usable else until
        return until - pd.Timedelta(hours=past), end

    @property
    def badge(self):
        if self.source == "demo":
            return "Demo data"
        if self.mode == "replay":
            return "Replay of saved data"
        if self.source == "saved":
            return "Saved data"
        return "Live, data is old" if self.is_stale else "Live"


# ---------- sources (read only) ----------
_waiting = {}            # name -> the thread of a live read that has not finished yet


def with_deadline(name, read, seconds=None):
    """read(), but at most `seconds` long. The Hopsworks client can wait for many minutes when the
    network is down, and a visitor must not. A late read is left to finish in the background; while
    it runs, no second one is started."""
    if name in _waiting and _waiting[name].is_alive():
        raise SourceUnavailable("Hopsworks has not answered yet")
    outcome = {}

    def work():
        try:
            outcome["value"] = read()
        except Exception as error:
            outcome["error"] = error

    _waiting[name] = thread = threading.Thread(target=work, daemon=True, name=f"live-{name}")
    thread.start()
    thread.join(LIVE_TIMEOUT_S if seconds is None else seconds)
    if thread.is_alive():
        raise SourceUnavailable("Hopsworks did not answer in time")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def live_features():
    """The last hours of weather_features from Hopsworks. Writes nothing, not even the local cache."""
    from src.features.targets import load_features
    from src.utils.config import HOPSWORKS_API_KEY

    if not HOPSWORKS_API_KEY:  # without a key the Hopsworks client would ask for one in the terminal
        raise SourceUnavailable("no Hopsworks API key is configured")

    def read():
        features = load_features(hours=CONTEXT_HOURS)
        # ingestion has been stopped for longer than that: show the newest there is
        return features if len(features) else load_features(hours=24 * 30)

    try:
        features = with_deadline("features", read)
    except SourceUnavailable:
        raise
    except Exception as error:
        print(f"[WARNING] Dashboard: Hopsworks read failed: {type(error).__name__}: {error}")
        raise SourceUnavailable(describe_failure(error)) from error
    if not len(features):
        raise SourceUnavailable("Hopsworks has no rows for the last 30 days")
    return features


def live_engine():
    try:
        engine = with_deadline("models", lambda: load_engine("hopsworks"))
    except SourceUnavailable:
        raise
    except Exception as error:   # load_engine should not raise, but a failed login must not stop the page
        print(f"[WARNING] Dashboard: Hopsworks models failed: {type(error).__name__}")
        raise SourceUnavailable(describe_failure(error)) from error
    if not any(engine.champions.values()):
        raise SourceUnavailable("the models could not be loaded from Hopsworks")
    return engine


def saved_features(path=CACHE_PATH):
    if not path.exists():
        raise SourceUnavailable("there is no saved data on this computer")
    try:
        features = read_feature_cache(path)
    except Exception as error:
        print(f"[WARNING] Dashboard: saved data unreadable: {type(error).__name__}: {error}")
        raise SourceUnavailable("the saved data cannot be read") from error
    if not len(features):
        raise SourceUnavailable("the saved data is empty")
    return features


def saved_engine():
    return load_engine("snapshot")


@dataclass
class Sources:
    """Where data comes from. app.py passes cached versions, the tests pass fakes."""
    live_features: Callable = live_features
    live_engine: Callable = live_engine
    saved_features: Callable = saved_features
    saved_engine: Callable = saved_engine


def available_modes(path=CACHE_PATH):
    """The modes a visitor can choose. A deployment has no saved data (data/ is not in Git), so replay is offered
    only where the saved file exists (Day 28)."""
    return [m for m in MODES if m != "replay" or path.exists()]


def default_mode(path=CACHE_PATH):
    """AGENTWEATHER_DASHBOARD_MODE, else saved data when there is some, else the demo.
    Live is never the silent default: it needs the network and takes about a minute."""
    wanted = os.getenv("AGENTWEATHER_DASHBOARD_MODE", "").strip().lower()
    if wanted in available_modes(path):
        return wanted
    return "replay" if path.exists() else "demo"


# ---------- preparation ----------
def _no_observations():
    return pd.DataFrame(columns=OBSERVED, index=pd.DatetimeIndex([], tz="UTC"), dtype=float)


def recent_rows(features, now, hours=CONTEXT_HOURS):
    """The last `hours` before the newest row that is not after `now` (also when that row is old)."""
    past = features[features.index <= now]
    return past[past.index > past.index.max() - pd.Timedelta(hours=hours)] if len(past) else past


def observed_history(features, now):
    """Hourly observed values up to `now`. Filled-in (imputed) values become NaN: they were not observed."""
    try:
        frame, _ = validate_features(features, now, columns=[])
    except FeatureError:
        return _no_observations()
    observed = frame[OBSERVED].copy()
    for metric in OBSERVED:
        flag = f"{metric}_imputed"
        if flag in frame.columns:
            observed.loc[_as_bool(frame[flag]), metric] = np.nan
    return observed.asfreq("h") if (observed.index == observed.index.floor("h")).all() else observed


def observed_afterwards(features, now):
    """Replay: the observations of the 24 hours after `now`, to compare a past forecast with reality."""
    later = features[(features.index > now) & (features.index <= now + pd.Timedelta(hours=HORIZON_HOURS))]
    return observed_history(later, now + pd.Timedelta(hours=HORIZON_HOURS)) if len(later) else _no_observations()


def station_hours(features):
    """True for hours whose AQI is the AQICN station reading, False for a model estimate (CAMS, or a PM2.5
    conversion). The two can differ by 100 points at the same hour, so they must not be compared.
    Recovered hours can hold a filled-in aqicn_aqi, so the test is that both columns agree.
    Empty when the table does not have the station column (demo data)."""
    if "aqicn_aqi" not in features.columns:
        return pd.Series(dtype=bool)
    station = pd.to_numeric(features["aqicn_aqi"], errors="coerce")
    same = pd.to_numeric(features["aqi"], errors="coerce") == station
    return same[~same.index.duplicated(keep="last")]


def forecast_table(result):
    """The next 24 hours, one row per hour: a column per metric, plus <metric>_fallback (bool).
    Empty unless the result is usable: an old or patchy curve must not be shown as the coming day."""
    if not result.usable or result.curve.empty:
        return pd.DataFrame()
    values = result.curve.pivot(index="target_time", columns="metric", values="forecast_value")
    fallback = result.curve.assign(f=result.curve["model_type"] == "naive_fallback").pivot(
        index="target_time", columns="metric", values="f")
    return values.join(fallback.add_suffix("_fallback")).sort_index()


def chart_rows(view, metric, past=HISTORY_HOURS, ahead=HORIZON_HOURS):
    """Long table for one chart: time, value (display unit), kind (Observed | Forecast), fallback, text."""
    rows, (start, end) = [], view.period(past, ahead)
    if metric in view.observed.columns:
        history = view.observed.loc[view.observed.index > start, metric]
        rows += [(t, v, "Observed", False) for t, v in history.items()]
    table = forecast_table(view.result)
    if metric in table.columns:
        table = table[table.index <= end]
        rows += [(t, v, "Forecast", bool(f)) for t, v, f in
                 zip(table.index, table[metric], table[f"{metric}_fallback"])]
    frame = pd.DataFrame(rows, columns=["time", "value", "kind", "fallback"])
    frame["text"] = [fmt.with_unit(metric, v) for v in frame["value"]]
    frame["value"] = pd.array([fmt.display_value(metric, v) for v in frame["value"]], dtype=float)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    return frame


def forecast_range(view, metric):
    """(lowest, highest, time of the highest) over the next 24 hours, or None."""
    table = forecast_table(view.result)
    if metric not in table.columns or not table[metric].notna().any():
        return None
    values = table[metric].dropna()
    return float(values.min()), float(values.max()), values.idxmax()


def hourly_table(view):
    """The numbers behind all charts as text, for the table tab. '*' marks a fallback value."""
    columns = list(fmt.METRICS)
    out = []
    for t, row in view.observed[view.observed.index > view.period()[0]].iterrows():
        out.append({"Hour (Pakistan)": fmt.clock(t), "Type": "Observed",
                    **{fmt.heading(m): fmt.number(m, row.get(m)) for m in columns}})
    for t, row in forecast_table(view.result).iterrows():
        out.append({"Hour (Pakistan)": fmt.clock(t), "Type": "Forecast",
                    **{fmt.heading(m): fmt.number(m, row[m]) + ("*" if row[f"{m}_fallback"] else "") for m in columns}})
    return pd.DataFrame(out)


# ---------- notices ----------
def build_notices(view, problem=""):
    """What the visitor must know before reading the numbers, most serious first."""
    notes, result = [], view.result
    if view.source == "demo":
        notes.append(Notice("info", "Demo data",
                            "These numbers are invented to show how the dashboard works. They are not "
                            "measurements or forecasts for any real day."))
    elif view.mode == "replay":
        notes.append(Notice("info", "Replay of saved data",
                            f"The page shows the situation at {fmt.clock(view.now)} (Pakistan time), "
                            "not the weather now."))
    elif view.source == "saved":
        notes.append(Notice("warning", "Live data is not available",
                            f"Saved data from this computer is shown instead ({problem})."))
    if view.source == "demo" and problem:
        notes.append(Notice("warning", "No real data is available", f"Demo data is shown because {problem}."))

    if result.status == "unavailable":
        notes.append(Notice("error", "No forecast", "There is no usable data to make a forecast from."))
    if view.newest is not None and view.is_stale:
        notes.append(Notice("error", "The data is old",
                            f"The last observation is from {fmt.clock(view.newest.name)}, "
                            f"{fmt.duration(view.observation_age)} ago. The values below do not describe "
                            "the weather now."))
    if view.newest is None and result.status != "unavailable":
        notes.append(Notice("warning", "No observations",
                            "All recent values were filled in by the system, so no current conditions are shown."))
    if result.status == "stale_data":
        notes.append(Notice("warning", "The forecast is hidden",
                            f"A forecast needs data from the last {MAX_AGE_HOURS} hours."))
    elif result.status == "low_coverage":
        notes.append(Notice("warning", "The forecast is hidden",
                            f"Too many hours are missing: only {result.future_hours} of the next "
                            f"{HORIZON_HOURS} hours can be forecast."))
    elif result.status == "degraded":
        notes.extend(_fallback_notices(result))
    if view.mode == "replay" and view.source == "saved":
        notes.extend(_model_period_notices(view))
    return sorted(notes, key=lambda n: LEVELS.index(n.level))


def _fallback_notices(result):
    """One sentence per cause, so 8 metrics with the same problem give one notice."""
    groups = {}
    for metric, f in result.metrics.items():
        if f.status != "ok":
            groups.setdefault((f.status, f.reason), []).append(metric)
    notes = []
    for (status, reason), metrics in groups.items():
        who = "all metrics" if len(metrics) == len(result.metrics) else fmt.titles(metrics)
        what = ("repeats the value of the day before" if status == "fallback" else "is not available")
        notes.append(Notice("warning", "Simplified forecast" if status == "fallback" else "Missing forecast",
                            f"The newest forecast for {who} {what}, because "
                            f"{fmt.REASONS.get(reason, 'of a problem')}."))
    return notes or [Notice("warning", "Simplified forecast for some hours",
                            "Some hours repeat the value of the day before. They are marked in the charts.")]


def _latest(texts):
    """The latest of some dates written as text, or None."""
    times = pd.to_datetime([str(t).replace(" UTC", "") for t in texts if t], utc=True, errors="coerce").dropna()
    return times.max() if len(times) else None


def _model_period_notices(view):
    """A replayed forecast looks better than a real one when the models learned from that period
    (training), or were chosen with it (validation). Bundles without these dates: use the training day."""
    models = [s for s in view.result.models.values() if s.get("trained_at")]
    made = _latest(s["trained_at"] for s in models)
    learned = _latest((s.get("evaluation") or {}).get("train_range", "").split(" to ")[-1] for s in models)
    if made is None or view.now >= made:
        return []
    if learned is not None and view.now > learned + pd.Timedelta(days=2):  # the last day, and its 24 h target
        return [Notice("info", "The models were tested on this period",
                       "They did not learn from it, but they were selected with it, so the forecast can look slightly "
                       "better than a real one.")]
    return [Notice("info", "The models already know this period",
                   "They were trained on data that includes this time, so the forecast can look better than a real one.")]


# ---------- the one entry point ----------
def build_view(mode, sources=None, as_of=None, now=None):
    """mode: live | replay | demo. as_of: the moment to replay (default: the newest saved hour).
    Never raises because a source is missing: it falls back and says so."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    sources = sources or Sources()
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    problem, source, features, engine, outcome = "", "demo", None, None, _no_observations()

    if mode == "live":
        try:
            features, engine, source = sources.live_features(), sources.live_engine(), "live"
        except SourceUnavailable as error:
            problem = str(error)
    if mode == "replay" or (mode == "live" and source == "demo"):
        try:
            features, source = sources.saved_features(), "saved"
            if mode == "replay":
                now = features.index.max() if as_of is None else pd.Timestamp(as_of)
                outcome = observed_afterwards(features, now)
        except SourceUnavailable as error:
            problem = f"{problem} and {error}" if problem else str(error)
    if source == "demo":
        features, now = demo.demo_features(), demo.DEMO_NOW

    station = station_hours(features)
    features = recent_rows(features, now)
    engine = engine or sources.saved_engine()
    result = engine.predict(features, now=now, data_source=source)
    view = View(mode, source, now, result, observed_history(features, now), outcome=outcome, station=station)
    view.notices = build_notices(view, problem)
    return view
