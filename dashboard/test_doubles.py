"""Stand-ins shared by the dashboard tests: tiny models, a registry, a data table and a fake Forecast Ledger.
Used only by tests (dashboard_test checks that no page or data module imports this file). The numbers are invented;
nothing is trained on real data, and nothing here is evidence of a real forecast. Run ids say TEST-ONLY.
"""
import contextlib
import io

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression

from dashboard import data, demo
from src.forecast.inference import InferenceEngine
from src.training.champions import ESTIMATOR_KEYS, METRICS, make_bundle
from src.training.data import feature_columns

cols = feature_columns()
zeros = pd.DataFrame(np.zeros((4, len(cols))), columns=cols)
MODELS = {m: (2, make_bundle(m, "random_forest", {k: DummyRegressor(strategy="constant", constant=0.1).fit(zeros, [0] * 4)
                                                  for k in ESTIMATOR_KEYS[m]}, cols, {"trained_at": "2026-01-01 00:00 UTC"}))
          for m in METRICS if m != "rain_prob"}
MODELS["rain_prob"] = (2, make_bundle("rain_prob", "ridge", {
    "rain_prob": LogisticRegression().fit(zeros, [0, 1, 0, 1])}, cols))


class Registry:
    def __init__(self, **changes):
        self.models = {**MODELS, **changes}

    def latest(self, metric):
        return self.models[metric]


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def unavailable(reason="Hopsworks could not be reached"):
    def read():
        raise data.SourceUnavailable(reason)
    return read


ENGINE = quiet(InferenceEngine, Registry())
TABLE = demo.demo_features(hours=200, now=pd.Timestamp("2026-06-10T09:00", tz="UTC"))   # stands in for real rows
NEWEST = TABLE.index.max()


def view_of(table=TABLE, mode="replay", engine=ENGINE, **kwargs):
    sources = data.Sources(live_features=lambda: table, live_engine=lambda: engine,
                           saved_features=lambda: table, saved_engine=lambda: engine)
    return quiet(data.build_view, mode, sources, **kwargs)


# ---------- a Forecast Ledger shaped like the real one (Past forecasts page); the values are invented ----------
LEDGER_VALUES = {"aqi": 250.0, "temp": 15.0, "humidity": 70.0, "precip": 0.05, "rain_prob": 0.02, "uv_index": 1.0,
                 "wind_speed": 1.0, "wind_dir": 90.0}


def ledger_rows(run_id, origins, created, model="ridge", version=1, values=None):
    rows = []
    for i, origin in enumerate(origins):
        for metric in METRICS:
            value = (values or LEDGER_VALUES)[metric] + (i * 0.1 if metric not in ("rain_prob", "wind_dir") else 0)
            rows.append({"origin_time": origin, "target_time": origin + pd.Timedelta(hours=24), "horizon_hours": 24,
                         "metric": metric, "forecast_value": value, "model_type": model, "model_version": version,
                         "run_id": run_id, "created_at": created, "city": "lahore",
                         "origin_key": int(origin.timestamp() // 3600)})
    return rows


def fake_ledger():
    """Like the real table: a one-off run of 23 origin hours computed two days later (3 Dec 08:00 to 4 Dec 06:00 UTC,
    saved 6 Dec 05:35), and one run with a single origin hour made only by the fallback (6 Dec 05:00, saved 05:44)."""
    boot = pd.date_range("2026-12-03 08:00", "2026-12-04 06:00", freq="h", tz="UTC")
    live = pd.DatetimeIndex([pd.Timestamp("2026-12-06 05:00", tz="UTC")])
    return pd.DataFrame(ledger_rows("bootstrap-TEST-ONLY", boot, pd.Timestamp("2026-12-06 05:35:47", tz="UTC"))
                        + ledger_rows("TEST-ONLY-fallback-run", live, pd.Timestamp("2026-12-06 05:44:08", tz="UTC"),
                                      model="naive_fallback", version=0))


def ledger_loader(case="good"):
    """What app.py's cached reader returns for the page test: good | empty | broken | invalid."""
    def load():
        if case == "broken":
            raise data.SourceUnavailable("Hopsworks did not answer in time")
        if case == "empty":
            return fake_ledger().iloc[0:0]          # the table exists but holds no rows
        frame = fake_ledger()
        if case == "invalid":
            frame["forecast_value"] = np.nan
        return frame
    return load
