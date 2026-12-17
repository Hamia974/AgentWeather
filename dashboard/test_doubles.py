"""Stand-ins shared by dashboard_test.py and forecast_page_test.py: tiny models, a registry and a data table.
Used only by tests. The numbers are invented (dashboard/demo.py); nothing is trained on real data.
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
