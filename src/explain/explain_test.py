"""Checks that SHAP and LIME find the feature that really drives a model."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.explain.explain import lime_explain, shap_values_for

rng = np.random.default_rng(0)
n = 600
cols = ["driver", "noise1", "noise2", "is_raining"]
X = pd.DataFrame({"driver": rng.normal(size=n), "noise1": rng.normal(size=n),
                  "noise2": rng.normal(size=n), "is_raining": rng.integers(0, 2, n)})
y = 3 * X["driver"] + rng.normal(0, 0.1, n)
background, sample = X.iloc[:100], X.iloc[200:300]

models = {
    "ridge": make_pipeline(StandardScaler(), Ridge()).fit(X, y),
    "forest": RandomForestRegressor(n_estimators=40, max_depth=6, random_state=0).fit(X, y),
}
for name, model in models.items():
    values = shap_values_for(model, background, sample)
    assert values.shape == (len(sample), len(cols)), name
    importance = pd.Series(np.abs(values).mean(axis=0), index=cols)
    assert importance.idxmax() == "driver", f"SHAP: wrong top feature for {name}"
    exp, pairs = lime_explain(model, "temp", background, cols, X.iloc[300])
    assert "driver" in pairs[0][0], f"LIME: wrong top feature for {name}: {pairs[0]}"

# classifiers (rain): both a pipeline and a forest
p = (X["driver"] > 0.3).astype(int)
for name, clf in {"logit": make_pipeline(StandardScaler(), LogisticRegression()).fit(X, p),
                  "forest": RandomForestClassifier(n_estimators=40, max_depth=6, random_state=0).fit(X, p)}.items():
    values = shap_values_for(clf, background, sample)
    assert values.shape == (len(sample), len(cols)), name
    assert pd.Series(np.abs(values).mean(axis=0), index=cols).idxmax() == "driver"
    exp, pairs = lime_explain(clf, "rain_prob", background, cols, X.iloc[300])
    assert "driver" in pairs[0][0]

# linear SHAP is exact: value = coefficient x (feature - average), in original units
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1e-6)).fit(X, y)
values = shap_values_for(ridge, X, X.iloc[:50])
expected = 3 * (X["driver"].iloc[:50] - X["driver"].mean())
assert np.allclose(values[:, 0], expected, atol=0.05)

print("All explainability checks passed.")