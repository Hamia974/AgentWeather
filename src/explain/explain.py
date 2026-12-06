"""Day 12: explain the champion models with SHAP (global) and LIME (newest forecast).

IMPORTANT: our models predict the CHANGE over the next 24 hours (forecast minus current value).
So a positive SHAP/LIME value means "pushes the predicted change up", not "high value".
Wind direction is explained through its two parts: wind_dir_sin (east-west) and wind_dir_cos (north-south).
For rain_prob the numbers are in log-odds (Ridge/logistic) or probability (forest).

Run:  python -m src.explain.explain --offline
      python -m src.explain.explain --offline --local   (champions from local folders)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.features.targets import build_training_frame
from src.forecast.forecast import load_champions
from src.training.champions import METRICS
from src.training.data import feature_columns, load_features_any, prepare_features, time_split
from src.training.registry import get_registry

OUT_DIR = Path("docs/explain")


# ---------- SHAP (global: which features matter overall) ----------
def shap_values_for(model, background, X):
    """SHAP values, shape (rows, features). Linear models are exact; forests use TreeExplainer."""
    if isinstance(model, Pipeline):  # StandardScaler + linear model
        prep, final = model[:-1], model[-1]
        explainer = shap.LinearExplainer(final, prep.transform(background))
        values = explainer.shap_values(prep.transform(X))
    else:
        values = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(values, list):      # old API: one array per class -> take the last (rain)
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:              # (rows, features, classes) -> rain class
        values = values[:, :, -1]
    return values


def save_bar(importance, title, path, top=15):
    items = importance.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(items.index, items.values)
    ax.set_xlabel("mean |SHAP value|  (effect on the predicted 24h change)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_beeswarm(values, X, title, path):
    plt.figure(figsize=(8, 6))
    shap.summary_plot(values, X, max_display=15, show=False)
    plt.title(title)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")


# ---------- LIME (local: why THIS forecast) ----------
def lime_explain(model, key, background, cols, row):
    """Returns (lime explanation, [(rule, weight), ...]) for one row."""
    from lime.lime_tabular import LimeTabularExplainer

    classification = key == "rain_prob"
    categorical = [cols.index("is_raining")] if "is_raining" in cols else []
    explainer = LimeTabularExplainer(
        background.to_numpy(float), feature_names=cols, categorical_features=categorical,
        class_names=["no rain", "rain"] if classification else None,
        mode="classification" if classification else "regression", random_state=42,
    )
    x = row.to_numpy(float)
    if classification:
        predict = lambda a: model.predict_proba(pd.DataFrame(a, columns=cols))
        exp = explainer.explain_instance(x, predict, num_features=10, labels=(1,))
        return exp, exp.as_list(label=1)
    predict = lambda a: model.predict(pd.DataFrame(a, columns=cols))
    exp = explainer.explain_instance(x, predict, num_features=10)
    return exp, exp.as_list()


def save_lime_plot(exp, key, path):
    fig = exp.as_pyplot_figure(label=1) if key == "rain_prob" else exp.as_pyplot_figure()
    fig.set_size_inches(8, 4.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------- main work ----------
def explain_champions(champions, train, val, newest, out_dir=OUT_DIR, samples=400, background_size=100):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    importance_rows, lime_rows, summary = [], [], []

    for metric in METRICS:
        champion = champions.get(metric)
        if champion is None:
            print(f"[WARNING] No champion for {metric}, skipping explanations.")
            continue
        version, bundle = champion
        cols = bundle["feature_columns"]
        background = train[cols].sample(min(background_size, len(train)), random_state=0)
        pick = np.linspace(0, len(val) - 1, min(samples, len(val))).astype(int)
        X_eval = val[cols].iloc[pick]
        summary.append(f"## {metric}: {bundle['model_type']} (registry version {version})\n")

        shares = []
        for key, model in bundle["estimators"].items():
            print(f"[INFO] SHAP for {key} ({bundle['model_type']}) ...")
            values = shap_values_for(model, background, X_eval)
            importance = pd.Series(np.abs(values).mean(axis=0), index=cols)
            shares.append(importance / importance.sum())
            title = f"{key}: {bundle['model_type']}"
            save_bar(importance, f"SHAP importance, {title}", out_dir / f"shap_{key}_bar.png")
            save_beeswarm(values, X_eval, f"SHAP values, {title}", out_dir / f"shap_{key}_beeswarm.png")
            importance_rows += [{"metric": metric, "estimator": key, "feature": f, "mean_abs_shap": float(v)}
                                for f, v in importance.sort_values(ascending=False).items()]

            if newest is not None:
                exp, pairs = lime_explain(model, key, background, cols, newest[cols].iloc[0])
                save_lime_plot(exp, key, out_dir / f"lime_{key}_latest.png")
                lime_rows += [{"metric": metric, "estimator": key, "origin_time": str(newest.index[0]),
                               "rule": rule, "weight": float(w)} for rule, w in pairs]

        top = pd.concat(shares, axis=1).mean(axis=1).sort_values(ascending=False).head(5)
        summary.append("Most important features overall (share of total SHAP effect):\n")
        summary += [f"- {name}: {share:.0%}" for name, share in top.items()]
        mine = [r for r in lime_rows if r["metric"] == metric][:3]
        if mine:
            summary.append("\nLIME, strongest reasons for the newest forecast:\n")
            summary += [f"- {r['rule']} ({r['weight']:+.3f})" for r in mine]
        summary.append("")

    pd.DataFrame(importance_rows).to_csv(out_dir / "shap_importance.csv", index=False)
    pd.DataFrame(lime_rows).to_csv(out_dir / "lime_latest.csv", index=False)
    header = ["# Explainability summary (auto-generated)", "",
              "Models predict the CHANGE over 24 hours, so effects describe that change. "
              "Wind direction is explained through its sin (east-west) and cos (north-south) parts.", ""]
    (out_dir / "explain_summary.md").write_text("\n".join(header + summary) + "\n", encoding="utf-8")
    print(f"[OK] Explanations saved in {out_dir}/")


def run(offline=False, local=False, samples=400, background_size=100):
    features = prepare_features(load_features_any(offline))
    train_df, _ = build_training_frame(features)
    data = train_df.dropna(subset=feature_columns())
    train, val = time_split(data)

    complete = features.dropna(subset=feature_columns())
    newest = complete.tail(1) if len(complete) else None
    if newest is not None:
        print(f"[INFO] LIME explains the newest complete row: {newest.index[0]}")

    champions = load_champions(get_registry(local))
    explain_champions(champions, train, val, newest, OUT_DIR, samples, background_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--samples", type=int, default=400)
    args = parser.parse_args()
    run(args.offline, args.local, args.samples)