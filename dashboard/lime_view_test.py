"""Offline checks for the LIME part of the Monitoring page: the saved explanation is read unchanged, every row is checked,
rules become plain words with the right direction and unit, the context (model, data hour, target) is right, broken files
are reported, and SHAP results can never be shown as LIME. Reads docs/explain/ only; computes no explanation.
Run: python -m dashboard.lime_view_test
"""
import tempfile
from pathlib import Path

import pandas as pd

from dashboard import charts, monitor, theme
from dashboard.test_doubles import view_of
from src.training.champions import METRICS
from src.training.data import feature_columns

REAL = Path("docs/explain")
raw = pd.read_csv(REAL / monitor.LIME_FILE)
view = view_of()

# 1. the saved file: every rule is in a known format, names a model input, and is shown with its exact weight
assert list(raw.columns) == monitor.LIME_COLUMNS and set(raw["metric"]) == set(METRICS)
for rule in raw["rule"]:
    parsed = monitor.parse_rule(rule)
    assert parsed is not None and parsed[0] in feature_columns(), rule
for metric in METRICS:
    rows, problems = monitor.lime_reasons(metric)
    parts = monitor.LIME_PARTS.get(metric, [metric])
    assert not problems and len(rows) == 10 * len(parts) and set(rows["estimator"]) == set(parts), (metric, problems)
    saved = raw[raw["metric"] == metric]
    assert list(rows["rule"]) == list(saved["rule"]) and (rows["weight"].to_numpy() == saved["weight"].to_numpy()).all()
print("[ok] the saved explanations, unchanged")

# 2. plain words, direction and units
assert monitor.rule_text("aqi_roll_3h > 178.00") == "Air quality index, average of the last 3 h: above 178.00"
assert monitor.rule_text("57.00 < humidity_lag_24h <= 78.00") == "Humidity, 24 h earlier: between 57.00 and 78.00"
assert monitor.rule_text("uv_index_roll_24h <= 0.74") == "UV index, average of the last 24 h: at most 0.74"
assert monitor.rule_text("is_raining=0") == "Raining now: no" and monitor.rule_text("is_raining=1") == "Raining now: yes"
assert monitor.rule_text("wind_dir_cos <= -0.58") == "Wind direction (north–south): at most -0.58"
assert monitor.parse_rule("aqi between 1 and 2") is None and monitor.rule_text("odd rule") == "odd rule"
assert monitor.lime_effect("aqi", -95.9177) == "pushed the forecast down by 95.9 US AQI points"
assert monitor.lime_effect("aqi", 62.18) == "pushed the forecast up by 62.2 US AQI points"
assert monitor.lime_effect("rain_prob", 0.04004) == "pushed the forecast up by 4.00 percentage points of chance of rain"
assert monitor.lime_effect("temp", -0.0412).endswith("by 0.041 °C")
rows, _ = monitor.lime_reasons("rain_prob")
chart_rows = monitor.lime_chart_rows(rows, "rain_prob")
assert abs(chart_rows["value"].iloc[0] - rows["weight"].iloc[0] * 100) < 1e-12 and chart_rows["text"].iloc[0] == "+4.00"
print("[ok] words, direction and units")

# 3. context: the data hour, the target 24 h later, the model and version that were explained
origin = monitor.lime_origin()
assert origin == pd.Timestamp("2026-12-04 06:00", tz="UTC")
c = monitor.lime_context(view, "aqi")
assert c["origin"] == origin and c["target"] == origin + pd.Timedelta(hours=24) and c["model"] == "Ridge, version 1"
assert "change over 24 hours" in c["explains"] and "chance of rain" in monitor.lime_context(view, "rain_prob")["explains"]
assert monitor.lime_context(view, "precip")["model"] == "Random forest, version 1"
print("[ok] context")

# 4. broken or foreign files: reported, never shown; and SHAP results are never read as LIME
good = raw.copy()
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    rows, problems = monitor.lime_reasons("aqi", folder)
    assert rows.empty and "No LIME file" in problems[0] and monitor.lime_origin(folder) is None
    (folder / "shap_importance.csv").write_bytes((REAL / "shap_importance.csv").read_bytes())
    assert monitor.lime_reasons("aqi", folder)[0].empty                     # a SHAP file is not a LIME file

    def check(frame, metric="aqi"):
        frame.to_csv(folder / monitor.LIME_FILE, index=False)
        return monitor.lime_reasons(metric, folder)

    rows, problems = check(good.drop(columns=["weight"]))
    assert rows.empty and "missing the columns weight" in problems[0]
    mixed = good.copy()
    mixed.loc[mixed.index[0], "origin_time"] = "2026-12-05 06:00:00+00:00"
    rows, problems = check(mixed)
    assert rows.empty and "different hours" in problems[0]
    assert monitor.lime_origin(folder) is None
    broken = good.astype({"weight": object})
    first = broken.index[broken["metric"] == "aqi"]
    broken.loc[first[0], "weight"] = "n/a"
    broken.loc[first[1], "rule"] = "pressure > 1000.00"                    # not a model input
    broken.loc[first[2], "rule"] = "something else"                        # not a LIME rule
    broken.loc[first[3], "estimator"] = "temp"                             # another model's part
    rows, problems = check(broken)
    assert len(rows) == 6 and len(problems) == 3, problems
    assert any("no valid weight" in p for p in problems) and any("does not use" in p for p in problems)
    rows, problems = check(good[good["metric"] != "uv_index"], "uv_index")
    assert rows.empty and "no explanation for uv index" in problems[0]
print("[ok] broken files")

# 5. the chart: signed bars, largest effect first, the checked colour pair, zero line
rows, _ = monitor.lime_reasons("aqi")
spec = charts.effect_chart(monitor.lime_chart_rows(rows, "aqi"), theme.palette("light")).to_dict()
text = str(spec)
assert theme.PALETTES["light"]["raises"] in text and theme.PALETTES["light"]["lowers"] in text
bars = next(layer for layer in spec["layer"] if layer.get("mark", {}).get("type") == "bar")
assert bars["encoding"]["y"]["sort"][0] == rows.loc[rows["weight"].abs().idxmax(), "text"]
assert bars["encoding"]["x"]["scale"]["domain"][0] < 0 < bars["encoding"]["x"]["scale"]["domain"][1]
assert charts.effect_chart(pd.DataFrame({"label": [], "value": [], "text": []}), theme.palette("dark")).to_dict()
print("[ok] chart")

# 6. agreement with the code that made the file (src/explain/explain.py): same file name, 10 conditions per model part
source = Path("src/explain/explain.py").read_text(encoding="utf-8")
assert f'"{monitor.LIME_FILE}"' in source and "num_features=10" in source and "random_state=42" in source
print("[ok] matches the explanation code")

print("All LIME view checks passed.")
