"""Offline checks for the Data analysis page: every saved EDA figure is listed and readable, the summary is parsed, the
limits of the analysis are always stated, missing files are reported, and the page runs (Streamlit's test tool).
Run: python -m dashboard.eda_page_test
"""
import html as markup
import os
import re
import struct
import tempfile
from pathlib import Path

import pandas as pd

from dashboard import eda
from dashboard.test_doubles import quiet

# 1. every figure on the page exists, is a real PNG, and every saved figure is on the page
assert not eda.missing_figures(), eda.missing_figures()
assert not eda.unlisted_figures(), eda.unlisted_figures()
assert len(eda.all_figures()) == len(set(f.file for f in eda.all_figures())) == 16
for figure in eda.all_figures():
    head = eda.figure_path(figure).read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", figure.file
    width, height = struct.unpack(">II", head[16:24])
    assert 500 <= width <= 3000 and 300 <= height <= 2000, (figure.file, width, height)
    assert figure.title and len(figure.shows) > 30 and len(figure.learn) > 30, figure.file
print("[ok] figures")

# 2. the summary: period, statistics, findings, read from the file (not typed into the page)
facts = eda.dataset_facts()
assert facts == {"rows": 4336, "start": pd.Timestamp("2026-06-06"), "end": pd.Timestamp("2026-12-03")}, facts
table = eda.statistics()
assert len(table) == 7 and table.columns[0] == "Metric" and "Naive RMSE" in table.columns
assert table.loc[table["Metric"].str.startswith("AQI"), "Mean"].iloc[0] == "163.91"
found = eda.findings()
assert len(found) == 8 and any("7.4%" in line for line in found) and any("69.2%" in line for line in found)
print("[ok] summary")

# 3. the limits are always stated, even without the summary file
text = eda.disclosure(facts)
for words in ("4,336 hourly rows", "06 June 2026 to 03 December 2026", "about six months", "Day 6",
              "not re-run after the two-year backfill", "does not describe two full years", "CAMS", "not from live station"):
    assert words in text, words
assert "not re-run after the two-year backfill" in eda.disclosure(None) and "not recorded" in eda.disclosure(None)
print("[ok] disclosure")

# 4. missing files: reported, never replaced
with tempfile.TemporaryDirectory() as folder:
    empty = Path(folder)
    assert eda.dataset_facts(empty / "none.md") is None and eda.statistics(empty / "none.md").empty
    assert eda.findings(empty / "none.md") == [] and len(eda.missing_figures(empty)) == 16
    (empty / "summary.md").write_text("# no data line\n", encoding="utf-8")
    assert eda.dataset_facts(empty / "summary.md") is None and eda.statistics(empty / "summary.md").empty
print("[ok] missing files")

# 5. the page in the app, every topic, without data/, models/ or a key
from streamlit.testing.v1 import AppTest  # noqa: E402


def shown(app):
    parts = [str(h.proto.body) for h in app.get("html")] + [c.value for c in app.caption] + [m.value for m in app.markdown]
    return markup.unescape(re.sub(r"<[^>]+>", "", " ".join(parts)))


os.environ["AGENTWEATHER_DASHBOARD_MODE"] = "demo"
app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=180).run)
quiet(app.button_group(key="page").set_value("Data analysis").run)
assert not app.exception, [e.value for e in app.exception]
text = shown(app)
assert "Six months of data, analysed once" in text and "not re-run after the two-year backfill" in text
assert "What to learn." in text and len(app.get("image")) == len(eda.TOPICS["Air quality"])
for topic, figures in eda.TOPICS.items():
    quiet(app.button_group(key="eda_topic").set_value(topic).run)
    assert not app.exception and len(app.get("image")) == len(figures), topic
    assert all(f.title in shown(app) for f in figures), topic


def missing_script():   # the page with an empty figure folder: says what is missing, draws nothing
    import tempfile

    from dashboard import eda, eda_page, theme

    eda.EDA_DIR = __import__("pathlib").Path(tempfile.mkdtemp())
    eda_page.render(None, theme.palette("light"))


app = quiet(AppTest.from_function(missing_script, default_timeout=60).run)
assert not app.exception and not app.get("image") and "This figure is not in the repository" in shown(app)
eda.EDA_DIR = eda.ROOT / "docs" / "eda"
print("[ok] the page")

print("All data analysis checks passed.")
