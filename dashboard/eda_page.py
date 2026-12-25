"""The Data analysis page: the exploratory data analysis of Day 6, with its limits stated first.

Shows the saved figures (docs/eda/) and numbers (docs/eda_summary.md); nothing is recomputed, and the page does not
depend on the data mode. The figures are part of the repository, so a deployment shows them too.
"""
import streamlit as st

from dashboard import components as ui
from dashboard import eda


def render(view, colors):
    st.html(ui.section("Exploratory data analysis", "What the historical data looked like before the models were built"))
    facts = eda.dataset_facts()
    st.html(ui.notice("warning", "Six months of data, analysed once", eda.disclosure(facts)))

    found = eda.findings()
    if found:
        st.html(ui.section("Main findings", "From the saved analysis summary"))
        st.markdown("\n".join(f"- {line}" for line in found))
    table = eda.statistics()
    if len(table):
        with st.expander("Statistics and the simple rule (“same as 24 hours earlier”) for each metric"):
            st.dataframe(table, hide_index=True, width="stretch")
            st.caption("ADF p-value below 0.05 suggests the series is stationary in this period: its typical level and spread do not "
                       "drift. "
                       "A negative R² for the simple rule means it was worse than always guessing the average.")

    topic = st.pills("Topic", list(eda.TOPICS), default=list(eda.TOPICS)[0], required=True, key="eda_topic")
    for figure in eda.TOPICS[topic]:
        path = eda.figure_path(figure)
        with st.container(border=True, key=f"card_eda_{path.stem}"):
            st.html(ui.plain_chart_title(figure.title))
            if path.exists():
                st.image(str(path), width="stretch", alt=figure.title)
            else:
                st.caption(f"This figure is not in the repository (docs/eda/{figure.file}).")
            st.html(f'<p class="aw-note"><b>What it shows.</b> {ui.escape(figure.shows)}</p>'
                    f'<p class="aw-text"><b>What to learn.</b> {ui.escape(figure.learn)}</p>')
    st.caption("Source: src/eda/run_eda.py, saved in docs/eda/ and docs/eda_summary.md. The figures were drawn when the "
               "analysis was made and are shown unchanged.")
