"""Streamlit dashboard (spec §6). Loads frozen artifacts only — never retrains.

Owner: Member C

Run:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

PAGES = (
    "Data overview",
    "Forecast one hour",
    "Compare models",
    "Inspect model behaviour",
)


def main() -> None:
    st.set_page_config(page_title="Bike-Rental Forecast Dashboard", layout="wide")
    page = st.sidebar.radio("Screen", PAGES)
    st.title(page)
    st.info("Not implemented yet — see PROJECT_PLAN.md")


if __name__ == "__main__":
    main()
