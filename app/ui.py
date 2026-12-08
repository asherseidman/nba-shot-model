"""Wording shared by more than one page."""

import streamlit as st

ATTRIBUTION = ("Data: NBA.com (stats.nba.com shot chart data). Not affiliated with or "
               "endorsed by the NBA or any team. Non-commercial portfolio project.")
READING = ("Location-adjusted shot-making, not shooting skill. Differences between players "
           "whose intervals overlap heavily are within the uncertainty.")


def attribution():
    st.caption(ATTRIBUTION)


def interval_note(level: int):
    st.caption(f"Points per 100 shots. The {level}% intervals assume a normal posterior, "
               "and treat tau and mu_hat (the typical qualifier) as known.")
