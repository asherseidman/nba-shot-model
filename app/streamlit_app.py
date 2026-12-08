"""Entry point: streamlit run app/streamlit_app.py"""

from pathlib import Path

import streamlit as st

from ui import attribution

VIEWS = Path(__file__).resolve().parent / "views"

st.set_page_config(page_title="NBA shot-making")
page = st.navigation([
    st.Page(VIEWS / "players.py", title="Players", default=True),
    st.Page(VIEWS / "player_detail.py", title="Player detail"),
    st.Page(VIEWS / "method.py", title="Method and limits"),
])
page.run()

st.divider()
attribution()  # the footer on every page
