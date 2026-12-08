import streamlit as st

from data_loading import SORTS, display_table, interval_level, load_ratings, select_players
from ui import READING, attribution, interval_note

ratings = load_ratings()
level = interval_level(ratings)

st.title("Players")
attribution()  # also here, so it shows without scrolling past the table
st.caption(READING)

seasons = sorted(ratings["season"].unique(), reverse=True)
left, right = st.columns(2)
season = left.selectbox("Season", seasons, key="season")
search = right.text_input("Search by name", key="search")
sort = left.selectbox("Sort by", list(SORTS), key="sort")
choice = right.selectbox("Rows", [25, 50, "All"], key="rows")

rows, matches = select_players(ratings, season, search, sort,
                               None if choice == "All" else choice)
if matches:
    st.write(f"Showing {len(rows)} of {matches} players.")
    # a static table: readers cannot hide the interval column
    st.table(display_table(rows, "PLAYER_NAME", level), hide_index=True)
else:
    st.write("No qualifying player matches that name in this season.")
interval_note(level)
