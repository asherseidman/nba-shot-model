import altair as alt
import pandas as pd
import streamlit as st

from data_loading import display_table, interval_level, load_ratings
from ui import READING, interval_note

ratings = load_ratings()
level = interval_level(ratings)

st.title("Player detail")
st.caption(READING)

people = ratings.drop_duplicates("PLAYER_ID").sort_values("name_key")
names = dict(zip(people["PLAYER_ID"], people["PLAYER_NAME"]))
shared = set(people.loc[people["PLAYER_NAME"].duplicated(keep=False), "PLAYER_ID"])
player = st.selectbox(
    "Player", list(names), key="player",
    format_func=lambda i: f"{names[i]} ({i})" if i in shared else names[i])

rows = ratings[ratings["PLAYER_ID"] == player].sort_values("season")
seasons = sorted(ratings["season"].unique())
# every season stays on the axis, so a missing one shows as a gap
x = alt.X("season:O", scale=alt.Scale(domain=seasons), title="Season")
base = alt.Chart(rows[["season", "posterior_mean", "ci_low", "ci_high"]])
zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color="gray")
st.altair_chart(
    zero.encode(y="y:Q")
    # an explicit color: the default black disappears on a dark theme
    + base.mark_rule(strokeWidth=2, color="#257de0").encode(
        x=x, y=alt.Y("ci_low:Q", title="Points per 100 shots"), y2="ci_high:Q")
    + base.mark_point(filled=True, size=80).encode(x=x, y="posterior_mean:Q"))
st.caption("The dashed line is the season's average over all rated shots. A season with "
           "no point means the player did not reach the shot minimum.")

st.table(display_table(rows, "season", level), hide_index=True)
interval_note(level)
