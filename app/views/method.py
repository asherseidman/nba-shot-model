import streamlit as st

from data_loading import (load_tau, readme_bullet, readme_figures, readme_section,
                          readme_text)

readme = readme_text()

st.title("Method and limits")

st.header("What is measured")
st.markdown(readme_section(readme, "What is measured"))

st.header("Spread and persistence")
st.markdown(readme_bullet(readme, "Spread between players"))
st.markdown(readme_bullet(readme, "Persistence"))
st.table(load_tau().rename(columns={"season": "Season", "tau": "Tau",
                                    "ci_low": "Interval low", "ci_high": "Interval high"}),
         hide_index=True)

st.header("Figures")
for alt_text, path, caption in readme_figures(readme):
    st.image(str(path))
    st.caption(f"**{alt_text}.** {caption}")

st.header("Limitations")
st.markdown(readme_section(readme, "Limitations"))
