import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from src.recommend import recommend

st.set_page_config(
    page_title="DL Movie Recommender",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Deep Learning Movie Recommender")
st.write("Powered by Neural Collaborative Filtering (PyTorch)")

user_id = st.number_input("Enter User ID", min_value=1, step=1)

if st.button("Get Recommendations"):
    with st.spinner("Generating recommendations..."):
        results = recommend(user_id)

    if results.empty:
        st.warning("No recommendations found.")
    else:
        for _, row in results.iterrows():
            st.write(f"🎥 {row['title']}")
