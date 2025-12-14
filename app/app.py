import streamlit as st
import joblib
import pandas as pd
import numpy as np
import requests
import os
# ---------------- CONFIG ----------------
@st.cache_resource
def load_assets():
    model = joblib.load("models/svd_model.pkl")
    user_factors = np.load("models/user_factors.npy")
    item_factors = np.load("models/item_factors.npy")
    user_item = pd.read_csv("models/user_item_matrix.csv", index_col=0)
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")
    return model, user_factors, item_factors, user_item, ratings, movies

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="centered"
)

TMDB_API_KEY = os.getenv("TMDB_API_KEY")

# ---------------- LOAD ASSETS ----------------
model = joblib.load("models/svd_model.pkl")
user_factors = np.load("models/user_factors.npy")
item_factors = np.load("models/item_factors.npy")

ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")
user_item = pd.read_csv("models/user_item_matrix.csv", index_col=0)

# ---------------- HELPER FUNCTIONS ----------------
@st.cache_data(show_spinner=False)
@st.cache_data(show_spinner=False)
def get_poster(title):
    url = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": title
    }

    try:
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()   # catches 4xx/5xx

        data = response.json()
        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                return "https://image.tmdb.org/t/p/w500" + poster_path

    except requests.exceptions.RequestException:
        # Network issue, rate limit, timeout, etc.
        return None

    return None

    url = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": title
    }
    r = requests.get(url, params=params).json()
    if r.get("results"):
        poster_path = r["results"][0].get("poster_path")
        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path
    return None

def recommend(user_id, K=10):
    if user_id not in user_item.index:
        popular = (
            ratings.groupby("movieId")["implicit"]
            .sum()
            .sort_values(ascending=False)
            .head(K)
            .index
        )
        return movies[movies.movieId.isin(popular)].assign(score="Popular")

    user_idx = user_item.index.get_loc(user_id)

    scores = np.dot(user_factors[user_idx], item_factors)
    movie_scores = pd.Series(scores, index=user_item.columns.astype(int))

    watched = ratings[ratings.userId == user_id].movieId
    movie_scores = movie_scores.drop(watched, errors="ignore")

    top_movies = movie_scores.sort_values(ascending=False).head(K)
    return movies[movies.movieId.isin(top_movies.index)].assign(
        score=top_movies.values
    )

# ---------------- STREAMLIT UI ----------------
st.markdown("<h1 style='text-align:center;'>🎬 Movie Recommender System</h1>", unsafe_allow_html=True)
st.write(
    "Personalized movie recommendations using **ML-based Collaborative Filtering (Truncated SVD)**"
)

user_id = st.number_input(
    "👤 Enter User ID",
    min_value=1,
    step=1
)

if st.button("🎯 Get Recommendations"):
    with st.spinner("Generating recommendations..."):
        recommendations = recommend(user_id)

    st.subheader("✨ Recommended Movies")

    if recommendations.empty:
        st.warning("No recommendations found.")
    else:
        cols = st.columns(3)   # 3 cards per row

    for idx, (_, row) in enumerate(recommendations.iterrows()):
        with cols[idx % 3]:
            poster = get_poster(row["title"])

            if poster:
                st.image(poster, use_column_width=True)
            else:
                st.markdown(
                    "<div style='height:300px;"
                    "background:#ddd;"
                    "display:flex;"
                    "align-items:center;"
                    "justify-content:center;"
                    "border-radius:10px;'>🎬</div>",
                    unsafe_allow_html=True
                )

            st.markdown(f"**{row['title']}**")
            st.caption(f"Score: {row['score']}")

            poster = get_poster(row["title"])

            if poster:
                st.image(poster, width=220)
            else:
                st.markdown(
                    "<div style='width:220px;height:330px;"
                    "background:#ddd;display:flex;"
                    "align-items:center;justify-content:center;"
                    "border-radius:8px;'>🎬 No Poster</div>",
                    unsafe_allow_html=True
                )


            if poster:
                st.image(poster, width=220)
            else:
                st.caption("Poster not available")

            st.markdown(f"### {row['title']}")
            st.markdown(f"**Score:** {row['score']}")
            st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
# st.caption("Built with Python • scikit-learn • Streamlit")
