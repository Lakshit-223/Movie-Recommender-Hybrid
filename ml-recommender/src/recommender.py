import numpy as np
import pandas as pd
import joblib

# Load assets
svd = joblib.load("models/svd_model.pkl")
user_factors = np.load("models/user_factors.npy")
item_factors = np.load("models/item_factors.npy")

ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")
user_item = pd.read_csv("models/user_item_matrix.csv", index_col=0)

def recommend(user_id, K=10):
    if user_id not in user_item.index:
        popular = (
            ratings.groupby("movieId")["rating"]
            .count()
            .sort_values(ascending=False)
            .head(K)
            .index
        )
        return movies[movies.movieId.isin(popular)]

    user_idx = user_item.index.get_loc(user_id)

    scores = np.dot(user_factors[user_idx], item_factors)
    movie_scores = pd.Series(scores, index=user_item.columns)

    watched = ratings[ratings.userId == user_id].movieId
    movie_scores = movie_scores.drop(watched, errors="ignore")

    top_movies = movie_scores.sort_values(ascending=False).head(K).index
    return movies[movies.movieId.isin(top_movies)]
