import torch
import pandas as pd
from src.model import NCF

# Load data
ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

import json

with open("models/metadata.json") as f:
    meta = json.load(f)

num_users = meta["num_users"]
num_items = meta["num_items"]


# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NCF(num_users, num_items)
model.load_state_dict(torch.load("models/ncf_model.pt", map_location=device))
model.to(device)
model.eval()

def recommend(user_id, K=10):
    # Cold start
    if user_id not in ratings.userId.unique():
        popular = (
            ratings.groupby("movieId")["rating"]
            .count()
            .sort_values(ascending=False)
            .head(K)
            .index
        )
        return movies[movies.movieId.isin(popular)]

    movie_ids = movies.movieId.values
    user_tensor = torch.tensor([user_id] * len(movie_ids)).to(device)
    movie_tensor = torch.tensor(movie_ids).to(device)

    with torch.no_grad():
        scores = model(user_tensor, movie_tensor).cpu().numpy()

    recs = pd.DataFrame({
        "movieId": movie_ids,
        "score": scores
    })

    watched = ratings[ratings.userId == user_id].movieId
    recs = recs[~recs.movieId.isin(watched)]

    top_movies = recs.sort_values("score", ascending=False).head(K)

    return movies.merge(top_movies, on="movieId")
