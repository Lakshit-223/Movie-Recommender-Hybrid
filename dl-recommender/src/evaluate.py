import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import pandas as pd
import numpy as np
from src.model import NCF

# Load data
ratings = pd.read_csv("data/ratings.csv")
ratings["implicit"] = (ratings["rating"] >= 4).astype(int)

movies = pd.read_csv("data/movies.csv")

# Keep only positive interactions
ratings = ratings[ratings.implicit == 1]

import json

with open("models/metadata.json") as f:
    meta = json.load(f)

num_users = meta["num_users"]
num_items = meta["num_items"]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = NCF(num_users, num_items)
model.load_state_dict(torch.load("models/ncf_model.pt", map_location=device))
model.to(device)
model.eval()

def precision_recall_at_k(K=10):
    precisions, recalls = [], []

    for user_id in ratings.userId.unique():
        user_data = ratings[ratings.userId == user_id]

        # Skip users with too few interactions
        if len(user_data) < 2:
            continue

        # Leave-one-out
        test_item = user_data.movieId.iloc[-1]
        train_items = user_data.movieId.iloc[:-1]

        # Candidate items = all movies except train items
        candidates = movies[~movies.movieId.isin(train_items)].movieId.values

        user_tensor = torch.tensor([user_id] * len(candidates)).to(device)
        item_tensor = torch.tensor(candidates).to(device)

        with torch.no_grad():
            scores = model(user_tensor, item_tensor).cpu().numpy()

        top_k_items = candidates[np.argsort(scores)[-K:]]

        hit = int(test_item in top_k_items)

        precisions.append(hit / K)
        recalls.append(hit)

    return np.mean(precisions), np.mean(recalls)

p, r = precision_recall_at_k(K=10)

print(f"Precision@10: {p:.4f}")
print(f"Recall@10: {r:.4f}")
