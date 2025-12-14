import numpy as np
import pandas as pd

ratings = pd.read_csv("data/ratings.csv")
user_item = pd.read_csv("models/user_item_matrix.csv", index_col=0)

user_factors = np.load("models/user_factors.npy")
item_factors = np.load("models/item_factors.npy")

def precision_recall_at_k(K=10):
    precisions, recalls = [], []

    for idx, user_id in enumerate(user_item.index):
        scores = np.dot(user_factors[idx], item_factors)
        score_series = pd.Series(scores, index=user_item.columns)

        watched = ratings[ratings.userId == user_id].movieId
        score_series = score_series.drop(watched, errors="ignore")

        top_k = score_series.sort_values(ascending=False).head(K).index
        relevant = ratings[
            (ratings.userId == user_id) & (ratings.rating >= 4)
        ].movieId

        if len(relevant) == 0:
            continue

        hit_count = len(set(top_k) & set(relevant))
        precisions.append(hit_count / K)
        recalls.append(hit_count / len(relevant))

    return np.mean(precisions), np.mean(recalls)

p, r = precision_recall_at_k()
print(f"Precision@10: {p:.3f}")
print(f"Recall@10: {r:.3f}")
