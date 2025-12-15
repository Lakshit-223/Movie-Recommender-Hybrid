import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import joblib
import os

# Load data
ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

# Implicit feedback
ratings["implicit"] = ratings["rating"].apply(lambda x: 1 if x >= 4 else 0)

# User-item matrix
user_item = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="implicit",
    fill_value=0
)

sparse_matrix = csr_matrix(user_item.values)

# Train SVD
svd = TruncatedSVD(
    n_components=50,
    random_state=42
)
user_factors = svd.fit_transform(sparse_matrix)
item_factors = svd.components_

# Save artifacts
os.makedirs("models", exist_ok=True)

joblib.dump(svd, "models/svd_model.pkl")
np.save("models/user_factors.npy", user_factors)
np.save("models/item_factors.npy", item_factors)

user_item.to_csv("models/user_item_matrix.csv")

print("✅ Model trained and saved successfully")
