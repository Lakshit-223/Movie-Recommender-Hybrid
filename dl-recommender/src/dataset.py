import pandas as pd
import torch
from torch.utils.data import Dataset

class MovieDataset(Dataset):
    def __init__(self, ratings):
        self.users = torch.tensor(ratings["userId"].values, dtype=torch.long)
        self.items = torch.tensor(ratings["movieId"].values, dtype=torch.long)
        self.labels = torch.tensor(ratings["implicit"].values, dtype=torch.float)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]
