import torch
import pandas as pd
from torch.utils.data import DataLoader
from dataset import MovieDataset
from model import NCF

ratings = pd.read_csv("data/ratings.csv")
ratings["implicit"] = (ratings["rating"] >= 4).astype(int)

num_users = ratings.userId.max()
num_items = ratings.movieId.max()

# Save metadata
import json
with open("models/metadata.json", "w") as f:
    json.dump(
        {"num_users": int(num_users), "num_items": int(num_items)},
        f
    )



dataset = MovieDataset(ratings)
loader = DataLoader(dataset, batch_size=256, shuffle=True)

model = NCF(num_users, num_items)
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

for epoch in range(15):
    total_loss = 0
    for user, item, label in loader:
        user, item, label = user.to(device), item.to(device), label.to(device)

        optimizer.zero_grad()
        pred = model(user, item)
        loss = criterion(pred, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "models/ncf_model.pt")
print("✅ DL model trained & saved")
