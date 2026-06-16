import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.cnn_baseline import CNNBaseline
from dataset.simple_dataset import DrowsyDataset

print("🚀 Training start")

# -------------------------
# Dataset
# -------------------------
dataset = DrowsyDataset()
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# -------------------------
# Model
# -------------------------
model = CNNBaseline()

# -------------------------
# Loss / Optimizer
# -------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -------------------------
# Training loop
# -------------------------
for epoch in range(3):
    total_loss = 0

    for imgs, labels in loader:
        optimizer.zero_grad()

        outputs = model(imgs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

# -------------------------
# Accuracy 계산
# -------------------------
correct = 0
total = 0

with torch.no_grad():
    for imgs, labels in loader:
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

print("✅ Training finished")
print("🎯 Accuracy:", correct / total)