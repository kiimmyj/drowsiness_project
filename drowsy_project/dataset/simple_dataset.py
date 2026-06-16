import torch
from torch.utils.data import Dataset
import random

class DrowsyDataset(Dataset):
    def __init__(self, size=500):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        x = torch.randn(3, 224, 224)

        # 0 = alert, 1 = drowsy
        y = 1 if random.random() > 0.5 else 0

        return x, y