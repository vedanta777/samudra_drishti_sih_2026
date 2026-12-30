"""
Optimized Training Pipeline for SpatialOceanNet on Extended Datasets.
Loads non-overlapping/overlapping patches from ocean_patches_large.npz,
applies channel-wise standardization, and trains SpatialOceanNet.
"""

import os
import sys
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dl.oceanic.image_ocean_model import SpatialOceanNet


class StandardizedOceanDataset(Dataset):
    def __init__(self, npz_path="data/oceanic/ocean_patches_large.npz", save_stats_path="data/oceanic/norm_stats.npz"):
        if not os.path.exists(npz_path):
            # Fallback to standard patches if large archive hasn't been extracted yet
            npz_path = "data/oceanic/ocean_patches_100k.npz"
            if not os.path.exists(npz_path):
                raise FileNotFoundError(f"Dataset missing. Run `scripts/fetch_cmems_data.py` first.")

        print(f"Loading patch dataset from: {npz_path}")
        data = np.load(npz_path)
        self.X = data['X'].astype(np.float32)  # Shape: (N, 3, H, W)
        self.Y = data['Y'].astype(np.float32)  # Shape: (N, 15, H, W)

        # Calculate Channel-wise Z-Score Standardization Metrics
        self.x_mean = np.mean(self.X, axis=(0, 2, 3), keepdims=True)
        self.x_std = np.std(self.X, axis=(0, 2, 3), keepdims=True) + 1e-7

        self.y_mean = np.mean(self.Y, axis=(0, 2, 3), keepdims=True)
        self.y_std = np.std(self.Y, axis=(0, 2, 3), keepdims=True) + 1e-7

        # Save Normalization Statistics
        os.makedirs(os.path.dirname(save_stats_path), exist_ok=True)
        np.savez(save_stats_path, x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std)

        # Normalize Features
        self.X_norm = (self.X - self.x_mean) / self.x_std
        self.Y_norm = (self.Y - self.y_mean) / self.y_std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X_norm[idx]), torch.tensor(self.Y_norm[idx])


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SpatialOceanNet on Device: {device}")

    dataset = StandardizedOceanDataset(
        npz_path="data/oceanic/ocean_patches_large.npz",
        save_stats_path="data/oceanic/norm_stats.npz"
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = SpatialOceanNet(p_dropout=0.1).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    os.makedirs("models", exist_ok=True)
    best_val_loss = float('inf')

    print(f"Starting Training Epochs on {len(dataset)} total patches...")
    for epoch in range(1, 41):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x_batch.size(0)

        train_loss /= train_size

        # Validation Step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                preds = model(x_batch)
                loss = criterion(preds, y_batch)
                val_loss += loss.item() * x_batch.size(0)

        val_loss /= val_size

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/40 | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/spatial_ocean_net.pth")

    print("Training complete. Checkpoint saved to 'models/spatial_ocean_net.pth'.")


if __name__ == "__main__":
    train()