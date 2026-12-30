import numpy as np

# Load saved dataset archive
data = np.load("data/oceanic/ocean_patches_large.npz")
X = data["X"]
Y = data["Y"]

print(f"Total Entries (Pairs): {X.shape[0]}")
print(f"Input Shape per Batch:  {X.shape}")  # (N, 3, 32, 32)
print(f"Target Shape per Batch: {Y.shape}")  # (N, 15, 32, 32)
