"""
Volumetric Evaluation Script for Extended SpatialOceanNet Datasets.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dl.oceanic.image_ocean_model import SpatialOceanNet, DEPTH_LEVELS


def evaluate():
    model_path = "models/spatial_ocean_net.pth"
    stats_path = "data/oceanic/norm_stats.npz"
    data_path = "data/oceanic/ocean_patches_large.npz"
    
    if not os.path.exists(data_path):
        data_path = "data/oceanic/ocean_patches_100k.npz"

    plot_save_path = "data/oceanic/subsurface_evaluation.png"

    if not os.path.exists(model_path) or not os.path.exists(stats_path) or not os.path.exists(data_path):
        raise FileNotFoundError("Required model checkpoint, stats, or dataset missing in 'data/oceanic/' or 'models/'.")

    stats = np.load(stats_path)
    x_mean, x_std = stats['x_mean'], stats['x_std']
    y_mean, y_std = stats['y_mean'], stats['y_std']

    data = np.load(data_path)
    X = data['X'].astype(np.float32)
    Y = data['Y'].astype(np.float32)

    X_norm = (X - x_mean) / x_std
    tensor_X = torch.tensor(X_norm, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpatialOceanNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Running evaluation on {len(X)} patches using {device}...")

    with torch.no_grad():
        preds_norm = model(tensor_X.to(device)).cpu().numpy()

    preds_3d = preds_norm * y_std + y_mean

    y_flat = Y.flatten()
    pred_flat = preds_3d.flatten()

    rmse = np.sqrt(mean_squared_error(y_flat, pred_flat))
    mae = mean_absolute_error(y_flat, pred_flat)
    r2 = r2_score(y_flat, pred_flat)

    print("\n==========================================")
    print(" SpatialOceanNet Extended Evaluation")
    print("==========================================")
    print(f" Root Mean Squared Error (RMSE) : {rmse:.4f} °C")
    print(f" Mean Absolute Error (MAE)      : {mae:.4f} °C")
    print(f" Coefficient of Determination (R²) : {r2:.4f}")
    print("==========================================\n")

    depth_rmse = []
    for d_idx in range(len(DEPTH_LEVELS)):
        layer_y = Y[:, d_idx, :, :].flatten()
        layer_pred = preds_3d[:, d_idx, :, :].flatten()
        layer_rmse = np.sqrt(mean_squared_error(layer_y, layer_pred))
        depth_rmse.append(layer_rmse)

    plt.figure(figsize=(8, 6))
    plt.plot(depth_rmse, DEPTH_LEVELS, marker='o', color='crimson', linewidth=2, label='Layer RMSE (°C)')
    plt.gca().invert_yaxis()
    plt.title("SpatialOceanNet: Reconstruction Error Across Depths")
    plt.xlabel("Root Mean Squared Error (°C)")
    plt.ylabel("Depth Level (m)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(plot_save_path), exist_ok=True)
    plt.savefig(plot_save_path, dpi=300)
    print(f"Evaluation plot saved to: {plot_save_path}")


if __name__ == "__main__":
    evaluate()