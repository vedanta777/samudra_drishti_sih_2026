"""
Operational Inference Engine for OceanEmbed SpatialOceanNet.
Infers 3D subsurface ocean temperature volumes from 2D surface grids
and exports structured NetCDF files.
"""

import os
import sys
import torch
import numpy as np
import xarray as xr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dl.oceanic.image_ocean_model import SpatialOceanNet, DEPTH_LEVELS


def infer_subsurface_volume(
    sst_grid: np.ndarray,
    sss_grid: np.ndarray,
    sla_grid: np.ndarray,
    model_path: str = "models/spatial_ocean_net.pth",
    stats_path: str = "data/oceanic/norm_stats.npz",
    output_nc: str = "data/oceanic/predicted_subsurface_volume.nc"
):
    if not os.path.exists(model_path) or not os.path.exists(stats_path):
        raise FileNotFoundError("Model checkpoint or normalization statistics missing.")

    stats = np.load(stats_path)
    x_mean, x_std = stats['x_mean'], stats['x_std']
    y_mean, y_std = stats['y_mean'], stats['y_std']

    surface_tensor = np.stack([sst_grid, sss_grid, sla_grid], axis=0)
    surface_tensor = np.expand_dims(surface_tensor, axis=0).astype(np.float32)

    norm_input = (surface_tensor - x_mean) / x_std
    tensor_input = torch.tensor(norm_input, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpatialOceanNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        norm_pred = model(tensor_input.to(device)).cpu().numpy()

    pred_3d_temp = norm_pred[0] * y_std[0] + y_mean[0]

    h, w = sst_grid.shape
    lats = np.linspace(5.0, 30.0, h)
    lons = np.linspace(45.0, 105.0, w)

    ds = xr.Dataset(
        data_vars={
            "predicted_temperature": (("depth", "latitude", "longitude"), pred_3d_temp),
            "input_sst": (("latitude", "longitude"), sst_grid),
            "input_sss": (("latitude", "longitude"), sss_grid),
            "input_sla": (("latitude", "longitude"), sla_grid),
        },
        coords={
            "depth": DEPTH_LEVELS,
            "latitude": lats,
            "longitude": lons,
        },
        attrs={"description": "SpatialOceanNet 3D Subsurface Ocean Temperature Reconstruction"}
    )

    os.makedirs(os.path.dirname(output_nc), exist_ok=True)
    ds.to_netcdf(output_nc)
    print(f"Inference complete! Output 3D Volume exported to: {output_nc}")
    return pred_3d_temp


if __name__ == "__main__":
    data_path = "data/oceanic/ocean_patches_100k.npz"
    if os.path.exists(data_path):
        sample_data = np.load(data_path)['X'][0]
        sst, sss, sla = sample_data[0], sample_data[1], sample_data[2]
        infer_subsurface_volume(sst, sss, sla)