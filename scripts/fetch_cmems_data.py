"""
Scaled Data Ingestion Engine for OceanEmbed.
Fetches multi-year CMEMS GLORYS12V1 data across the North Indian Ocean,
extracts high-density 32x32 patches, and builds a comprehensive dataset archive.
"""

import os
import numpy as np
import xarray as xr


def extract_scaled_patches(
    nc_file_path: str = "data/oceanic/cmems_north_indian_ocean.nc",
    output_npz_path: str = "data/oceanic/ocean_patches_large.npz",
    patch_size: int = 32,
    stride: int = 16  # Overlapping stride to scale dataset volume by 4x
):
    if not os.path.exists(nc_file_path):
        print(f"File {nc_file_path} not found. Please place your extended CMEMS NetCDF file in data/oceanic/.")
        return

    print("Loading extended CMEMS dataset...")
    ds = xr.open_dataset(nc_file_path)

    # Variables: SST (thetao at depth 0), SSS (so at depth 0), SLA (zos)
    # Target: thetao across all 15 depth levels
    sst = ds['thetao'].isel(depth=0).values
    sss = ds['so'].isel(depth=0).values
    sla = ds['zos'].values
    target_temp = ds['thetao'].values  # (Time/Depth, Lat, Lon) or (Time, Depth, Lat, Lon)

    # Handle time dimension if present
    if len(target_temp.shape) == 4:
        num_times, num_depths, h, w = target_temp.shape
    else:
        num_times = 1
        num_depths, h, w = target_temp.shape
        sst = np.expand_dims(sst, axis=0)
        sss = np.expand_dims(sss, axis=0)
        sla = np.expand_dims(sla, axis=0)
        target_temp = np.expand_dims(target_temp, axis=0)

    x_patches, y_patches = [], []

    print(f"Extracting patches (Size: {patch_size}x{patch_size}, Stride: {stride})...")
    for t in range(num_times):
        for i in range(0, h - patch_size + 1, stride):
            for j in range(0, w - patch_size + 1, stride):
                # Surface Input: (3, H, W)
                x_patch = np.stack([
                    sst[t, i:i+patch_size, j:j+patch_size],
                    sss[t, i:i+patch_size, j:j+patch_size],
                    sla[t, i:i+patch_size, j:j+patch_size]
                ], axis=0)

                # Subsurface Target: (15, H, W)
                y_patch = target_temp[t, :, i:i+patch_size, j:j+patch_size]

                # Clean missing/land mask values
                if not np.isnan(x_patch).any() and not np.isnan(y_patch).any():
                    x_patches.append(x_patch)
                    y_patches.append(y_patch)

    X_arr = np.array(x_patches, dtype=np.float32)
    Y_arr = np.array(y_patches, dtype=np.float32)

    print(f"Extracted Total Valid Patches: {X_arr.shape[0]}")
    os.makedirs(os.path.dirname(output_npz_path), exist_ok=True)
    np.savez_compressed(output_npz_path, X=X_arr, Y=Y_arr)
    print(f"Large patch dataset saved successfully to {output_npz_path}!")


if __name__ == "__main__":
    extract_scaled_patches()