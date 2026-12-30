# OceanEmbed — 3D Subsurface Thermal Field Reconstruction

**Smart India Hackathon (SIH) 2026 | Problem Statement ID: 26066**

OceanEmbed reconstructs 3D subsurface ocean temperature fields across the North Indian Ocean from 2D satellite surface proxies using **SpatialOceanNet**, a PyTorch convolutional architecture equipped with **Monte Carlo Dropout** for uncertainty quantification (UQ) and an interactive **Streamlit** dashboard.

---

## Key Capabilities

* **Surface-to-Subsurface Reconstruction:** Maps 3 surface channels—Sea Surface Temperature (`thetao` at surface), Sea Surface Salinity (`so` at surface), and Sea Level Anomaly (`zos`)—to 15 standard depth levels (`0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000` m) on `32×32` spatial patches.
* **Uncertainty Quantification:** Uses stochastic forward passes (`predict_with_uncertainty`) to estimate mean predictions and `±1σ` / 95% confidence intervals.
* **Memory-Safe Scaling Pipeline:** Supports ultra-scaled patch archives via reduced spatial strides (`stride=8`), 8-fold dihedral (`D4`) rotations/flips, read-only NumPy memory mapping (`mmap_mode='r'`), subset Z-score normalization, and chunked evaluation.
* **Interactive GIS Dashboard (`app.py`):**
  * **Mode 1 — Manual Parameter Entry:** Point-wise thermal profile reconstruction from custom SST, SSS, and SLA inputs.
  * **Mode 2 — Preset Spatial Patches:** Browse extracted patches, inspect surface/depth heatmaps, and compare ground truth vs. prediction profiles.
  * **Mode 3 — Interactive GIS Map & UQ:** Select North Indian Ocean coordinates on a Plotly grid and visualize 95% confidence bounds.

---

## Data Source & Prototype Scope

* **Reanalysis Product:** Copernicus Marine Environment Monitoring Service (CMEMS) GLORYS12V1 (`cmems_mod_glo_phy_my_0.083deg_P1D-m`).
* **Variables:** `thetao` (potential temperature), `so` (salinity), `zos` (sea level anomaly).
* **Prototype Slice:** 10-day daily window (`2023-01-01` to `2023-01-10`), 15 depth levels, yielding **490** land-masked `32×32` patch pairs at default extraction settings. *(For full seasonal/inter-annual skill, extend the NetCDF download range before patch extraction.)*

---

## Repository Layout

```text
├── app.py                          # Streamlit dashboard (Modes 1, 2, and 3)
├── dl/
│   └── oceanic/
│       ├── image_ocean_model.py    # SpatialOceanNet + MC Dropout + DEPTH_LEVELS
│       ├── train_optimized.py      # Memory-mapped training & subset stats
│       └── evaluate_3d.py          # Chunked RMSE, MAE, R², and depth-error plot
├── scripts/
│   └── fetch_cmems_data.py         # Patch extraction (and optional D4 augmentation)
├── data/
│   └── oceanic/
│       ├── cmems_north_indian_ocean.nc
│       ├── ocean_patches_large.npz # or ocean_patches_ultra.npz
│       ├── norm_stats.npz
│       └── subsurface_evaluation.png
└── models/
    └── spatial_ocean_net.pth
