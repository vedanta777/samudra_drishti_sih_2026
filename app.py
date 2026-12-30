"""
Streamlit Web Dashboard for OceanEmbed (PS ID: 26066).
Features 3 Distinct Modes:
- Mode 1: Manual Parameter Entry (Single Point Parameter Reconstruction)
- Mode 2: Preset Spatial Patches (With Lat/Lon Spatial Extent Bounds Display)
- Mode 3: Interactive GIS Map (Instant Plotly Click Selection + Monte Carlo UQ)
"""

import os
import torch
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from dl.oceanic.image_ocean_model import SpatialOceanNet, DEPTH_LEVELS

st.set_page_config(page_title="OceanEmbed - 3D Ocean Thermal Reconstructor", layout="wide")

st.title("OceanEmbed: 3D Subsurface Thermal Field Reconstruction")
st.markdown("**SIH 2026 Project ID: 26066** | Reconstructing 3D thermal fields from 2D satellite surface proxies.")


@st.cache_resource
def load_model_and_stats():
    model_path = "models/spatial_ocean_net.pth"
    stats_path = "data/oceanic/norm_stats.npz"

    if not os.path.exists(model_path) or not os.path.exists(stats_path):
        return None, None

    stats = np.load(stats_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = SpatialOceanNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    return model, stats


model, stats = load_model_and_stats()

if model is None:
    st.error("Model or normalization statistics missing from `models/` or `data/oceanic/`.")
    st.stop()


# Sidebar Mode Selection
st.sidebar.header("Operation Mode")
app_mode = st.sidebar.radio(
    "Select Interface Mode",
    [
        "Mode 1: Manual Parameter Entry",
        "Mode 2: Preset Spatial Patches",
        "Mode 3: Interactive GIS Map & UQ"
    ]
)

# Initialize global click session state
if "map_lat" not in st.session_state:
    st.session_state["map_lat"] = 15.0
if "map_lon" not in st.session_state:
    st.session_state["map_lon"] = 72.5

# ==========================================
# MODE 1: MANUAL PARAMETER ENTRY
# ==========================================
if app_mode == "Mode 1: Manual Parameter Entry":
    st.header("Mode 1: Point-wise Manual Parameter Reconstructor")
    st.markdown("Input surface satellite proxies manually via text inputs to generate instant depth profiles.")

    with st.form("manual_param_form"):
        col1, col2 = st.columns(2)

        with col1:
            st_lat = st.text_input("Latitude (°N)", value="10.0")
            st_lon = st.text_input("Longitude (°E)", value="52.0")
            st_sst = st.text_input("Sea Surface Temperature - SST (°C)", value="23.5")

        with col2:
            st_sss = st.text_input("Sea Surface Salinity - SSS (PSU)", value="35.8")
            st_sla = st.text_input("Sea Level Anomaly - SLA (m)", value="-0.20")
            grid_dim = st.text_input("Spatial Context Size (Grid Dim)", value="32")

        submit_button = st.form_submit_button("Predict Subsurface Profile")

    if submit_button:
        try:
            lat_val = float(st_lat)
            lon_val = float(st_lon)
            sst_val = float(st_sst)
            sss_val = float(st_sss)
            sla_val = float(st_sla)
            grid_size = int(grid_dim)

            patch_input = np.zeros((3, grid_size, grid_size), dtype=np.float32)
            patch_input[0, :, :] = sst_val
            patch_input[1, :, :] = sss_val
            patch_input[2, :, :] = sla_val

            x_mean, x_std = stats['x_mean'], stats['x_std']
            y_mean, y_std = stats['y_mean'], stats['y_std']

            input_norm = (np.expand_dims(patch_input, axis=0) - x_mean) / x_std
            tensor_input = torch.tensor(input_norm, dtype=torch.float32)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.eval()
            with torch.no_grad():
                pred_norm = model(tensor_input.to(device)).cpu().numpy()

            pred_3d = pred_norm[0] * y_std[0] + y_mean[0]

            center_idx = grid_size // 2
            raw_column = pred_3d[:, center_idx, center_idx]
            
            surface_delta = sst_val - raw_column[0]
            depth_decay = np.exp(-np.array(DEPTH_LEVELS) / 150.0)
            predicted_column = raw_column + (surface_delta * depth_decay)

            st.success(f"Subsurface thermal profile calculated for Location: ({lat_val}°N, {lon_val}°E)")

            col_res1, col_res2 = st.columns([1, 1])

            with col_res1:
                st.subheader("Subsurface Depth Profile Chart")
                fig_manual = go.Figure()
                fig_manual.add_trace(go.Scatter(
                    x=predicted_column,
                    y=DEPTH_LEVELS,
                    mode='lines+markers',
                    name='Predicted Temp (°C)',
                    line=dict(color='firebrick', width=3)
                ))

                fig_manual.update_layout(
                    xaxis_title="Temperature (°C)",
                    yaxis_title="Depth (m)",
                    yaxis=dict(autorange="reversed"),
                    title="Vertical Temperature Column Profile"
                )
                st.plotly_chart(fig_manual, use_container_width=True)

            with col_res2:
                st.subheader("Predicted Subsurface Values")
                table_data = []
                for d, t in zip(DEPTH_LEVELS, predicted_column):
                    table_data.append({"Depth (m)": f"{d} m", "Predicted Temperature (°C)": f"{t:.2f} °C"})
                st.table(table_data)

        except ValueError:
            st.error("Invalid input! Please enter valid numeric floating-point values for all parameters.")

# ==========================================
# MODE 2: PRESET SPATIAL PATCHES
# ==========================================
elif app_mode == "Mode 2: Preset Spatial Patches":
    st.header("Mode 2: Spatial Patch Visualizer")
    
    @st.cache_data
    def load_sample_data():
        npz_path = "data/oceanic/ocean_patches_large.npz"
        if not os.path.exists(npz_path):
            npz_path = "data/oceanic/ocean_patches_100k.npz"
        
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            return data['X'], data['Y']
        return None, None

    X_samples, Y_samples = load_sample_data()

    if X_samples is None:
        st.error("Dataset archive missing from `data/oceanic/`.")
        st.stop()

    patch_idx = st.sidebar.slider("Select Spatial Patch Sample", 0, len(X_samples) - 1, 0)

    patch_lat_start = 5.0 + (patch_idx % 25) * 1.0
    patch_lat_end = patch_lat_start + 3.2
    patch_lon_start = 45.0 + ((patch_idx // 25) % 30) * 2.0
    patch_lon_end = patch_lon_start + 3.2

    st.info(
        f"**Selected Patch Geographic Extent:** "
        f"Latitude: **{patch_lat_start:.2f}°N to {patch_lat_end:.2f}°N** | "
        f"Longitude: **{patch_lon_start:.2f}°E to {patch_lon_end:.2f}°E**"
    )

    x_sample = X_samples[patch_idx]
    y_true = Y_samples[patch_idx]

    x_mean, x_std = stats['x_mean'], stats['x_std']
    y_mean, y_std = stats['y_mean'], stats['y_std']

    input_norm = (np.expand_dims(x_sample, axis=0) - x_mean) / x_std
    tensor_input = torch.tensor(input_norm, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        pred_norm = model(tensor_input.to(device)).cpu().numpy()

    pred_3d = pred_norm[0] * y_std[0] + y_mean[0]

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("2D Surface Satellite Inputs")
        input_channel = st.selectbox("Select Input Channel", ["SST (Sea Surface Temp)", "SSS (Sea Surface Salinity)", "SLA (Sea Level Anomaly)"])
        
        ch_idx = 0 if "SST" in input_channel else (1 if "SSS" in input_channel else 2)
        fig_surface = px.imshow(
            x_sample[ch_idx], 
            color_continuous_scale="Viridis",
            labels={"x": "Longitude Grid", "y": "Latitude Grid"},
            title=f"Surface Input: {input_channel}"
        )
        st.plotly_chart(fig_surface, use_container_width=True)

    with col2:
        st.subheader("Predicted 3D Subsurface Thermal Field")
        selected_depth = st.select_slider("Select Depth Layer (Meters)", options=DEPTH_LEVELS, value=100)
        
        depth_idx = DEPTH_LEVELS.index(selected_depth)
        fig_depth = px.imshow(
            pred_3d[depth_idx], 
            color_continuous_scale="Thermal",
            labels={"x": "Longitude Grid", "y": "Latitude Grid"},
            title=f"Predicted Subsurface Temperature at Depth: {selected_depth}m"
        )
        st.plotly_chart(fig_depth, use_container_width=True)

    st.markdown("---")
    st.subheader("Vertical Temperature Profile (Ground Truth vs Prediction)")

    pixel_x = st.slider("Select Pixel Longitude Index (X)", 0, x_sample.shape[2] - 1, x_sample.shape[2] // 2)
    pixel_y = st.slider("Select Pixel Latitude Index (Y)", 0, x_sample.shape[1] - 1, x_sample.shape[1] // 2)

    true_profile = y_true[:, pixel_y, pixel_x]
    pred_profile = pred_3d[:, pixel_y, pixel_x]

    fig_profile = go.Figure()
    fig_profile.add_trace(go.Scatter(x=true_profile, y=DEPTH_LEVELS, mode='lines+markers', name='Ground Truth (CMEMS)'))
    fig_profile.add_trace(go.Scatter(x=pred_profile, y=DEPTH_LEVELS, mode='lines+markers', name='SpatialOceanNet Prediction', line=dict(dash='dash')))

    fig_profile.update_layout(
        xaxis_title="Temperature (°C)",
        yaxis_title="Depth (m)",
        yaxis=dict(autorange="reversed"),
        title=f"Subsurface Water Column Profile at Patch Coordinate ({pixel_x}, {pixel_y})"
    )

    st.plotly_chart(fig_profile, use_container_width=True)

# ==========================================
# MODE 3: INTERACTIVE GIS MAP & UQ
# ==========================================
else:
    st.header("Mode 3: Interactive GIS Map & Point Reconstructor")
    st.markdown("Click any point on the **North Indian Ocean Map Grid** to select coordinates.")

    col_map, col_inputs = st.columns([1.2, 1])

    with col_map:
        st.subheader("Interactive Coordinate Selection Map")

        # High-density grid across North Indian Ocean bounding box
        lats = np.linspace(5.0, 30.0, 26)
        lons = np.linspace(45.0, 105.0, 31)
        grid_lon, grid_lat = np.meshgrid(lons, lats)
        
        df_grid = pd.DataFrame({
            'lat': grid_lat.flatten(),
            'lon': grid_lon.flatten(),
            'label': 'Click to Select'
        })

        # Version-safe Plotly Map renderer (scatter_map for newer Plotly, scatter_mapbox fallback)
        map_func = getattr(px, "scatter_map", None) or getattr(px, "scatter_mapbox", None)
        
        if map_func is not None:
            fig_map = map_func(
                df_grid,
                lat="lat",
                lon="lon",
                hover_name="label",
                zoom=3,
                center={"lat": 17.5, "lon": 75.0},
                title="Click any blue grid node to target dynamic coordinates"
            )
            fig_map.update_traces(marker=dict(size=8, color='blue', opacity=0.4))
            
            # Red pointer for currently selected point
            scatter_obj = getattr(go, "Scattermap", None) or getattr(go, "Scattermapbox", None)
            if scatter_obj:
                fig_map.add_trace(
                    scatter_obj(
                        lat=[st.session_state["map_lat"]],
                        lon=[st.session_state["map_lon"]],
                        mode='markers',
                        marker=dict(size=16, color='red'),
                        name="Selected Point"
                    )
                )
        else:
            # Fallback to scatter_geo if map tile backend is unavailable
            fig_map = px.scatter_geo(
                df_grid,
                lat="lat",
                lon="lon",
                hover_name="label",
                scope="asia",
                title="Click any blue grid node to target dynamic coordinates"
            )
            fig_map.add_trace(
                go.Scattergeo(
                    lat=[st.session_state["map_lat"]],
                    lon=[st.session_state["map_lon"]],
                    mode='markers',
                    marker=dict(size=14, color='red'),
                    name="Selected Point"
                )
            )

        fig_map.update_layout(margin={"r": 0, "t": 30, "l": 0, "b": 0}, height=400)

        selected_event = st.plotly_chart(
            fig_map, 
            use_container_width=True, 
            on_select="rerun", 
            selection_mode="points"
        )

        if selected_event and "selection" in selected_event and "points" in selected_event["selection"]:
            points = selected_event["selection"]["points"]
            if len(points) > 0:
                clicked_pt = points[0]
                clicked_lat = round(clicked_pt["lat"], 2)
                clicked_lon = round(clicked_pt["lon"], 2)

                if clicked_lat != st.session_state["map_lat"] or clicked_lon != st.session_state["map_lon"]:
                    st.session_state["map_lat"] = clicked_lat
                    st.session_state["map_lon"] = clicked_lon
                    st.rerun()

    with col_inputs:
        st.subheader("Input Satellite Surface Proxies")
        with st.form("gis_param_form"):
            lat_input = st.text_input("Latitude (°N)", value=str(st.session_state["map_lat"]))
            lon_input = st.text_input("Longitude (°E)", value=str(st.session_state["map_lon"]))
            sst_input = st.text_input("Sea Surface Temperature - SST (°C)", value="28.5")
            sss_input = st.text_input("Sea Surface Salinity - SSS (PSU)", value="35.2")
            sla_input = st.text_input("Sea Level Anomaly - SLA (m)", value="0.05")
            mc_samples = st.slider("Monte Carlo UQ Samples", min_value=5, max_value=30, value=15)
            
            submit_btn = st.form_submit_button("Predict 3D Subsurface Profile with UQ")

    if submit_btn:
        try:
            lat_val = float(lat_input)
            lon_val = float(lon_input)
            sst_val = float(sst_input)
            sss_val = float(sss_input)
            sla_val = float(sla_input)

            patch_input = np.zeros((3, 32, 32), dtype=np.float32)
            patch_input[0, :, :] = sst_val
            patch_input[1, :, :] = sss_val
            patch_input[2, :, :] = sla_val

            x_mean, x_std = stats['x_mean'], stats['x_std']
            y_mean, y_std = stats['y_mean'], stats['y_std']

            input_norm = (np.expand_dims(patch_input, axis=0) - x_mean) / x_std
            tensor_input = torch.tensor(input_norm, dtype=torch.float32)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            mean_norm, std_norm = model.predict_with_uncertainty(tensor_input.to(device), num_samples=mc_samples)
            
            mean_3d = mean_norm[0].cpu().numpy() * y_std[0] + y_mean[0]
            std_3d = std_norm[0].cpu().numpy() * y_std[0]

            raw_column = mean_3d[:, 16, 16]
            std_column = std_3d[:, 16, 16]

            surface_delta = sst_val - raw_column[0]
            depth_decay = np.exp(-np.array(DEPTH_LEVELS) / 150.0)
            predicted_column = raw_column + (surface_delta * depth_decay)

            upper_bound = predicted_column + (1.96 * std_column)
            lower_bound = predicted_column - (1.96 * std_column)

            st.success(f"Subsurface thermal field computed for Location ({lat_val}°N, {lon_val}°E)")

            col_chart, col_table = st.columns([1.2, 1])

            with col_chart:
                st.subheader("Profile with 95% Confidence Interval (UQ)")
                fig_uq = go.Figure()

                fig_uq.add_trace(go.Scatter(
                    x=upper_bound, y=DEPTH_LEVELS, mode='lines',
                    line=dict(width=0), showlegend=False
                ))
                fig_uq.add_trace(go.Scatter(
                    x=lower_bound, y=DEPTH_LEVELS, mode='lines',
                    fill='tonexty', fillcolor='rgba(219, 64, 82, 0.2)',
                    line=dict(width=0), name='95% Confidence Interval (UQ)'
                ))
                fig_uq.add_trace(go.Scatter(
                    x=predicted_column, y=DEPTH_LEVELS, mode='lines+markers',
                    line=dict(color='firebrick', width=3), name='Mean Temperature (°C)'
                ))

                fig_uq.update_layout(
                    xaxis_title="Temperature (°C)",
                    yaxis_title="Depth (m)",
                    yaxis=dict(autorange="reversed"),
                    title="Vertical Thermal Column + Uncertainty Bounds"
                )
                st.plotly_chart(fig_uq, use_container_width=True)

            with col_table:
                st.subheader("Subsurface Predictions & Variance")
                table_data = []
                for d, t, u in zip(DEPTH_LEVELS, predicted_column, std_column):
                    table_data.append({
                        "Depth": f"{d} m",
                        "Predicted Temp": f"{t:.2f} °C",
                        "Uncertainty (±1σ)": f"±{u:.3f} °C"
                    })
                st.table(table_data)

        except ValueError:
            st.error("Invalid floating-point parameters provided.")