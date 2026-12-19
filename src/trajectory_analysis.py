import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from src.era5 import sample_era5
from src.cams import sample_cams

def accumulate_over_trajectory_era5(trajectory_df, era5_ds, variable):
    """
    Accumulate an ERA5 variable over a HYSPLIT trajectory.

    Parameters
    ----------
    trajectory_df : pandas.DataFrame
        HYSPLIT trajectory dataframe returned by parse_hysplit().
        Must contain datetime, latitude and longitude columns.
    era5_ds : xarray.Dataset
        ERA5 dataset.
    variable : str
        Variable to sample, e.g. 't2m' or 'tp'.

    Returns
    -------
    acc : float
        Accumulated value of the variable.
    """

    acc = 0.
    for row in trajectory_df.itertuples():
        acc += sample_era5(era5_ds=era5_ds, variable=variable, lat=row.latitude, lon=row.longitude, time=row.datetime)
    return acc

def accumulate_over_trajectory_cams(trajectory_df, cams_ds, variable):
    """
    Accumulate a CAMS variable over a HYSPLIT trajectory.

    Parameters
    ----------
    trajectory_df : pandas.DataFrame
        HYSPLIT trajectory dataframe returned by parse_hysplit().
        Must contain datetime, latitude and longitude columns.
    cams_ds : xarray.Dataset
        CAMS dataset.
    variable : str
        Variable to sample, e.g. 'particulate_matter_2.5um' or 'pm10_sea_salt_dry'.

    Returns
    -------
    acc : float
        Accumulated value of the variable.
    """

    acc = 0.
    for row in trajectory_df.itertuples():
        acc += sample_cams(cams_ds=cams_ds, variable=variable, lat=row.latitude, lon=row.longitude, alt=row.height_agl, time=row.datetime)
    return acc

def animate_trajectory(
    trajectory_df,
    era5_ds,
    variable,
    output_path: Path,
    backwards=False,
    interval=200,
    fps=5,
    cmap="viridis",
    figsize=(10, 8),
    title=None,
    show=True,
    save=True,
    colorbar_label=None,
    trail_color="black",
    trail_width=1.5,
    marker_size=60,
    padding=1,
    frame_step=1,
):
    """
    Create an animated map of a HYSPLIT trajectory over ERA5 data.

    Parameters
    ----------
    trajectory_df : pandas.DataFrame
        HYSPLIT trajectory dataframe returned by parse_hysplit().
        Must contain datetime, latitude and longitude columns.

    era5_ds : xarray.Dataset
        ERA5 dataset.

    variable : str
        ERA5 variable to display (e.g. 't2m', 'tp').

    output_path : Path
        Output GIF filename.

    backwards : bool
        Whether to animate the trajectory forwards or backwards

    interval : int
        Delay between frames in milliseconds.

    fps : int
        GIF frame rate.

    cmap : str
        Matplotlib colormap.

    figsize : tuple
        Figure dimensions.

    title : str or None
        Animation title.

    show : bool
        Whether to display the animation.

    save : bool
        Whether to save the GIF.

    colorbar_label : str or None
        Label for the ERA5 colorbar.

    trail_color : str
        Color of the trajectory trail.

    trail_width : float
        Width of the trajectory trail.

    marker_size : float
        Size of the current-position marker.

    padding : float
        Additional spatial padding in degrees.

    frame_step : int
        Number of trajectory points between frames.

    Returns
    -------
    fig, animation
        Matplotlib figure and animation objects.
    """

    # -------------------------------------------------
    # Prepare trajectory
    # -------------------------------------------------

    trajectory_df = trajectory_df.sort_values("datetime").reset_index(drop=True)

    if trajectory_df.empty:
        raise ValueError("trajectory_df is empty.")

    required_columns = ["datetime", "latitude", "longitude"]

    for column in required_columns:
        if column not in trajectory_df.columns:
            raise ValueError(f"Missing trajectory column: {column}")

    # -------------------------------------------------
    # Prepare ERA5 data
    # -------------------------------------------------

    if variable not in era5_ds:
        raise KeyError(f"Variable '{variable}' not found in ERA5 dataset.")

    lat_name = "latitude"
    lon_name = "longitude"
    time_name = "valid_time"

    # Define spatial extent
    north = trajectory_df["latitude"].max() + padding
    south = trajectory_df["latitude"].min() - padding
    west = trajectory_df["longitude"].min() - padding
    east = trajectory_df["longitude"].max() + padding

    # Select ERA5 grid
    lat_values = era5_ds[lat_name].values
    lon_values = era5_ds[lon_name].values

    lat_slice = slice(north, south) if lat_values[0] > lat_values[-1] else slice(south, north)
    era5_ds_subset = era5_ds.sel({lat_name: lat_slice, lon_name: slice(west, east)})

    # -------------------------------------------------
    # Interpolate ERA5 data at each trajectory time
    # -------------------------------------------------

    era5_values = []

    for row in trajectory_df.itertuples():
        value = sample_era5(era5_ds=era5_ds, variable=variable, lat=row.latitude, lon=row.longitude, time=row.datetime)
        era5_values.append(value)

    trajectory_df = trajectory_df.copy()
    trajectory_df["era5_value"] = era5_values

    # -------------------------------------------------
    # Select animation frames
    # -------------------------------------------------

    frame_indices = list(range(0, len(trajectory_df), frame_step))

    if frame_indices[-1] != len(trajectory_df) - 1:
        frame_indices.append(len(trajectory_df) - 1)

    # Reverse animation direction if requested
    if backwards:
        frame_indices = frame_indices[::-1]

    # -------------------------------------------------
    # Create figure
    # -------------------------------------------------

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

    # Initial ERA5 field
    initial_time = trajectory_df["datetime"].iloc[0]

    field = era5_ds_subset[variable].interp({time_name: np.datetime64(initial_time)})

    lats = field[lat_name].values
    lons = field[lon_name].values
    values = field.values

    # Color normalization
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)

    if vmin == vmax:
        vmax = vmin + 1

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    mesh = ax.pcolormesh(lons, lats, values, cmap=cmap, norm=norm, shading="auto", transform=ccrs.PlateCarree(), zorder=0)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)

    if colorbar_label is None:
        colorbar_label = variable
    cbar.set_label(colorbar_label)

    # Add geographical features
    ax.add_feature(cfeature.LAND, facecolor="none", edgecolor="none", zorder=1)
    # International borders
    ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor="black", zorder=3)
    # Coastlines
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="black", zorder=3)

    # -------------------------------------------------
    # Trajectory objects
    # -------------------------------------------------

    # Complete trajectory, shown progressively
    trail, = ax.plot([], [], color=trail_color, linewidth=trail_width, zorder=4, transform=ccrs.PlateCarree(),)

    # Current position
    marker = ax.scatter([], [], s=marker_size, c="red", edgecolors="white", linewidths=1.5, zorder=5, transform=ccrs.PlateCarree(),)

    # Starting point
    start_idx = -1 if backwards else 0
    start_label = "Start (reverse)" if backwards else "Start"
    ax.scatter(trajectory_df["longitude"].iloc[start_idx], trajectory_df["latitude"].iloc[start_idx], marker="*", s=150, color="limegreen", edgecolors="black", label=start_label, zorder=5, transform=ccrs.PlateCarree(),)

    # -------------------------------------------------
    # Axis formatting
    # -------------------------------------------------

    ax.set_extent([west, east, south, north], crs=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")

    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    if title is None:
        title = f"HYSPLIT trajectory - {variable}"

    title_artist = ax.set_title(title)

    info_artist = ax.text(
        0.02,
        0.02,
        "",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        bbox=dict(
            facecolor="white",
            alpha=0.85,
            edgecolor="gray"
        )
    )

    # -------------------------------------------------
    # Animation update
    # -------------------------------------------------

    def update(frame):

        row = trajectory_df.iloc[frame]

        # Update ERA5 background
        current_field = era5_ds_subset[variable].interp({time_name: np.datetime64(row["datetime"])})

        mesh.set_array(current_field.values.ravel())

        # Update trajectory trail
        current_trajectory = trajectory_df.iloc[frame:] if backwards else trajectory_df.iloc[:frame + 1]
        trail.set_data(current_trajectory["longitude"], current_trajectory["latitude"])

        # Update current position
        marker.set_offsets([[row["longitude"], row["latitude"]]])

        # Update information
        timestamp = row["datetime"].strftime("%Y-%m-%d %H:%M")

        info = (
            f"Time: {timestamp}\n"
            f"Latitude: {row['latitude']:.2f}°\n"
            f"Longitude: {row['longitude']:.2f}°\n"
            f"{variable}: {row['era5_value']:.6f}"
        )

        if "height_agl" in trajectory_df.columns:
            info += f"\nAltitude: {row['height_agl']:.0f} m AGL"

        info_artist.set_text(info)
        title_artist.set_text(f"{title}\n{timestamp}")

        return mesh, trail, marker, info_artist, title_artist

    # -------------------------------------------------
    # Create animation
    # -------------------------------------------------

    animation = FuncAnimation(fig, update, frames=frame_indices, interval=interval, blit=False, repeat=True)

    # -------------------------------------------------
    # Save GIF
    # -------------------------------------------------

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        animation.save(output_path, writer=PillowWriter(fps=fps))
        print(f"Animation saved to: {output_path}")

    if show:
        plt.show()

    return fig, animation
