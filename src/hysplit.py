import pandas as pd
from pathlib import Path
from datetime import timedelta

from src.cams import LEVELS

# Mt. Helmos HAC^2 station coordinates: 37° 59′ 02.4″ N, 22° 11′ 48.8″ E

def parse_hysplit(file_path: Path, duration=None):
    """
    Parse a HYSPLIT trajectory endpoint file.

    Parameters
    ----------
    file_path : Path 
        Path to the HYSPLIT trajectory output file.
    duration : int or float
        Requested duration of the trajectory [h].
        Default is maximum duration from the HYSPLIT file.

    Returns
    -------
    metadata : dict
        File and trajectory metadata.
    df : pandas.DataFrame
        Trajectory endpoint data.
    """

    with open(file_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    i = 0

    # -------------------------------------------------
    # Record 1: Number of meteorological grids
    # -------------------------------------------------
    record = lines[i].split()
    i += 1

    n_grids = int(record[0])

    # -------------------------------------------------
    # Record 2: Meteorological grid information
    # -------------------------------------------------
    met_grids = []

    for _ in range(n_grids):
        record = lines[i].split()
        i += 1

        met_grids.append({
            "model": record[0],
            "year": int(record[1]),
            "month": int(record[2]),
            "day": int(record[3]),
            "hour": int(record[4]),
            "forecast_hour": int(record[5])
        })

    # -------------------------------------------------
    # Record 3: Trajectory information
    # -------------------------------------------------
    record = lines[i].split()
    i += 1

    n_trajectories = int(record[0])
    direction = record[1]
    vertical_motion = record[2]

    # -------------------------------------------------
    # Record 4: Starting locations
    # -------------------------------------------------
    starting_locations = []

    for _ in range(n_trajectories):
        record = lines[i].split()
        i += 1

        starting_locations.append({
            "year": int(record[0]),
            "month": int(record[1]),
            "day": int(record[2]),
            "hour": int(record[3]),
            "latitude": float(record[4]),
            "longitude": float(record[5]),
            "height_agl": float(record[6])
        })

    # -------------------------------------------------
    # Record 5: Diagnostic variables
    # -------------------------------------------------
    record = lines[i].split()
    i += 1

    n_variables = int(record[0])
    variables = record[1:]

    if len(variables) != n_variables:
        raise ValueError(f"Expected {n_variables} diagnostic variables, found {len(variables)}")

    # -------------------------------------------------
    # Record 6: Trajectory endpoints
    # -------------------------------------------------
    columns = [
        "trajectory",
        "met_grid",
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "forecast_hour",
        "age_hours",
        "latitude",
        "longitude",
        "height_agl"
    ] + variables

    data = []

    for line_number, line in enumerate(lines[i:], start=i + 1):

        record = line.split()

        if len(record) != len(columns):
            raise ValueError(f"Incorrect number of columns at line {line_number}: expected {len(columns)}, found {len(record)}")

        data.append(record)

    # -------------------------------------------------
    # Create DataFrame
    # -------------------------------------------------
    df = pd.DataFrame(data, columns=columns)

    # Convert all columns to numeric values
    df = df.apply(pd.to_numeric)

    # -------------------------------------------------
    # Create datetime column
    # -------------------------------------------------
    df["datetime"] = pd.to_datetime({
        "year": df["year"] + 2000,
        "month": df["month"],
        "day": df["day"],
        "hour": df["hour"],
        "minute": df["minute"]
    })

    # Reorder columns
    df = df[
        ["trajectory", "met_grid", "datetime",
         "forecast_hour", "age_hours",
         "latitude", "longitude", "height_agl"]
        + variables
    ]

    # Keep only specified duration
    if duration: # if duration not None
        df = df[df["age_hours"] >= -duration] # age_hours grows in the negatives, thus the minus sign

    metadata = {
        "number_of_grids": n_grids,
        "meteorological_grids": met_grids,
        "number_of_trajectories": n_trajectories,
        "direction": direction,
        "vertical_motion": vertical_motion,
        "starting_locations": starting_locations,
        "diagnostic_variables": variables
    }

    return metadata, df

def get_extent_from_trajectory(trajectory_df, coord_padding=1, time_padding=1):
    """
    Get the padded spatial and temporal extent of a HYSPLIT trajectory

    Parameters
    ----------
    trajectory_df : pandas.DataFrame
        HYSPLIT trajectory dataframe returned by parse_hysplit().
        Must contain datetime, latitude and longitude columns.

    coord_padding : int or float
        Spatial padding on the coordinates in [° lat/lon].

    time_padding : int or float
        Temporal padding in [days].

    Returns
    -------
    start_date : datetime
        Padded start date of the trajectory.
    end_date : datetime
        Padded end date of the trajectory.
    area : list
        Padded geographic extent of the trajectory [North, West, South, East].
    levels : levels
        Altitude levels of the trajectory.
    """
    
    N_lat = trajectory_df["latitude"].max() + coord_padding
    W_lon = trajectory_df["longitude"].min() - coord_padding
    S_lat = trajectory_df["latitude"].min() - coord_padding
    E_lon = trajectory_df["longitude"].max() + coord_padding
    area = [N_lat, W_lon, S_lat, E_lon]

    start_date = trajectory_df["datetime"].min() - timedelta(days=time_padding)
    end_date = trajectory_df["datetime"].max() + timedelta(days=time_padding)

    min_alt = trajectory_df["height_agl"].min()
    max_alt = trajectory_df["height_agl"].max()
    min_level = max([int(level) for level in LEVELS if int(level) <= min_alt])
    max_level = min([int(level) for level in LEVELS if int(level) >= max_alt])
    levels = [level for level in LEVELS if min_level <= int(level) <= max_level]

    return start_date, end_date, area, levels