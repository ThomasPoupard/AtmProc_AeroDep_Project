import xarray as xr
import numpy as np

import zipfile
from pathlib import Path
from datetime import date, datetime, timedelta
import calendar

from src.utils import _to_date

LEVELS = ["0", "50", "100", "250", "500", "750", "1000", "2000", "3000", "5000"]

LOADED_DATASETS = []


def fetch_data(variables, levels, start_date, end_date, times, area, output_path: Path, force_reload=False):
    """
    Fetch air quality data from the Copernicus Atmosphere Data Store.

    Parameters
    ----------
    variables : list
        CAMS variables, e.g. ['particulate_matter_2.5um', 'pm10_sea_salt_dry'].
    levels : list
        Altitude levels among ["0", "50", "100", "250", "500", "750", "1000", "2000", "3000", "5000"].
    start_date : str
        Start date, e.g. '2024-12-29'.
    end_date : str
        End date, e.g. '2025-01-03'.
    times : list
        Hours, e.g. ['00:00', '06:00', '12:00', '18:00'].
    area : list
        Geographic area [North, West, South, East].
    output_path : Path
        Output ZIP file path.
    force_reload : bool
        Whether to download data again if the file exists.

    Returns
    -------
    Path
        Path to downloaded ZIP file.
    """

    output_path = Path(output_path)

    if output_path.exists() and not force_reload:
        return output_path

    import cdsapi

    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_date = _to_date(start_date)
    end_date = _to_date(end_date)

    if start_date > end_date:
        raise ValueError("start_date must be before or equal to end_date")

    client = cdsapi.Client()

    downloaded_files = []

    current_date = start_date

    while current_date <= end_date:

        year = current_date.year
        month = current_date.month

        last_day = min(end_date, date(year, month, calendar.monthrange(year, month)[1]))

        days = [f"{day:02d}" for day in range(current_date.day, last_day.day + 1)]

        # One request per altitude level
        for level in levels:

            request = {
                "type": ["interim_reanalysis"],
                "model": ["ensemble"],
                "variable": variables,
                "level": [level],
                "year": [str(year)],
                "month": [f"{month:02d}"],
                "day": days,
                "time": times,
                "area": area,
                "data_format": "netcdf",
                "download_format": "zip",
            }

            chunk_file = output_path.parent / f"{output_path.stem}_{year}_{month:02d}_{level}.zip"

            if chunk_file.exists() and not force_reload:
                print(f"Using existing file: {chunk_file}")

            else:
                print(f"Downloading CAMS: {year}-{month:02d}, level={level}")
                client.retrieve("cams-europe-air-quality-reanalyses", request, chunk_file)

            downloaded_files.append((chunk_file, level))

        current_date = last_day + timedelta(days=1)

    # Combine all monthly/level ZIP files into one ZIP
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as output_zip:
        for chunk_file, level in downloaded_files:
            with zipfile.ZipFile(chunk_file, "r") as input_zip:
                for filename in input_zip.namelist():
                    if filename.lower().endswith(".nc"):
                        output_zip.writestr(f"{chunk_file.stem}/{filename}", input_zip.read(filename))

    return output_path

def open_cams_zip(zip_path: Path):
    """Extract and combine CAMS ZIP files by time and altitude."""

    extract_dir = zip_path.parent / f"{zip_path.stem}_extracted"

    if not extract_dir.exists() or not list(extract_dir.rglob("*.nc")):
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_dir)

    nc_files = list(extract_dir.rglob("*.nc"))

    if not nc_files:
        raise FileNotFoundError(f"No NetCDF files found in {extract_dir}")

    # Group files by altitude, extracted from their parent folder
    files_by_level = {}

    for nc_file in nc_files:

        # Folder name: cams_2024_12_50
        level = float(nc_file.parent.name.split("_")[-1])

        files_by_level.setdefault(level, []).append(nc_file)

    level_datasets = []

    for level, files in sorted(files_by_level.items()):
        
        ds = xr.open_mfdataset(
            files,
            combine="by_coords",
            compat="no_conflicts",
            preprocess=lambda ds: ds.sortby("lon").sortby("lat")
        )

        # Add the missing altitude dimension
        ds = ds.expand_dims(level=[level])

        level_datasets.append(ds)

    # Normalize spatial coordinates to avoid floating-point mismatches
    normalized_datasets = []

    for ds in level_datasets:
        ds = ds.assign_coords(lon=np.round(ds.lon.values, 6), lat=np.round(ds.lat.values, 6))
        ds = ds.sortby("lon").sortby("lat")
        normalized_datasets.append(ds)

    # Combine altitude levels
    cams_ds = xr.concat(
        normalized_datasets,
        dim="level",
        data_vars="all",
        coords="minimal",
        compat="no_conflicts",
        join="exact"
    )

    cams_ds = cams_ds.sortby("level")

    LOADED_DATASETS.append(cams_ds)

    return cams_ds

def sample_cams(cams_ds, variable, lat, lon, alt, time):
    """
    Sample a CAMS variable at a given spatial position, altitude, and time.

    Spatial interpolation: Bilinear interpolation between the four
    surrounding grid cells.

    Altitude interpolation: Linear interpolation between the two
    surrounding levels.

    Temporal interpolation: Linear interpolation between the two
    surrounding time steps.

    Parameters
    ----------
    cams_ds : xarray.Dataset
        CAMS dataset.
    variable : str
        Variable to sample, e.g. 'particulate_matter_2.5um' or 'pm10_sea_salt_dry'.
    lat : float
        Latitude in degrees.
    lon : float
        Longitude in degrees.
    alt : float
        Altitude in meters.
    time : str or datetime-like
        Requested timestamp.

    Returns
    -------
    float
        Interpolated variable value.
    """

    # Convert requested time
    if isinstance(time, str):
        time = datetime.fromisoformat(time)
    time = np.datetime64(time, "ns")

    # Check coordinate names
    lat_name = "lat" # N -> S
    lon_name = "lon" # W -> E
    alt_name = "level"
    time_name = "time"

    # Check variable
    if variable not in cams_ds:
        raise KeyError(f"Variable '{variable}' not found in dataset.")

    # Check spatial boundaries
    lats = cams_ds[lat_name].values
    lons = cams_ds[lon_name].values
    alts = cams_ds[alt_name].values
    times = cams_ds[time_name].values.astype("datetime64[ns]")

    if lat < lats.min() or lat > lats.max():
        raise ValueError("Latitude outside dataset boundaries.")

    if lon < lons.min() or lon > lons.max():
        raise ValueError("Longitude outside dataset boundaries.")

    if alt < alts.min() or alt > alts.max():
        raise ValueError("Altitude outside dataset boundaries.")

    if time < times.min() or time > times.max():
        raise ValueError("Time outside dataset boundaries.")

    # Find surrounding latitude indices
    lat_idx = np.argsort(np.abs(lats - lat))[:2]
    lat_idx = np.sort(lat_idx)

    # Find surrounding longitude indices
    lon_idx = np.argsort(np.abs(lons - lon))[:2]
    lon_idx = np.sort(lon_idx)

    # Get surrounding coordinate values
    lat1, lat2 = lats[lat_idx]
    lon1, lon2 = lons[lon_idx]

    # Check that coordinates bracket the requested point
    if not (lat1 <= lat <= lat2 or lat2 <= lat <= lat1):
        raise ValueError("Could not find surrounding latitude cells.")

    if not (lon1 <= lon <= lon2 or lon2 <= lon <= lon1):
        raise ValueError("Could not find surrounding longitude cells.")

    # Select the four surrounding cells
    subset = cams_ds[variable].isel({lat_name: lat_idx, lon_name: lon_idx})

    # Bilinear spatial interpolation
    spatial = subset.interp({lat_name: lat, lon_name: lon})

    # Linear altitude interpolation
    vertical = spatial.interp({alt_name: alt}, method="linear")

    # Linear temporal interpolation
    result = vertical.interp({time_name: time}, method="linear")

    return float(result.values)

def release_loaded_datasets():
    """Release all loaded xarray datasets file handles"""
    for ds in LOADED_DATASETS:
        ds.close()
    LOADED_DATASETS.clear()