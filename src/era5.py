import xarray as xr
import numpy as np

import zipfile
from pathlib import Path
from datetime import date, datetime, timedelta
import calendar

from src.utils import _to_date

LOADED_DATASETS = []

def fetch_data(variables, start_date, end_date, times, area, output_path: Path, force_reload=False):
    """
    Fetch ERA5 data from the Copernicus Climate Data Store.

    Parameters
    ----------
    variables : list
        ERA5 variables, e.g. ['2m_temperature', 'total_precipitation'].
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

    # Split the requested period into monthly requests
    current_date = start_date
    downloaded_files = []

    while current_date <= end_date:

        year = current_date.year
        month = current_date.month

        # Determine the last requested day in this month
        last_day = min(end_date, date(year, month, calendar.monthrange(year, month)[1]))

        days = [f"{day:02d}" for day in range(current_date.day, last_day.day + 1)]

        request = {
            "product_type": ["reanalysis"],
            "variable": variables,
            "year": [str(year)],
            "month": [f"{month:02d}"],
            "day": days,
            "time": times,
            "area": area,
            "data_format": "netcdf",
            "download_format": "zip",
        }

        # Temporary file for each monthly request
        monthly_file = output_path.parent / f"{output_path.stem}_{year}_{month:02d}.zip"

        if monthly_file.exists() and not force_reload:
            print(f"Using existing file: {monthly_file}")
        else:
            print(f"Downloading ERA5: {year}-{month:02d}")
            client.retrieve("reanalysis-era5-single-levels", request, monthly_file)

        downloaded_files.append(monthly_file)

        current_date = last_day + timedelta(days=1)

    # If only one month was requested, use its ZIP directly
    if len(downloaded_files) == 1:
        monthly_file = downloaded_files[0]
        if monthly_file != output_path:
            monthly_file.replace(output_path)
    else:
        # Combine monthly ZIP files into a single ZIP
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as output_zip:
            for monthly_file in downloaded_files:
                with zipfile.ZipFile(monthly_file, "r") as input_zip:
                    for filename in input_zip.namelist():
                        output_zip.writestr(f"{monthly_file.stem}/{filename}", input_zip.read(filename))

    return output_path

def open_era5_zip(zip_path: Path):
    """Extract if necessary and open a CDS ZIP download."""

    extract_dir = zip_path.parent / f"{zip_path.stem}_extracted"

    if not extract_dir.exists() or not list(extract_dir.rglob("*.nc")):
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_dir)

    nc_files = list(extract_dir.rglob("*.nc"))

    if not nc_files:
        raise FileNotFoundError(f"No NetCDF files found in {extract_dir}")

    era5_ds = xr.open_mfdataset(nc_files, combine="by_coords", compat="no_conflicts")
    LOADED_DATASETS.append(era5_ds)

    return era5_ds

def sample_era5(era5_ds, variable, lat, lon, time):
    """
    Sample an ERA5 variable at a given spatial position and time.

    Spatial interpolation: Bilinear interpolation between the four
    surrounding grid cells.

    Temporal interpolation: Linear interpolation between the two
    surrounding time steps.

    Parameters
    ----------
    era5_ds : xarray.Dataset
        ERA5 dataset.
    variable : str
        Variable to sample, e.g. 't2m' or 'tp'.
    lat : float
        Latitude in degrees.
    lon : float
        Longitude in degrees.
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
    lat_name = "latitude" # N -> S
    lon_name = "longitude" # W -> E
    time_name = "valid_time"

    # Check variable
    if variable not in era5_ds:
        raise KeyError(f"Variable '{variable}' not found in dataset.")

    # Check spatial boundaries
    lats = era5_ds[lat_name].values
    lons = era5_ds[lon_name].values
    times = era5_ds[time_name].values.astype("datetime64[ns]")

    if lat < lats.min() or lat > lats.max():
        raise ValueError("Latitude outside dataset boundaries.")

    if lon < lons.min() or lon > lons.max():
        raise ValueError("Longitude outside dataset boundaries.")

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
    subset = era5_ds[variable].isel({lat_name: lat_idx, lon_name: lon_idx})

    # Bilinear spatial interpolation
    spatial = subset.interp({lat_name: lat, lon_name: lon})

    # Linear temporal interpolation
    result = spatial.interp({time_name: time}, method="linear")

    return float(result.values)

def release_loaded_datasets():
    """Release all loaded xarray datasets file handles"""
    for ds in LOADED_DATASETS:
        ds.close()
    LOADED_DATASETS.clear()