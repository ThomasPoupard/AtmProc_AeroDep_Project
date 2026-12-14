import pandas as pd
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt

def load_dataframe(file_path: Path, header):
    """
    Load and preprocess a CHOPIN excel datasheet into a pandas dataframe.

    Parameters
    ----------
    file_path : Path
        Path to the excel file.
    header : int
        Row (0-indexed) to use for the column labels.

    Returns
    -------
    df : pandas.Dataframe
        Preprocessed dataframe.
    """

    df = pd.read_excel(file_path, sheet_name='Sheet1', header=header)

    df['Date'] = pd.to_datetime(df['Date']).dt.round('s')
    df['numflag'] = df['numflag'].round(3)
    df.replace(9999.999, np.nan, inplace=True) # replace 9999.999 by NaN

    # Recalculate Nctotal et Nacc (min_count=1 : emtpy line -> NaN rather than 0)
    # Nctotal -> total number of particles between 10 and 800nm.
    # Nacc -> total number of particles between 99nm (column 29) and 800nm (accumulation mode)
    df.rename(columns={'Nctotal (ambient, noCorrected)': 'Nctotal', 'Nacc (ambient, noCorrected)': 'Nacc'}, inplace=True)
    size_distributions = np.array([float(c) for c in df.columns[9:49]])
    avg_log_consec = np.mean(np.diff(np.log10(size_distributions)))

    df['Nctotal'] = df.iloc[:, 9:49].sum(axis=1, min_count=1) * avg_log_consec
    df['Nacc'] = df.iloc[:, 29:49].sum(axis=1, min_count=1) * avg_log_consec

    # Remove flag EBAS 664 = invalid (Instrument flow(s) too far off target value) (https://ebas-submit.nilu.no/list_of_data_flags)
    cols = list(df.columns[9:49]) + ['Nctotal', 'Nacc']
    invalid_mask = np.isclose(df['numflag'], 0.664)
    df.loc[invalid_mask, cols] = np.nan

    empty_mask = df[cols].isna().all(axis=1)
    print(f"{file_path.stem}: {invalid_mask.sum()} lines removed (flag 664), {empty_mask.sum()} lines without spectrum ({empty_mask.mean() * 100:.1f} %)")

    return df

def plot_daily_missing(dfs: dict):
    """
    Plot the daily percentage of missing values per dataframe.

    Parameters
    ----------
    dfs : dict[str : pandas.Dataframe]
        Dictionary of display names associated with their dataframe.
    """

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    for ax, (name, df) in zip(axes, dfs.items()):
        missing = df.iloc[:, 9:49].isna().all(axis=1) # True -> no exploitable spectrum
        frac_per_day = missing.groupby(df['Date'].dt.floor('D')).mean() * 100
        ax.bar(frac_per_day.index, frac_per_day.values, width=1.0)
        ax.set_ylabel('% missing per day')
        ax.set_title(name)

    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    plt.show()

def plot_aggregated_sizes_timeseries(dfs: dict):
    """
    Plot the timeseries of 'Nctotal' and 'Nacc' per dataframe.

    Parameters
    ----------
    dfs : dict[str : pandas.Dataframe]
        Dictionary of display names associated with their dataframe.
    """

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for ax, col in zip(axes, ['Nctotal', 'Nacc']):
        for name, df in dfs.items():
            serie = df.set_index('Date')[col].resample('1h').mean()
            ax.plot(serie.index, serie.values, label=name, linewidth=0.8)
        ax.set_ylabel(col.split(' (')[0])
        ax.legend()

    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    plt.show()

def plot_size_timeseries(dfs: dict, diam_target):
    """
    Plot the timeseries of the closest size available to a target diameter per dataframe.

    Parameters
    ----------
    dfs : dict[str : pandas.Dataframe]
        Dictionary of display names associated with their dataframe.
    diam_target: float
        Target diameter to plot [nm]
    """

    diams = np.array([float(c) for c in list(dfs.values())[0].columns[9:49]])
    idx = np.argmin(np.abs(diams - diam_target))
    print(f"Used column : {diams[idx]:.1f} nm")

    fig, ax = plt.subplots(figsize=(12, 4))
    for name, df in dfs.items():
        col = df.columns[9 + idx] # same position in both files
        serie = df.set_index('Date')[col].resample('1h').mean()
        ax.plot(serie.index, serie.values, label=name, linewidth=0.8)

    ax.set_ylabel(f'dN/dlogDp at {diams[idx]:.0f} nm')
    ax.set_xlabel('Date')
    ax.legend()
    plt.tight_layout()
    plt.show()

def print_data_availability(dfs: dict, threshold):
    """
    Print diagnostics on the data availability per dataframe.

    Parameters
    ----------
    dfs : dict[str : pandas.Dataframe]
        Dictionary of display names associated with their dataframe.
    threshold: float
        Minimum coverage percentage to count a day in (e.g. 50 to require half the day) [%]
    """

    for name, df in dfs.items():
        exploitable_mask = df.iloc[:, 9:49].notna().any(axis=1) # True -> exploitable spectrum
        n = df.loc[exploitable_mask, 'Date'].dt.floor('D').value_counts().sort_index()
        tab = pd.DataFrame({'n_measurements': n, 'coverage_%': (n / 288 * 100).round(1)}) # 24H * 60min / 5min = 288
        tab.index.name = 'day'
        tab = tab[tab['coverage_%'] > threshold]

        # Grouping of consecutive days into periodes
        j = pd.Series(tab.index)
        bloc = (j.diff() != pd.Timedelta(days=1)).cumsum()
        periodes = j.groupby(bloc).agg(start='min', end='max')
        periodes['n_days'] = (periodes['end'] - periodes['start']).dt.days + 1

        print(f"{name}: {len(tab)} days with available data")
        print(periodes.to_string(index=False) + "\n")