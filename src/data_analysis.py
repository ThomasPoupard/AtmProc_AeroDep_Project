"""
Trajectory / CHOPIN / ERA5 analysis helpers.

data   : list of (traj_df, era5_ds, date_str) tuples (one per HYSPLIT back-trajectory)
points : long table of trajectory points with ERA5 precipitation (from add_precip_to_data)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.transforms import blended_transform_factory

from src.era5 import sample_era5

SIZE_SLICE = slice(9, 49)          # positional columns holding the size bins (CHOPIN layout)
DNDLOGDP = 'dN/dlogDp [cm$^{-3}$]'


# =============================================================================
# Small shared helpers
# =============================================================================
def _exploitable(df):
    """True for rows with at least one non-NaN size bin."""
    return df.iloc[:, SIZE_SLICE].notna().any(axis=1)


def _size_cols(df):
    """Columns whose name is a number (size bins: 10 ... 800 nm)."""
    return [c for c in df.columns
            if isinstance(c, (int, float, np.number)) and not isinstance(c, bool)]


def _plottable(vals, logy=True):
    """True for spectra (rows) with at least one finite value (> 0 if log y)."""
    ok = np.isfinite(vals)
    if logy:
        ok &= vals > 0
    return ok.any(axis=1)


def _finish(fig, save_path=None, show=True, verbose=False):
    """Save (optional), then show or close the figure."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        if verbose:
            print(f"Figure saved to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _size_axes(ax, logy=True, ylabel=DNDLOGDP, xlabel=True):
    ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    if xlabel:
        ax.set_xlabel('Diameter [nm]')
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, which='both', lw=0.3, alpha=0.5)


def _lines(ax, dp, spectra, values=None, norm=None, cmap=None, color=None,
           lw=1.0, alpha=0.85, zorder=2):
    """Add one line per spectrum; colored by `values` (with norm/cmap) or a fixed color."""
    lc = LineCollection([np.column_stack([dp, v]) for v in spectra],
                        linewidths=lw, alpha=alpha, zorder=zorder)
    if values is not None:
        lc.set_cmap(cmap)
        lc.set_norm(norm)
        lc.set_array(np.asarray(values))
    else:
        lc.set_color(color)
    ax.add_collection(lc)
    return lc


# =============================================================================
# Trajectory times and data availability
# =============================================================================
def traj_time(traj_df, which='last', time_col='datetime'):
    """
    Reference time of a HYSPLIT trajectory.
    which = 'last' (last row = origin for back-trajectories) or 'arrival' (age 0).
    """
    if which == 'last':
        return pd.Timestamp(traj_df[time_col].iloc[-1])
    if which == 'arrival':
        return pd.Timestamp(traj_df.loc[traj_df['age_hours'].abs().idxmin(), time_col])
    raise ValueError("which must be 'last' or 'arrival'")


def get_traj_times(data, which='last'):
    """Reference times of all trajectories in data."""
    return [traj_time(traj_df, which=which) for traj_df, _, _ in data]


def plot_daily_missing_with_traj(dfs: dict, traj_times, color='red', label='trajectory',
                                 time_labels=True, label_fontsize=7, label_rotation=45,
                                 hspace=0.45, save_path=None, show=True):
    """
    Daily % of missing CHOPIN spectra per dataframe, with vertical lines at the
    trajectory times; optional 'DD.MM.YY HH:MM' labels below the top panel.

    dfs : {display name: CHOPIN dataframe}
    """
    fig, axes = plt.subplots(len(dfs), 1, figsize=(12, 3 * len(dfs) + 1),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]

    for ax, (name, df) in zip(axes, dfs.items()):
        day = pd.to_datetime(df['Date']).dt.floor('D')
        frac = (~_exploitable(df)).groupby(day).mean() * 100
        ax.bar(frac.index, frac.values, width=1.0)
        for t in traj_times:
            ax.axvline(t, color=color, lw=0.8, alpha=0.7)
        ax.set_ylabel('% missing per day')
        ax.set_title(name)

    if time_labels:
        top = axes[0]
        trans = blended_transform_factory(top.transData, top.transAxes)
        for t in map(pd.Timestamp, traj_times):
            top.text(mdates.date2num(t), -0.03, t.strftime('%d.%m.%y\n%H:%M'), transform=trans,
                     ha='right', va='top', rotation=label_rotation, rotation_mode='anchor',
                     color=color, fontsize=label_fontsize, clip_on=False)

    axes[-1].plot([], [], color=color, label=label)
    axes[-1].legend()
    axes[-1].set_xlabel('Date')
    fig.tight_layout()
    if time_labels:
        fig.subplots_adjust(hspace=hspace)
    _finish(fig, save_path, show, verbose=True)


def traj_data_availability(data, dfs: dict, window_h=1, which='arrival', step_min=5,
                           offset_days=0, verbose=True):
    """
    Count exploitable CHOPIN spectra within +/- window_h of each trajectory time.

    Returns one row per trajectory: traj, date_str, time, <name>_n, <name>_cov_%,
    all_present.
    """
    window = pd.Timedelta(hours=window_h)
    n_expected = int(2 * window_h * 60 / step_min) + 1

    # sorted times of exploitable rows, once per dataset
    exp_times = {}
    for name, df in dfs.items():
        ok = _exploitable(df).to_numpy()
        exp_times[name] = np.sort(pd.to_datetime(df['Date'])[ok].to_numpy())
        if verbose:
            print(f"{name}: {ok.sum()} exploitable / {len(df)} rows")

    rows = []
    for i, (traj_df, _, date_str) in enumerate(data, start=1):
        t0 = traj_time(traj_df, which=which) + pd.Timedelta(days=offset_days)
        lo, hi = np.datetime64(t0 - window), np.datetime64(t0 + window)
        row = {'traj': i, 'date_str': date_str, 'time': t0}
        for name, t in exp_times.items():
            n = int(np.searchsorted(t, hi, 'right') - np.searchsorted(t, lo, 'left'))
            row[f'{name}_n'] = n
            row[f'{name}_cov_%'] = round(n / n_expected * 100, 1)
        rows.append(row)

    out = pd.DataFrame(rows)
    out['all_present'] = (out[[f'{n}_n' for n in dfs]] > 0).all(axis=1)
    return out


def lev1_lines_around_traj(data, df, window_h=1, which='arrival', offset_days=0,
                           only_exploitable=False):
    """
    Rows of df within +/- window_h of each trajectory time, as one long table:
    traj, traj_folder, traj_time, dt_min (offset from traj_time) + all df columns.
    """
    window = pd.Timedelta(hours=window_h)
    if only_exploitable:
        df = df[_exploitable(df)]
    dates = pd.to_datetime(df['Date'])

    chunks = []
    for i, (traj_df, _, date_str) in enumerate(data, start=1):
        t0 = traj_time(traj_df, which=which) + pd.Timedelta(days=offset_days)
        in_win = (dates >= t0 - window) & (dates <= t0 + window)
        sel = df[in_win].copy()
        sel.insert(0, 'dt_min', (dates[in_win] - t0).dt.total_seconds() / 60)
        sel.insert(0, 'traj_time', t0)
        sel.insert(0, 'traj_folder', date_str)
        sel.insert(0, 'traj', i)
        chunks.append(sel)
    return pd.concat(chunks, ignore_index=True)


# =============================================================================
# ERA5 precipitation along trajectories
# =============================================================================
def add_precip_along_trajectory(traj_df, era5_ds, variable='tp'):
    """
    Sample ERA5 precipitation at each trajectory point (in place):
    adds 'tp_mm' and 'tp_cum_mm' (cumulative, row order). ERA5 'tp' is m/h, so with
    hourly points the sum is the total along the path. Returns the total [mm].
    """
    values = [sample_era5(era5_ds=era5_ds, variable=variable,
                          lat=r.latitude, lon=r.longitude, time=r.datetime)
              for r in traj_df.itertuples()]
    traj_df['tp_mm'] = np.asarray(values, dtype=float) * 1e3
    traj_df['tp_cum_mm'] = traj_df['tp_mm'].cumsum()
    return float(traj_df['tp_mm'].sum())


def add_precip_to_data(data, variable='tp', verbose=True):
    """
    add_precip_along_trajectory for every trajectory in data (in place).

    Returns
    -------
    summary : one row per trajectory (traj, date_str, arrival, tp_total_mm)
    points  : all points, long format (traj, date_str, datetime, age_hours,
              latitude, longitude, height_agl, tp_mm, tp_cum_mm)
    """
    keep = ['datetime', 'age_hours', 'latitude', 'longitude', 'height_agl', 'tp_mm', 'tp_cum_mm']
    n, t_start = len(data), time.time()
    rows, tables = [], []

    for i, (traj_df, era5_ds, date_str) in enumerate(data, start=1):
        t_i = time.time()
        if verbose:
            print(f"[{i:>3}/{n}] {date_str} ({len(traj_df)} points) ...", end=' ', flush=True)
        total = add_precip_along_trajectory(traj_df, era5_ds, variable=variable)
        rows.append({'traj': i, 'date_str': date_str,
                     'arrival': traj_time(traj_df, which='arrival'),
                     'tp_total_mm': round(total, 3)})
        pts = traj_df[[c for c in keep if c in traj_df.columns]].copy()
        pts.insert(0, 'date_str', date_str)
        pts.insert(0, 'traj', i)
        tables.append(pts)
        if verbose:
            eta = (time.time() - t_start) / i * (n - i)
            print(f"{total:7.3f} mm  ({time.time() - t_i:.1f} s, ETA {eta:.0f} s)", flush=True)

    if verbose:
        print(f"Done: {n} trajectories in {time.time() - t_start:.1f} s")
    return pd.DataFrame(rows), pd.concat(tables, ignore_index=True)


def precip_windows(points, windows=((0, 6), (6, 12), (12, 24), (24, 72))):
    """
    ERA5 precipitation in disjoint slices before arrival; slice (a, b) uses hourly
    points with a <= |age_hours| < b. Returns traj, tp_0-6h, tp_6-12h, ...
    """
    age = points['age_hours'].abs()
    out = pd.DataFrame({'traj': np.sort(points['traj'].unique())})
    for a, b in windows:
        s = points[(age >= a) & (age < b)].groupby('traj')['tp_mm'].sum()
        out[f'tp_{a}-{b}h'] = out['traj'].map(s).fillna(0.0)
    return out


# =============================================================================
# Size distributions
# =============================================================================
def _midpoints(lev1_win, logy=True, max_offset_min=5):
    """Per trajectory, the plottable spectrum closest to dt = 0 (within max_offset_min)."""
    cols = _size_cols(lev1_win)
    sub = lev1_win[_plottable(lev1_win[cols].to_numpy(dtype=float), logy)].copy()
    sub['abs_dt'] = sub['dt_min'].abs()
    mid = sub.sort_values('abs_dt').groupby('traj').head(1)
    mid = mid[mid['abs_dt'] <= max_offset_min].sort_values('traj').reset_index(drop=True)
    n_drop = lev1_win['traj'].nunique() - len(mid)
    if n_drop:
        print(f"{n_drop} trajectories without a plottable spectrum within "
              f"±{max_offset_min} min of arrival")
    return mid, cols


def plot_size_dist_traj(lev1_win, traj, cmap='coolwarm', logy=True, ax=None,
                        ylabel=DNDLOGDP, save_path=None, show=True):
    """
    All size distributions of one trajectory window, colored by dt_min (colorbar).

    traj : trajectory number (int, 'traj') or folder name (str, 'traj_folder')
    ax   : draw into an existing axes (then the figure is neither shown nor closed)
    """
    key = 'traj_folder' if isinstance(traj, str) else 'traj'
    sub = lev1_win[lev1_win[key] == traj].sort_values('dt_min')
    if sub.empty:
        raise ValueError(f"No lines for {key} = {traj}")

    cols = _size_cols(sub)
    vals = sub[cols].to_numpy(dtype=float)
    keep = _plottable(vals, logy)
    if not keep.any():
        raise ValueError(f"No plottable spectra for {key} = {traj}")
    vals, dt = vals[keep], sub['dt_min'].to_numpy()[keep]

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(8, 5))
    fig = ax.figure

    vmax_t = lev1_win['dt_min'].abs().max()
    lc = _lines(ax, np.array(cols, dtype=float), vals, values=dt, cmap=cmap,
                norm=mcolors.Normalize(-vmax_t, vmax_t), alpha=0.8)
    _size_axes(ax, logy, ylabel)
    ax.autoscale()
    t0 = pd.Timestamp(sub['traj_time'].iloc[0])
    ax.set_title(f"Traj {sub['traj'].iloc[0]} – {sub['traj_folder'].iloc[0]} "
                 f"(arrival {t0:%d.%m.%y %H:%M}, n = {len(vals)})")
    fig.colorbar(lc, ax=ax, label='Time relative to arrival [min]')

    if created:
        _finish(fig, save_path, show)
    elif save_path is not None:                 # shared figure: save only, never close
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return ax


def _draw_dry_wet(ax, fig, dp, spectra, tp, wet_threshold, cmap, cb_label, colorbar=True):
    """Dry spectra in gray, wet ones coloured on a log scale.
    Returns (wet mask, wet LineCollection or None); adds a colorbar if colorbar=True."""
    wet = tp >= wet_threshold
    _lines(ax, dp, spectra[~wet], color='0.6', lw=1, alpha=0.8, zorder=2)
    ax.plot([], [], color='0.6', lw=1.5, label=f'dry (< {wet_threshold} mm), n={(~wet).sum()}')
    lc = None
    if wet.any():
        norm = mcolors.LogNorm(wet_threshold, max(tp[wet].max(), wet_threshold * 10))
        lc = _lines(ax, dp, spectra[wet], values=tp[wet], norm=norm, cmap=cmap,
                    lw=1.5, alpha=1, zorder=3)
        if colorbar:
            fig.colorbar(lc, ax=ax, extend='min', pad=0.02, label=cb_label)
    return wet, lc


def _label_curves(ax, dp, items, logy=True, anchor_dp=200, anchor_range=2.5,
                  min_gap=0.07, min_sep=0.05, fontsize=8):
    """
    Label curves in a column right of the axes, spread to avoid overlaps, with a
    leader line (curve colour) from an attach point near anchor_dp to the label's
    left edge. items : list of (spectrum, text, color). Call after y limits are final.
    Returns the list of annotations.
    """
    if not items:
        return []
    fwd = np.log10 if logy else (lambda y: y)
    inv = (lambda y: 10 ** y) if logy else (lambda y: y)
    lo, hi = fwd(np.array(ax.get_ylim()))
    xlo, xhi = np.log10(ax.get_xlim())
    norm_xy = lambda x, y: ((np.log10(x) - xlo) / (xhi - xlo), (fwd(y) - lo) / (hi - lo))

    # attach points: nearest valid bin to anchor_dp keeping min_sep from the others
    chosen = []
    for v, txt, col in items:
        ok = np.flatnonzero(np.isfinite(v) & ((v > 0) if logy else True) &
                            (dp >= anchor_dp / anchor_range) & (dp <= anchor_dp * anchor_range))
        if ok.size == 0:
            continue
        ok = ok[np.argsort(np.abs(np.log(dp[ok] / anchor_dp)))]
        best, best_d = ok[0], -1
        for j in ok:
            p = norm_xy(dp[j], v[j])
            d = min((np.hypot(*np.subtract(p, norm_xy(x, y))) for x, y, _, _ in chosen),
                    default=np.inf)
            if d >= min_sep:
                best = j
                break
            if d > best_d:
                best, best_d = j, d
        chosen.append((dp[best], v[best], txt, col))
    if not chosen:
        return []

    # label heights: sorted, pushed apart by min_gap, kept inside the axes
    gap = min_gap * (hi - lo)
    order = np.argsort([fwd(y) for _, y, _, _ in chosen])
    ys = [fwd(chosen[o][1]) for o in order]
    for m in range(1, len(ys)):
        ys[m] = max(ys[m], ys[m - 1] + gap)
    shift = max(0, ys[-1] - (hi - gap / 2))

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    annotations = []
    for o, y_lab in zip(order, ys):
        x, y, txt, col = chosen[o]
        annotations.append(ax.annotate(
            txt, xy=(x, y), xytext=(1.03, inv(y_lab - shift)), textcoords=trans,
            ha='left', va='center', fontsize=fontsize, color=col, fontweight='bold',
            annotation_clip=False, zorder=4,
            arrowprops=dict(arrowstyle='-', color=col, lw=0.7, alpha=0.8,
                            relpos=(0, 0.5), shrinkA=2, shrinkB=0)))
        ax.plot(x, y, 'o', ms=3, color=col, zorder=4)
    return annotations


def plot_size_dist_midpoints(lev1_win, precip, wet_threshold=0.1, max_offset_min=5,
                             cmap='viridis_r', bins=None, colors=None, labels=None,
                             logy=True, ylabel=DNDLOGDP, label_trajs=True, map_nums=None,
                             label_kw=None, figsize=(10, 5.5), save_path=None, show=True):
    """
    One size distribution per trajectory (spectrum closest to arrival), coloured by
    total ERA5 precipitation along the trajectory (precip: summary from add_precip_to_data).

    Continuous (bins=None): dry (< wet_threshold) gray, wet on a log colorbar.
    Categorical: bins = edges in mm, e.g. [0, 0.1, 2, 5, 10, np.inf] (left-closed);
                 optional colors / labels, one per category.
    label_trajs : label each curve '#n · X mm' right of the plot, in the curve colour
                  (the colorbar is then placed right of the labels)
    map_nums    : table from the map (traj_folder, traj_num) -> use map numbers;
                  otherwise the 'traj' index is used
    label_kw    : options for the labels (anchor_dp, anchor_range, min_gap, min_sep, fontsize)
    Returns the midpoint table (+ tp_total_mm, + precip_cat in categorical mode).
    """
    mid, cols = _midpoints(lev1_win, logy, max_offset_min)
    mid = mid.merge(precip[['traj', 'tp_total_mm']], on='traj', how='left')
    if map_nums is not None:
        mid = mid.merge(map_nums, on='traj_folder', how='left')
    dp = np.array(cols, dtype=float)
    spectra = mid[cols].to_numpy(dtype=float)
    tp = mid['tp_total_mm'].to_numpy()
    row_color = np.full(len(mid), None, dtype=object)
    cb_label = 'Total ERA5 precipitation along trajectory [mm]'
    lc = None

    fig, ax = plt.subplots(figsize=figsize)

    if bins is not None:
        n_cat = len(bins) - 1
        if labels is None:
            fmt = lambda x: '∞' if np.isinf(x) else f'{x:g}'
            labels = [f'{fmt(a)}–{fmt(b)} mm' for a, b in zip(bins[:-1], bins[1:])]
        if colors is None:
            colors = plt.get_cmap(cmap)(np.linspace(0.1, 0.95, n_cat))
        if len(labels) != n_cat or len(colors) != n_cat:
            raise ValueError(f"{n_cat} categories: need {n_cat} labels and {n_cat} colors")

        mid['precip_cat'] = pd.cut(mid['tp_total_mm'], bins=list(bins), labels=labels,
                                   right=False)
        for lab, col in zip(labels, colors):
            in_cat = (mid['precip_cat'] == lab).to_numpy()
            row_color[in_cat] = [mcolors.to_hex(col)] * in_cat.sum()
            _lines(ax, dp, spectra[in_cat], color=col, lw=1.3)
            ax.plot([], [], color=col, lw=2, label=f'{lab} (n={in_cat.sum()})')
        n_out = int(mid['precip_cat'].isna().sum())
        if n_out:
            print(f"{n_out} trajectories outside the bins (not plotted)")
        ax.legend(title='Total precip. along traj. (72 h)', loc='lower left', fontsize=8)
        subtitle = f'{len(mid) - n_out} trajectories'
    else:
        wet, lc = _draw_dry_wet(ax, fig, dp, spectra, tp, wet_threshold, cmap, cb_label,
                                colorbar=not label_trajs)
        row_color[~wet] = ['#999999'] * (~wet).sum()
        if lc is not None:
            row_color[wet] = [mcolors.to_hex(c) for c in lc.cmap(lc.norm(tp[wet]))]
        ax.legend(loc='lower left')
        subtitle = f'{len(mid)} trajectories, {wet.sum()} wet / {(~wet).sum()} dry'

    _size_axes(ax, logy, ylabel)
    ax.autoscale()
    ax.set_title(f'Size distribution at arrival ({subtitle})')

    if label_trajs:
        num_col = 'traj_num' if 'traj_num' in mid else 'traj'
        items = [(spectra[i], f"#{int(mid.at[i, num_col])} · {tp[i]:.1f} mm", row_color[i])
                 for i in range(len(mid)) if row_color[i] is not None]
        annotations = _label_curves(ax, dp, items, logy=logy, **(label_kw or {}))
        fig.tight_layout()
        fig.subplots_adjust(right=0.78)

        # colorbar just right of the label column
        if lc is not None:
            fig.canvas.draw()
            inv_fig = fig.transFigure.inverted()
            x_right = max(inv_fig.transform(a.get_window_extent().p1)[0] for a in annotations) \
                if annotations else ax.get_position().x1
            pos = ax.get_position()
            cax = fig.add_axes([x_right + 0.015, pos.y0, 0.018, pos.height])
            fig.colorbar(lc, cax=cax, extend='min', label=cb_label)

    _finish(fig, save_path, show)
    return mid


def plot_size_dist_midpoints_windows(lev1_win, points,
                                     windows=((0, 6), (6, 12), (12, 24), (24, 72)),
                                     wet_threshold=0.1, max_offset_min=5, cmap='viridis_r',
                                     logy=True, ylabel=DNDLOGDP, figsize=(14, 9),
                                     save_path=None, show=True):
    """
    One panel per time slice (a, b) before arrival: size distribution at arrival per
    trajectory, colored by ERA5 precipitation in that slice only. Dry in gray, wet on
    each panel's own log colorbar. Returns the midpoint table + tp_a-bh columns.
    """
    mid, cols = _midpoints(lev1_win, logy, max_offset_min)
    mid = mid.merge(precip_windows(points, windows), on='traj', how='left')
    dp = np.array(cols, dtype=float)
    spectra = mid[cols].to_numpy(dtype=float)

    n = len(windows)
    ncols = 2 if n > 1 else 1
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True,
                             squeeze=False)
    axes = axes.ravel()

    for k, (ax, (a, b)) in enumerate(zip(axes, windows)):
        wet = _draw_dry_wet(ax, fig, dp, spectra, mid[f'tp_{a}-{b}h'].to_numpy(),
                            wet_threshold, cmap, f'Precip. {a}–{b} h before arrival [mm]')
        ax.set_title(f'{a}–{b} h before arrival ({wet.sum()} wet / {(~wet).sum()} dry)',
                     fontsize=10)
        ax.legend(loc='lower left', fontsize=8)
        _size_axes(ax, logy,
                   ylabel=ylabel if k % ncols == 0 else None,
                   xlabel=k >= n - ncols)
        ax.autoscale()
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle('Size distribution at arrival vs. precipitation along trajectory '
                 f'({len(mid)} trajectories)')
    fig.tight_layout()
    _finish(fig, save_path, show)
    return mid


# =============================================================================
# Trajectory map
# =============================================================================
def _place_labels(ax, texts, origins, site_xy, traj_xy_list, obstacle_artists,
                  min_gap_px=6, step_px=10, n_rings=40, pad_px=3):
    """
    Greedy collision-free placement of text boxes (pixel coordinates): each box is
    moved around its trajectory origin until it touches no trajectory, box,
    connector or obstacle; a connector line is drawn from the origin.
    Returns the number of boxes that could not be placed without overlap.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    T = ax.transData

    def densify(d):                         # polyline -> points every ~2 px
        chunks = [a + np.linspace(0, 1, max(int(np.hypot(*(b - a)) / 2), 1),
                                  endpoint=False)[:, None] * (b - a)
                  for a, b in zip(d[:-1], d[1:])]
        return np.vstack(chunks + [d[-1:]])

    def overlaps(r, b):
        return r[0] < b[2] and r[2] > b[0] and r[1] < b[3] and r[3] > b[1]

    def hits(p, b):                         # points inside rectangle b
        return (p[:, 0] > b[0]) & (p[:, 0] < b[2]) & (p[:, 1] > b[1]) & (p[:, 1] < b[3])

    pts = np.vstack([densify(T.transform(xy)) for xy in traj_xy_list])
    boxes = [tuple(a.get_window_extent(renderer).extents) for a in obstacle_artists]
    axbb = ax.bbox
    site_px = T.transform(site_xy)
    angles = np.deg2rad(np.r_[0, np.repeat(np.arange(10, 181, 10), 2) * np.tile([1, -1], 18)])
    unresolved = 0

    for txt, o in zip(texts, origins):
        o_px = T.transform(o)
        bb = txt.get_window_extent(renderer)
        w, h = bb.width + 2 * pad_px, bb.height + 2 * pad_px
        out = o_px - site_px
        out_ang = np.arctan2(out[1], out[0]) if np.hypot(*out) > 0 else np.pi / 2
        r0 = 0.5 * np.hypot(w, h) + min_gap_px

        best, best_rect, best_score = None, None, np.inf
        for k in range(n_rings):
            r = r0 + k * step_px
            for da in angles:
                c = o_px + r * np.array([np.cos(out_ang + da), np.sin(out_ang + da)])
                rect = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
                if (rect[0] < axbb.x0 or rect[2] > axbb.x1 or
                        rect[1] < axbb.y0 or rect[3] > axbb.y1):
                    continue
                seg = o_px + np.linspace(0, 1, 15)[:, None] * (c - o_px)
                n_bad = (np.count_nonzero(hits(pts, rect))
                         + 50 * sum(overlaps(rect, b) for b in boxes)
                         + 50 * sum(hits(seg, b).any() for b in boxes))
                score = 1e6 * n_bad + r + 30 * abs(da)
                if score < best_score:
                    best, best_rect, best_score = c, rect, score
            if best_score < 1e6:            # clean spot on this ring
                break

        if best is None:
            unresolved += 1
            continue
        unresolved += best_score >= 1e6
        new_xy = T.inverted().transform(best)
        txt.set_position(new_xy)
        ax.plot([o[0], new_xy[0]], [o[1], new_xy[1]], color='dimgray', lw=0.6, zorder=5)
        boxes.append(best_rect)
        pts = np.vstack([pts, densify(np.array([o_px, best]))])   # connector = obstacle

    return int(unresolved)


def _number_trajectories(points, site_xy):
    """Number trajectories clockwise around the site from west (W -> N -> E -> S),
    by the bearing of their origin. Returns {traj: number}."""
    coslat = np.cos(np.deg2rad(site_xy[1]))
    origins = points.sort_values('datetime').groupby('traj').first()
    az = np.degrees(np.arctan2((origins['longitude'] - site_xy[0]) * coslat,
                               origins['latitude'] - site_xy[1])) % 360   # 0 = N, clockwise
    order = ((az - 270) % 360).sort_values().index                        # 0 = W
    return {traj: i for i, traj in enumerate(order, start=1)}


def plot_trajectories_precip_map(points, max_width=6, min_width=0.6, vmax=None,
                                 wet_threshold=0.01, padding=3, figsize=None,
                                 title=None, labels=True, label_fontsize=7, missing=None,
                                 only_available=False, numbers=True, north_arrow=True,
                                 scale_bar=True,
                                 basemap_note="Basemap: Natural Earth land, ocean, coastlines & borders (Cartopy)",
                                 zoom=False, zoom_extent=(18, 26, 32, 42), zoom_height=0.8,
                                 zoom_width_ratio=0.6, zoom_tick_step=2, save_path=None,
                                 groups=None, group_fontsize=11, precip_style='color',
                                 show=True):
    """
    Map of back-trajectories with ERA5 precipitation along the path.

    Parameters
    ----------
    points : long table from add_precip_to_data.
    max_width, min_width : line width range [pt]; min_width is the base line width.
    vmax : precipitation [mm/h] mapped to max width / darkest blue (default: data max).
    wet_threshold : segments below this [mm/h] are drawn as plain base line.
    padding : main map margin [deg].
    figsize : default (10, 8), or (15, 8) with zoom.
    title : main map title.
    labels : text box per trajectory (arrival time + total precipitation).
    label_fontsize : font size of text boxes and badges.
    missing : date_str of trajectories without measurements (red box).
    only_available : plot only trajectories not in `missing`.
    numbers : circled numbers, clockwise around the site from west.
    north_arrow, scale_bar, basemap_note : map furniture (None note = no note).
    zoom, zoom_extent, zoom_height, zoom_width_ratio, zoom_tick_step : zoom panel.
    groups : {name: {'trajs': [map numbers], 'color': c, 'xy': (lon, lat)}} or None.
        Colours each member's base line, badge and box rim; writes the group name
        at 'xy' in the group colour with a white halo.
    group_fontsize : font size of group names.
    precip_style : 'color' -> blue overlay (darker + wider = wetter) with colorbar;
                   'width' -> widening only, in the trajectory's own colour,
                   with a widening-line key instead of a colorbar.
    save_path, show : output.

    Returns
    -------
    DataFrame traj_folder -> traj_num (empty if no numbering).
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.patches as mpatches
    import matplotlib.ticker as mticker
    import matplotlib.colorbar as mcb

    if precip_style not in ('color', 'width'):
        raise ValueError("precip_style must be 'color' or 'width'")

    missing = set(missing) if missing is not None else set()
    if only_available and missing:
        points = points[~points['date_str'].isin(missing)]
    if points.empty:
        raise ValueError("No trajectories left to plot.")

    pc = ccrs.PlateCarree()
    blues = mcolors.LinearSegmentedColormap.from_list('wet', ['#9ecae1', '#08519c'])
    vmax = vmax or max(points['tp_mm'].max(), 1e-6)
    norm = mcolors.Normalize(0, vmax)
    width_of = lambda v: min_width + (max_width - min_width) * np.clip(v / vmax, 0, 1)
    halo = lambda lw: [pe.withStroke(linewidth=lw, foreground='white')]

    site = points.loc[points['age_hours'].abs().idxmin()]
    site_xy = np.array([site['longitude'], site['latitude']])

    # ---------------- Numbering and groups ----------------
    num_of = _number_trajectories(points, site_xy) if (numbers or groups) else {}
    gcolor_of_num = {}
    for gname, g in (groups or {}).items():
        for n in g['trajs']:
            if n in gcolor_of_num:
                print(f"Warning: traj {n} is in several groups, using '{gname}'")
            gcolor_of_num[n] = g['color']
    if groups:
        unassigned = sorted(set(num_of.values()) - set(gcolor_of_num))
        if unassigned:
            print(f"Note: trajectories without group (black): {unassigned}")
    color_of = lambda traj: gcolor_of_num.get(num_of.get(traj), 'black')

    def badge(a, x, y, n, color='black'):
        a.text(x, y, str(n), ha='center', va='center', fontsize=label_fontsize + 1,
               fontweight='bold', color=color, transform=a.transData, zorder=9,
               bbox=dict(boxstyle='circle,pad=0.25', facecolor='white', edgecolor=color,
                         linewidth=0.8 if color == 'black' else 1.0))

    # ---------------- Layout ----------------
    if zoom:
        fig = plt.figure(figsize=figsize or (15, 8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, zoom_width_ratio],
                              height_ratios=[zoom_height, 1 - zoom_height],
                              left=0.05, right=0.95, top=0.92, bottom=0.06,
                              wspace=0.12, hspace=0.05)
        ax = fig.add_subplot(gs[:, 0], projection=pc)
        axz = fig.add_subplot(gs[0, 1], projection=pc)
        axz.set_anchor('N')
    else:
        fig = plt.figure(figsize=figsize or (10, 8))
        ax = fig.add_subplot(1, 1, 1, projection=pc)
        axz = None
    ax.set_anchor('N')
    map_axes = [ax] + ([axz] if axz is not None else [])

    for a in map_axes:
        a.add_feature(cfeature.LAND.with_scale('50m'), facecolor='whitesmoke')
        a.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='aliceblue')
        a.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.6)
        a.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.4, linestyle=':')

    def draw_traj(a, xy, tp, color):
        a.plot(xy[:, 0], xy[:, 1], color=color, transform=pc, zorder=3,
               lw=min_width * (1 if color == 'black' else 1.6))
        seg_tp = 0.5 * (tp[:-1] + tp[1:])
        wet = seg_tp > wet_threshold
        if not wet.any():
            return
        segs = np.stack([xy[:-1], xy[1:]], axis=1)[wet]
        lc = LineCollection(segs, linewidths=width_of(seg_tp[wet]), capstyle='round',
                            transform=pc, zorder=4)
        if precip_style == 'width':
            lc.set_color(color)
        else:
            lc.set_cmap(blues)
            lc.set_norm(norm)
            lc.set_array(seg_tp[wet])
        a.add_collection(lc)

    # ---------------- Trajectories ----------------
    texts, origins, traj_xy_list, text_badges = [], [], [], []
    for traj, p in points.groupby('traj'):
        p = p.sort_values('datetime')              # origin first, arrival last
        xy = p[['longitude', 'latitude']].to_numpy()
        tp = p['tp_mm'].to_numpy()
        col = color_of(traj)
        traj_xy_list.append(xy)
        for a in map_axes:
            draw_traj(a, xy, tp, col)

        if axz is not None and numbers:            # badge where the path enters the zoom
            x0z, x1z, y0z, y1z = zoom_extent
            inside = ((xy[:, 0] >= x0z) & (xy[:, 0] <= x1z) &
                      (xy[:, 1] >= y0z) & (xy[:, 1] <= y1z))
            idx = len(xy) - 1
            while idx > 0 and inside[idx - 1]:
                idx -= 1
            if inside[idx]:
                badge(axz, *xy[idx], num_of[traj], col)

        if labels:
            arrival = pd.Timestamp(p.loc[p['age_hours'].abs().idxmin(), 'datetime'])
            is_missing = p['date_str'].iloc[0] in missing
            grouped = col != 'black'
            texts.append(ax.text(
                *xy[0], f"{arrival:%d.%m.%y %H:%M}\n{p['tp_mm'].sum():.1f} mm",
                fontsize=label_fontsize, ha='center', va='center', zorder=6,
                bbox=dict(boxstyle='round,pad=0.2',
                          facecolor='#f4a6a6' if is_missing else 'white',
                          edgecolor=col if grouped else ('darkred' if is_missing else 'gray'),
                          linewidth=1.2 if grouped else 1.0, alpha=0.95)))
            origins.append(xy[0])
            text_badges.append((num_of.get(traj), col))
        elif numbers:
            badge(ax, *xy[0], num_of[traj], col)

    for a in map_axes:
        a.scatter(*site_xy, marker='*', s=200, color='red', edgecolor='black',
                  zorder=7, transform=pc, label='Site (arrival)')

    # ---------------- Extents and grids ----------------
    ax.set_extent([points['longitude'].min() - padding, points['longitude'].max() + padding,
                   points['latitude'].min() - padding, points['latitude'].max() + padding],
                  crs=pc)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = gl.right_labels = False

    if axz is not None:
        axz.set_extent(list(zoom_extent), crs=pc)
        zx0, zx1, zy0, zy1 = zoom_extent
        ax.add_patch(mpatches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False,
                                        edgecolor='red', linewidth=1, alpha=0.5,
                                        transform=pc, zorder=5))
        axz.spines['geo'].set_edgecolor('red')
        axz.spines['geo'].set_linewidth(1.5)
        glz = axz.gridlines(draw_labels=True, linewidth=0.4, color='gray', alpha=0.5,
                            linestyle='--',
                            xlocs=mticker.MultipleLocator(zoom_tick_step),
                            ylocs=mticker.MultipleLocator(zoom_tick_step))
        glz.top_labels = glz.left_labels = False
        axz.set_title('Zoomed-in map', fontsize=10)

    # ---------------- Map furniture (obstacles for the text boxes) ----------------
    obstacles = []
    if north_arrow:
        na = ax.annotate('N', xy=(0.05, 0.96), xytext=(0.05, 0.86),
                         xycoords='axes fraction', textcoords='axes fraction',
                         ha='center', va='center', fontsize=12, fontweight='bold', zorder=8,
                         arrowprops=dict(facecolor='black', edgecolor='black',
                                         width=3, headwidth=10, headlength=9))
        na.set_path_effects(halo(4))
        na.arrow_patch.set_path_effects(halo(4))
        obstacles.append(na)

    if scale_bar:
        x0, x1, y0, y1 = ax.get_extent(crs=pc)
        y_bar = y0 + 0.07 * (y1 - y0)
        km_per_deg = 111.32 * np.cos(np.deg2rad(y_bar))
        target_km = (x1 - x0) * km_per_deg / 5
        mag = 10 ** np.floor(np.log10(target_km))
        bar_km = max(m * mag for m in (1, 2, 5) if m * mag <= target_km)
        x_end = x1 - 0.04 * (x1 - x0)
        x_start = x_end - bar_km / km_per_deg
        tick = 0.008 * (y1 - y0)
        bar, = ax.plot([x_start, x_end], [y_bar, y_bar], color='black', lw=3,
                       solid_capstyle='butt', transform=pc, zorder=8)
        for xt in (x_start, x_end):
            ax.plot([xt, xt], [y_bar - tick, y_bar + tick], color='black', lw=1,
                    transform=pc, zorder=8)
        sb_txt = ax.text((x_start + x_end) / 2, y_bar + 2 * tick, f'{bar_km:g} km',
                         ha='center', va='bottom', fontsize=8, transform=pc, zorder=8,
                         bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                   edgecolor='none', alpha=0.7))
        obstacles += [bar, sb_txt]

    if basemap_note:
        obstacles.append(ax.text(0.01, 0.01, basemap_note, transform=ax.transAxes,
                                 fontsize=8, ha='left', va='bottom', zorder=8,
                                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                           edgecolor='none', alpha=0.7)))

    for gname, g in (groups or {}).items():
        if 'xy' in g:
            obstacles.append(ax.text(*g['xy'], gname, color=g['color'],
                                     fontsize=group_fontsize, fontweight='bold',
                                     ha='center', va='center', transform=pc, zorder=8,
                                     path_effects=halo(3.5)))

    obstacles.append(ax.legend(loc='upper right'))
    ax.set_title(title or f'HYSPLIT back-trajectories ({points["traj"].nunique()}) '
                          'and precipitation')

    # ---------------- Colorbar or width key ----------------
    cb_label = 'ERA5 precipitation along trajectory [mm/h]'
    if axz is not None:
        fig.canvas.draw()                              # real zoom position after aspect
        pz = axz.get_position()
        orientation = 'horizontal'
        cax = fig.add_axes([pz.x0, pz.y0 - (0.11 if precip_style == 'width' else 0.09),
                            pz.width, 0.04 if precip_style == 'width' else 0.02])
    else:
        orientation = 'vertical'
        cax, _ = mcb.make_axes(ax, pad=0.02, shrink=0.8,
                               fraction=0.05 if precip_style == 'width' else 0.15)

    if precip_style == 'width':
        v = np.linspace(0, vmax, 80)
        line = lambda a, b: [(0.5, a), (0.5, b)] if orientation == 'vertical' else [(a, 0.5), (b, 0.5)]
        cax.add_collection(LineCollection([line(a, b) for a, b in zip(v[:-1], v[1:])],
                                          colors='dimgray', linewidths=width_of(v[:-1]),
                                          capstyle='butt'))
        for s in cax.spines.values():
            s.set_visible(False)
        if orientation == 'vertical':
            cax.set_xlim(0, 1); cax.set_ylim(0, vmax); cax.set_xticks([])
            cax.yaxis.tick_right(); cax.yaxis.set_label_position('right')
            cax.set_ylabel(cb_label)
        else:
            cax.set_ylim(0, 1); cax.set_xlim(0, vmax); cax.set_yticks([])
            cax.set_xlabel(cb_label)
    else:
        fig.colorbar(plt.cm.ScalarMappable(cmap=blues, norm=norm), cax=cax,
                     orientation=orientation, label=cb_label)

    # ---------------- Text boxes and their badges (after final layout) ----------------
    if labels and texts:
        n_bad = _place_labels(ax, texts, origins, site_xy, traj_xy_list, obstacles)
        if n_bad:
            print(f"Warning: {n_bad} box(es) could not be placed without overlap "
                  "-> increase padding/figsize or decrease label_fontsize")
        if numbers:
            renderer = fig.canvas.get_renderer()
            inv = ax.transData.inverted()
            for txt, (n, col) in zip(texts, text_badges):
                bb = txt.get_window_extent(renderer)
                badge(ax, *inv.transform((bb.x0 + 3, bb.y0 + 3)), n, col)

    _finish(fig, save_path, show, verbose=True)

    if not num_of:
        return pd.DataFrame(columns=['traj_folder', 'traj_num'])
    date_of = points.groupby('traj')['date_str'].first()
    return (pd.DataFrame({'traj_folder': [date_of[t] for t in num_of],
                          'traj_num': list(num_of.values())})
              .sort_values('traj_num').reset_index(drop=True))

def plot_size_dist_midpoints_groups(lev1_win, groups, map_nums, max_offset_min=5,
                                    logy=True, ylabel=DNDLOGDP, other_color='0.6',
                                    lw=1.3, title=None, save_path=None, show=True):
    """
    One size distribution per trajectory (spectrum closest to arrival), coloured by
    geographical group.

    groups   : {name: {'trajs': [map numbers], 'color': c, ...}} (same dict as the map)
    map_nums : table returned by plot_trajectories_precip_map (traj_folder, traj_num),
               used to translate map numbers into trajectories
    Trajectories in no group are drawn in `other_color`.
    Returns the midpoint table with columns traj_num and group.
    """
    mid, cols = _midpoints(lev1_win, logy, max_offset_min)
    mid = mid.merge(map_nums, on='traj_folder', how='left')
    group_of = {n: g for g, d in groups.items() for n in d['trajs']}
    mid['group'] = mid['traj_num'].map(group_of)

    dp = np.array(cols, dtype=float)
    spectra = mid[cols].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    other = mid['group'].isna().to_numpy()
    if other.any():
        _lines(ax, dp, spectra[other], color=other_color, lw=1, alpha=0.7, zorder=2)
        ax.plot([], [], color=other_color, lw=2, label=f'no group (n={other.sum()})')

    for g, d in groups.items():
        sel = (mid['group'] == g).to_numpy()
        _lines(ax, dp, spectra[sel], color=d['color'], lw=lw, zorder=3)
        nums = ', '.join(str(int(n)) for n in mid.loc[sel, 'traj_num'])
        ax.plot([], [], color=d['color'], lw=2,
                label=f'{g} (n={sel.sum()}{": " + nums if nums else ""})')

    _size_axes(ax, logy, ylabel)
    ax.autoscale()
    ax.legend(title='Origin of air mass', loc='best', fontsize=8)
    ax.set_title(title or f'Size distribution at arrival by air-mass origin '
                          f'({len(mid)} trajectories)')
    _finish(fig, save_path, show)
    return mid


def plot_size_dist_midpoints_groups_panels(lev1_win, groups, map_nums, precip=None,
                                           max_offset_min=5, logy=True, ylabel=DNDLOGDP,
                                           bg_color='0.8', lw=1.5, figsize=(15, 9),
                                           label_fontsize=8, anchor_dp=100, anchor_range=2.5,
                                           min_gap=0.07, min_sep=0.05,
                                           title=None, save_path=None, show=True):
    """
    One panel per geographical group: the group's midpoint spectra in its colour,
    all other trajectories faint gray behind. Shared axes.
    Each highlighted curve gets a label ('#n · X mm', group colour) in a column right
    of the panel, spread to avoid overlaps, with a leader line to the curve at anchor_dp.

    groups    : {name: {'trajs': [map numbers], 'color': c, ...}} (same dict as the map)
    map_nums  : table from plot_trajectories_precip_map (traj_folder, traj_num)
    precip    : summary from add_precip_to_data (traj, tp_total_mm), optional
    anchor_dp : diameter [nm] where leader lines attach to the curves
    min_gap   : minimum vertical label spacing [fraction of axis height]
    Returns the midpoint table with columns traj_num, group (and tp_total_mm).
    """
    mid, cols = _midpoints(lev1_win, logy, max_offset_min)
    mid = mid.merge(map_nums, on='traj_folder', how='left')
    if precip is not None:
        mid = mid.merge(precip[['traj', 'tp_total_mm']], on='traj', how='left')
    mid['group'] = mid['traj_num'].map({n: g for g, d in groups.items() for n in d['trajs']})

    dp = np.array(cols, dtype=float)
    spectra = mid[cols].to_numpy(dtype=float)

    n = len(groups)
    ncols = 2 if n > 1 else 1
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True,
                             squeeze=False)
    axes = axes.ravel()
    to_label = []                                   # (ax, color, [(x, y, text), ...])

    for k, (ax, (g, d)) in enumerate(zip(axes, groups.items())):
        sel = (mid['group'] == g).to_numpy()
        _lines(ax, dp, spectra[~sel], color=bg_color, lw=1, alpha=0.8, zorder=2)
        _lines(ax, dp, spectra[sel], color=d['color'], lw=lw, alpha=0.95, zorder=3)
        ax.plot([], [], color=bg_color, lw=2, label=f'other trajectories (n={(~sel).sum()})')
        ax.plot([], [], color=d['color'], lw=2, label=f'{g} (n={sel.sum()})')

        items = []
        for i in np.flatnonzero(sel):
            txt = f"#{int(mid.at[i, 'traj_num'])}"
            if 'tp_total_mm' in mid and pd.notna(mid.at[i, 'tp_total_mm']):
                txt += f" · {mid.at[i, 'tp_total_mm']:.1f} mm"
            items.append((spectra[i], txt))
        to_label.append((ax, d['color'], items))

        ax.set_title(g, color=d['color'], fontweight='bold', fontsize=11)
        ax.legend(loc='lower left', fontsize=8)
        _size_axes(ax, logy, ylabel=ylabel if k % ncols == 0 else None,
                   xlabel=k >= n - ncols)
        ax.autoscale()
    for ax in axes[n:]:
        ax.set_visible(False)

    # Labels after all panels are scaled (shared y limits are final)
    fwd = np.log10 if logy else (lambda y: y)
    inv = (lambda y: 10 ** y) if logy else (lambda y: y)
    for ax, color, items in to_label:
        if not items:
            continue
        lo, hi = fwd(np.array(ax.get_ylim()))
        xlo, xhi = np.log10(ax.get_xlim())

        # Choose attach points: closest valid bin to anchor_dp that keeps min_sep
        # from already chosen points (normalised log x / log y axes space)
        chosen = []                                   # (x, y, txt)
        for v, txt in items:
            ok = np.flatnonzero(np.isfinite(v) & ((v > 0) if logy else True) &
                                (dp >= anchor_dp / anchor_range) &
                                (dp <= anchor_dp * anchor_range))
            if ok.size == 0:
                continue
            ok = ok[np.argsort(np.abs(np.log(dp[ok] / anchor_dp)))]   # nearest anchor first
            best, best_d = ok[0], -1
            for j in ok:
                px = (np.log10(dp[j]) - xlo) / (xhi - xlo)
                py = (fwd(v[j]) - lo) / (hi - lo)
                d = min((np.hypot(px - (np.log10(x) - xlo) / (xhi - xlo),
                                  py - (fwd(y) - lo) / (hi - lo))
                         for x, y, _ in chosen), default=np.inf)
                if d >= min_sep:
                    best = j
                    break
                if d > best_d:
                    best, best_d = j, d
            chosen.append((dp[best], v[best], txt))
        items = chosen
        if not items:
            continue

        gap = min_gap * (hi - lo)
        order = np.argsort([fwd(y) for _, y, _ in items])
        ys = [fwd(items[o][1]) for o in order]
        for m in range(1, len(ys)):                  # push up to keep the gap
            ys[m] = max(ys[m], ys[m - 1] + gap)
        shift = max(0, ys[-1] - (hi - gap / 2))      # pull back inside if needed
        ys = [y - shift for y in ys]
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        for o, y_lab in zip(order, ys):
            x, y, txt = items[o]
            ax.annotate(txt, xy=(x, y), xytext=(1.02, inv(y_lab)), textcoords=trans,
                        ha='left', va='center', fontsize=label_fontsize, color=color,
                        fontweight='bold', annotation_clip=False, zorder=4,
                        arrowprops=dict(arrowstyle='-', color=color, lw=0.6, alpha=0.7,
                                        shrinkA=0, shrinkB=2))
            ax.plot(x, y, 'o', ms=3, color=color, zorder=4)

    n_other = int(mid['group'].isna().sum())
    if n_other:
        print(f"{n_other} trajectories in no group (gray background only)")

    fig.suptitle(title or f'Size distribution at arrival by air-mass origin '
                          f'({len(mid)} trajectories)')
    fig.tight_layout()
    fig.subplots_adjust(right=0.88, wspace=0.32)
    _finish(fig, save_path, show)
    return mid