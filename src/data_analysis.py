import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.transforms import blended_transform_factory
from pathlib import Path

from src.era5 import sample_era5

def traj_time(traj_df, which='last', time_col='datetime'):
    """
    Return a reference time of a HYSPLIT trajectory.

    Parameters
    ----------
    traj_df : pandas.DataFrame
        Trajectory dataframe (from hysplit.parse_hysplit).
    which : str
        'last' -> last row of the trajectory (origin, for back-trajectories);
        'arrival' -> point with age 0 (arrival at the site).
    time_col : str
        Name of the datetime column.
    """
    if which == 'last':
        return pd.Timestamp(traj_df[time_col].iloc[-1])
    if which == 'arrival':
        return pd.Timestamp(traj_df.loc[traj_df['age_hours'].abs().idxmin(), time_col])
    raise ValueError("which must be 'last' or 'arrival'")


def get_traj_times(data, which='last'):
    """Reference times for all trajectories in data = [(traj_df, era5_ds, date_str), ...]."""
    return [traj_time(traj_df, which=which) for traj_df, _, _ in data]


def plot_daily_missing_with_traj(dfs: dict, traj_times, color='red', label='trajectory',
                                 time_labels=True, label_fontsize=7, label_rotation=45,
                                 hspace=0.45, save_path=None):
    """
    Plot the daily percentage of missing CHOPIN spectra per dataframe,
    with vertical lines at the given trajectory times. Time labels are
    placed in the gap between the first and second panel.

    Parameters
    ----------
    dfs : dict[str : pandas.DataFrame]
        Display names associated with their CHOPIN dataframe.
    traj_times : list of datetime-like
        Times to mark (e.g. from get_traj_times).
    color : str
        Color of the lines and labels.
    label : str
        Legend label for the lines.
    time_labels : bool
        Add a 'DD.MM.YY\\nHH:MM' label for each line between the panels.
    label_fontsize : float
        Font size of the time labels.
    label_rotation : float
        Rotation of the time labels [deg].
    hspace : float
        Vertical space between panels (increase if labels overlap the lower panel).
    """
    fig, axes = plt.subplots(len(dfs), 1, figsize=(12, 3 * len(dfs) + 1), sharex=True, squeeze=False)
    axes = axes[:, 0]

    for ax, (name, df) in zip(axes, dfs.items()):
        missing = df.iloc[:, 9:49].isna().all(axis=1)  # True -> no exploitable spectrum
        frac_per_day = missing.groupby(df['Date'].dt.floor('D')).mean() * 100
        ax.bar(frac_per_day.index, frac_per_day.values, width=1.0)
        for t in traj_times:
            ax.axvline(t, color=color, lw=0.8, alpha=0.7)
        ax.set_ylabel('% missing per day')
        ax.set_title(name)

    if time_labels:
        ax_top = axes[0]
        # x in data coordinates, y in axes coordinates (just below the top panel)
        trans = blended_transform_factory(ax_top.transData, ax_top.transAxes)
        for t in traj_times:
            t = pd.Timestamp(t)
            ax_top.text(mdates.date2num(t), -0.03, t.strftime('%d.%m.%y\n%H:%M'),
                        transform=trans, ha='right', va='top', rotation_mode='anchor',
                        color=color, fontsize=label_fontsize, rotation=label_rotation, clip_on=False)

    axes[-1].plot([], [], color=color, label=label)  # legend entry
    axes[-1].legend()
    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    if time_labels:
        fig.subplots_adjust(hspace=hspace)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    plt.show()    
def traj_data_availability(data, dfs: dict, window_h=1, which='arrival', step_min=5, offset_days=0):
    """
    For each trajectory, count exploitable CHOPIN spectra within +/- window_h
    around its reference time.

    Parameters
    ----------
    data : list of (traj_df, era5_ds, date_str)
    dfs : dict[str : pandas.DataFrame]
        Display names associated with their CHOPIN dataframe.
    window_h : float
        Half-width of the time window [h].
    which : str
        'arrival' (age 0, at the site) or 'last' (last row = origin for back-trajectories).
    step_min : float
        Nominal CHOPIN time step [min], used for the expected number of lines.

    Returns
    -------
    pandas.DataFrame
        One row per trajectory: n exploitable lines and coverage % per dataset.
    """
    window = pd.Timedelta(hours=window_h)
    n_expected = int(2 * window_h * 60 / step_min) + 1  # e.g. 25 for +/-1h at 5 min

    rows = []
    for i, (traj_df, _, date_str) in enumerate(data, start=1):
        t0 = traj_time(traj_df, which=which) + pd.Timedelta(days=offset_days)
        row = {'traj': i, 'date_str': date_str, 'time': t0}
        for name, df in dfs.items():
            in_window = (df['Date'] >= t0 - window) & (df['Date'] <= t0 + window)
            exploitable = df.iloc[:, 9:49].notna().any(axis=1)  # same criterion as chopin
            n = int((in_window & exploitable).sum())
            row[f'{name}_n'] = n
            row[f'{name}_cov_%'] = round(n / n_expected * 100, 1)
        rows.append(row)

    out = pd.DataFrame(rows)
    names = list(dfs.keys())
    out['all_present'] = (out[[f'{n}_n' for n in names]] > 0).all(axis=1)
    return out

def add_precip_along_trajectory(traj_df, era5_ds, variable='tp'):
    """
    Sample ERA5 precipitation at each trajectory point and add it as columns.

    Adds 'tp_mm' (value at each point, mm) and 'tp_cum_mm' (cumulative sum
    in row order, mm) to traj_df (in place). ERA5 'tp' is in m per hour,
    so with hourly trajectory points the sum is the total along the path.

    Returns
    -------
    float
        Total accumulated precipitation along the trajectory [mm].
    """
    values = [sample_era5(era5_ds=era5_ds, variable=variable,
                          lat=r.latitude, lon=r.longitude, time=r.datetime)
              for r in traj_df.itertuples()]
    traj_df['tp_mm'] = pd.Series(values, index=traj_df.index) * 1e3
    traj_df['tp_cum_mm'] = traj_df['tp_mm'].cumsum()
    return float(traj_df['tp_mm'].sum())


def add_precip_to_data(data, variable='tp', verbose=False):
    """
    Apply add_precip_along_trajectory to every trajectory in
    data = [(traj_df, era5_ds, date_str), ...] (in place).

    Returns
    -------
    summary : pandas.DataFrame
        One row per trajectory with its total precipitation [mm].
    points : pandas.DataFrame
        All trajectory points (long format): traj, date_str, datetime, age_hours,
        latitude, longitude, height_agl, tp_mm, tp_cum_mm.
    """
    import time
    n = len(data)
    t_start = time.time()
    rows, point_tables = [], []
    keep = ['datetime', 'age_hours', 'latitude', 'longitude', 'height_agl', 'tp_mm', 'tp_cum_mm']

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
        point_tables.append(pts)

        if verbose:
            elapsed = time.time() - t_start
            eta = elapsed / i * (n - i)
            print(f"{total:7.3f} mm  ({time.time() - t_i:.1f} s, ETA {eta:.0f} s)", flush=True)

    if verbose:
        print(f"Done: {n} trajectories in {time.time() - t_start:.1f} s")

    return pd.DataFrame(rows), pd.concat(point_tables, ignore_index=True)

def _place_labels(ax, texts, origins, site_xy, traj_xy_list, obstacle_artists,
                  min_gap_px=6, step_px=10, n_rings=40, n_angles=36, pad_px=3):
    """
    Greedy, collision-free placement of text boxes (display/pixel coordinates).
    Each box is moved around its trajectory origin until it touches no trajectory,
    no other box, no connector and no obstacle artist; a connector line is drawn
    from the origin to the box. Returns the number of boxes that could not be
    placed without overlap.
    """
    import numpy as np

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    T = ax.transData

    # Trajectories as dense pixel points (~2 px spacing)
    def densify(d):
        chunks = []
        for a, b in zip(d[:-1], d[1:]):
            n = max(int(np.hypot(*(b - a)) / 2), 1)
            f = np.linspace(0, 1, n, endpoint=False)[:, None]
            chunks.append(a + f * (b - a))
        chunks.append(d[-1:])
        return np.vstack(chunks)

    pts = np.vstack([densify(T.transform(xy)) for xy in traj_xy_list])

    # Fixed obstacles (legend, north arrow, scale bar, note...)
    boxes = []
    for art in obstacle_artists:
        bb = art.get_window_extent(renderer)
        boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))

    axbb = ax.bbox
    site_px = T.transform(site_xy)
    angles_rel = np.deg2rad(np.r_[0, np.repeat(np.arange(10, 181, 10), 2) * np.tile([1, -1], 18)])
    unresolved = 0

    def overlaps(r, b):
        return r[0] < b[2] and r[2] > b[0] and r[1] < b[3] and r[3] > b[1]

    for txt, o in zip(texts, origins):
        o_px = T.transform(o)
        bb = txt.get_window_extent(renderer)
        w, h = bb.width + 2 * pad_px, bb.height + 2 * pad_px
        out = o_px - site_px
        out_ang = np.arctan2(out[1], out[0]) if np.hypot(*out) > 0 else np.pi / 2
        r0 = 0.5 * np.hypot(w, h) + min_gap_px

        best, best_score = None, np.inf
        for k in range(n_rings):
            r = r0 + k * step_px
            for da in angles_rel:
                ang = out_ang + da
                c = o_px + r * np.array([np.cos(ang), np.sin(ang)])
                rect = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
                # must stay inside the map
                if rect[0] < axbb.x0 or rect[2] > axbb.x1 or rect[1] < axbb.y0 or rect[3] > axbb.y1:
                    continue
                n_pts = np.count_nonzero((pts[:, 0] > rect[0]) & (pts[:, 0] < rect[2]) &
                                         (pts[:, 1] > rect[1]) & (pts[:, 1] < rect[3]))
                n_box = sum(overlaps(rect, b) for b in boxes)
                # connector must not cross existing boxes
                seg = o_px + np.linspace(0, 1, 15)[:, None] * (c - o_px)
                n_conn = sum(np.any((seg[:, 0] > b[0]) & (seg[:, 0] < b[2]) &
                                    (seg[:, 1] > b[1]) & (seg[:, 1] < b[3])) for b in boxes)
                score = 1e6 * (n_pts + 50 * n_box + 50 * n_conn) + r + 30 * abs(da)
                if score < best_score:
                    best, best_score, best_rect = c, score, rect
            if best_score < 1e6:   # clean spot found on this ring -> stop searching
                break

        if best is None:           # nothing fits inside the map: keep at origin
            unresolved += 1
            continue
        if best_score >= 1e6:
            unresolved += 1

        new_xy = T.inverted().transform(best)
        txt.set_position(new_xy)
        ax.plot([o[0], new_xy[0]], [o[1], new_xy[1]], color='dimgray', lw=0.6,
                transform=T, zorder=5)
        boxes.append(best_rect)
        # the connector becomes an obstacle for later boxes
        pts = np.vstack([pts, densify(np.array([o_px, best]))])

    return unresolved

def _number_trajectories(points, site_xy):
    """
    Number trajectories clockwise around the site, starting at west (W -> N -> E -> S),
    using the bearing from the site to each trajectory origin (oldest point).
    Returns dict {traj: number}.
    """
    import numpy as np
    coslat = np.cos(np.deg2rad(site_xy[1]))
    keys = {}
    for traj, p in points.groupby('traj'):
        o = p.sort_values('datetime').iloc[0]
        dx = (o['longitude'] - site_xy[0]) * coslat
        dy = o['latitude'] - site_xy[1]
        az = np.degrees(np.arctan2(dx, dy)) % 360          # 0 = N, clockwise
        keys[traj] = (az - 270) % 360                       # 0 = W, clockwise
    order = sorted(keys, key=keys.get)
    return {traj: i for i, traj in enumerate(order, start=1)}


def plot_trajectories_precip_map(points, max_width=6, min_width=0.6, vmax=None,
                                 wet_threshold=0.01, padding=3, figsize=None,
                                 title=None, labels=True, label_fontsize=7, missing=None,
                                 only_available=False, numbers=True, north_arrow=True,
                                 scale_bar=True,
                                 basemap_note="Basemap: Natural Earth land, ocean, coastlines & borders (Cartopy)",
                                 zoom=False, zoom_extent=(18, 26, 32, 42), zoom_height=0.8,
                                 zoom_width_ratio=0.6, zoom_tick_step=2, save_path=None):
    """
    Map of all back-trajectories: thin black lines, with blue overlay where ERA5
    precipitation occurs along the path (darker and thicker = more intense).
    Optional text box per trajectory (arrival datetime + total precipitation),
    placed without overlaps and linked to the trajectory origin by a thin line.
    Optional trajectory numbers and zoom panel.

    Parameters
    ----------
    points : pandas.DataFrame
        Long table from add_precip_to_data (traj, date_str, datetime, age_hours,
        latitude, longitude, tp_mm, ...).
    max_width, min_width : float
        Line width range [pt]; min_width is also the black base line width.
    vmax : float or None
        Precipitation [mm/h] mapped to darkest blue / max width (default: data max).
    wet_threshold : float
        Segments below this precipitation [mm/h] stay plain black.
    padding : float
        Main map margin [deg] (room for the text boxes).
    figsize : tuple or None
        Figure size (default: (10, 8), or (15, 8) with zoom).
    title : str or None
        Main map title.
    labels : bool
        Draw the text boxes (False = no boxes).
    label_fontsize : float
        Font size of the text boxes.
    missing : iterable of date_str or None
        Trajectories without measurements at arrival (text box drawn in red).
    only_available : bool
        If True, plot only trajectories not listed in `missing`.
    numbers : bool
        Number trajectories clockwise around the site, starting at west; numbers
        are shown as bold circled badges (box upper-left corner, or origin if no boxes).
    north_arrow : bool
        Draw a north arrow in the upper-left corner of the main map.
    scale_bar : bool
        Draw a km scale bar in the lower-right corner (exact at the bar's latitude).
    basemap_note : str or None
        One-line description of the base layers, lower-left corner (None = no note).
    zoom : bool
        Add a zoom panel to the right of the main map (top-aligned).
    zoom_extent : tuple
        Zoom extent (lon_min, lon_max, lat_min, lat_max) [deg].
    zoom_height : float
        Height of the zoom panel area as a fraction of the main map area (0-1).
    zoom_width_ratio : float
        Width of the zoom column relative to the main map column.
    save_path : Path or None
        If given, save the figure there (png/pdf/svg by extension).

    Returns
    -------
    pandas.DataFrame
        traj_folder -> traj_num (empty if numbers=False).
    """
    import numpy as np
    import matplotlib.colors as mcolors
    import matplotlib.patheffects as pe
    from matplotlib.collections import LineCollection
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    missing = set(missing) if missing is not None else set()
    if only_available and missing:
        points = points[~points['date_str'].isin(missing)]
    if points.empty:
        raise ValueError("No trajectories left to plot.")

    blues = mcolors.LinearSegmentedColormap.from_list('wet', ['#9ecae1', '#08519c'])
    if vmax is None:
        vmax = max(points['tp_mm'].max(), 1e-6)
    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    pc = ccrs.PlateCarree()

    # Measurement site (arrival point, age 0)
    site = points.loc[points['age_hours'].abs().idxmin()]
    site_xy = np.array([site['longitude'], site['latitude']])

    num_of = _number_trajectories(points, site_xy) if numbers else {}

    def badge(a, x, y, n):
        a.text(x, y, str(n), ha='center', va='center', fontsize=label_fontsize + 1,
               fontweight='bold', transform=a.transData, zorder=9,
               bbox=dict(boxstyle='circle,pad=0.25', facecolor='white',
                         edgecolor='black', linewidth=0.8))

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

    def draw_base(a, scale='50m'):
        a.add_feature(cfeature.LAND.with_scale(scale), facecolor='whitesmoke')
        a.add_feature(cfeature.OCEAN.with_scale(scale), facecolor='aliceblue')
        a.add_feature(cfeature.COASTLINE.with_scale(scale), linewidth=0.6)
        a.add_feature(cfeature.BORDERS.with_scale(scale), linewidth=0.4, linestyle=':')

    def draw_traj(a, xy, tp):
        a.plot(xy[:, 0], xy[:, 1], color='black', lw=min_width, transform=pc, zorder=3)
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        seg_tp = 0.5 * (tp[:-1] + tp[1:])
        wet = seg_tp > wet_threshold
        if wet.any():
            widths = min_width + (max_width - min_width) * np.clip(seg_tp[wet] / vmax, 0, 1)
            lc = LineCollection(segments[wet], cmap=blues, norm=norm, linewidths=widths,
                                capstyle='round', transform=pc, zorder=4)
            lc.set_array(seg_tp[wet])
            a.add_collection(lc)

    draw_base(ax)
    if axz is not None:
        draw_base(axz, scale='50m')

    texts, origins, traj_xy_list, text_nums = [], [], [], []

    for traj, p in points.groupby('traj'):
        p = p.sort_values('datetime')  # oldest (origin) first, arrival last
        xy = p[['longitude', 'latitude']].to_numpy()
        tp = p['tp_mm'].to_numpy()
        traj_xy_list.append(xy)

        draw_traj(ax, xy, tp)
        if axz is not None:
            draw_traj(axz, xy, tp)
            # Badge where the trajectory leaves the zoom frame (walking back from arrival)
            if numbers:
                x0z, x1z, y0z, y1z = zoom_extent
                inside = ((xy[:, 0] >= x0z) & (xy[:, 0] <= x1z) &
                          (xy[:, 1] >= y0z) & (xy[:, 1] <= y1z))
                idx = len(xy) - 1
                while idx > 0 and inside[idx - 1]:
                    idx -= 1
                if inside[idx]:
                    badge(axz, xy[idx, 0], xy[idx, 1], num_of[traj])

        if labels:
            arrival = p.loc[p['age_hours'].abs().idxmin(), 'datetime']
            total = p['tp_mm'].sum()
            is_missing = p['date_str'].iloc[0] in missing
            texts.append(ax.text(
                xy[0, 0], xy[0, 1],
                f"{pd.Timestamp(arrival):%d.%m.%y %H:%M}\n{total:.1f} mm",
                fontsize=label_fontsize, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2',
                          facecolor='#f4a6a6' if is_missing else 'white',
                          edgecolor='darkred' if is_missing else 'gray', alpha=0.95),
                zorder=6))
            origins.append(xy[0])
            text_nums.append(num_of.get(traj))
        elif numbers:
            badge(ax, xy[0, 0], xy[0, 1], num_of[traj])

    for a in [ax] + ([axz] if axz is not None else []):
        a.scatter(site_xy[0], site_xy[1], marker='*', s=200, color='red',
                  edgecolor='black', zorder=7, transform=pc, label='Site (arrival)')

    ax.set_extent([points['longitude'].min() - padding, points['longitude'].max() + padding,
                   points['latitude'].min() - padding, points['latitude'].max() + padding],
                  crs=pc)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = gl.right_labels = False

    if axz is not None:
        axz.set_extent(list(zoom_extent), crs=pc)
        import matplotlib.patches as mpatches
        zx0, zx1, zy0, zy1 = zoom_extent
        ax.add_patch(mpatches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                                        fill=False, edgecolor='red', linewidth=1,
                                        alpha=0.5, transform=pc, zorder=5))
        axz.spines['geo'].set_edgecolor('red')
        axz.spines['geo'].set_linewidth(1.5)
        import matplotlib.ticker as mticker
        glz = axz.gridlines(draw_labels=True, linewidth=0.4, color='gray', alpha=0.5, linestyle='--',
                            xlocs=mticker.MultipleLocator(zoom_tick_step),
                            ylocs=mticker.MultipleLocator(zoom_tick_step))
        glz.top_labels = glz.left_labels = False
        axz.set_title('Zoomed-in map', fontsize=10)

    obstacles = []

    # North arrow (upper left), with white halo
    if north_arrow:
        halo = [pe.withStroke(linewidth=4, foreground='white')]
        na = ax.annotate('N', xy=(0.05, 0.96), xytext=(0.05, 0.86),
                         xycoords='axes fraction', textcoords='axes fraction',
                         ha='center', va='center', fontsize=12, fontweight='bold',
                         arrowprops=dict(facecolor='black', edgecolor='black',
                                         width=3, headwidth=10, headlength=9),
                         zorder=8)
        na.set_path_effects(halo)
        na.arrow_patch.set_path_effects(halo)
        obstacles.append(na)

    # Scale bar in km (lower right)
    if scale_bar:
        x0, x1, y0, y1 = ax.get_extent(crs=pc)
        y_bar = y0 + 0.07 * (y1 - y0)
        km_per_deg = 111.32 * np.cos(np.deg2rad(y_bar))
        target_km = (x1 - x0) * km_per_deg / 5          # ~1/5 of map width
        mag = 10 ** np.floor(np.log10(target_km))
        bar_km = max(m * mag for m in (1, 2, 5) if m * mag <= target_km)
        x_end = x1 - 0.04 * (x1 - x0)
        x_start = x_end - bar_km / km_per_deg
        bar, = ax.plot([x_start, x_end], [y_bar, y_bar], color='black', lw=3,
                       solid_capstyle='butt', transform=pc, zorder=8)
        for xt in (x_start, x_end):
            ax.plot([xt, xt], [y_bar - 0.008 * (y1 - y0), y_bar + 0.008 * (y1 - y0)],
                    color='black', lw=1, transform=pc, zorder=8)
        sb_txt = ax.text((x_start + x_end) / 2, y_bar + 0.015 * (y1 - y0), f'{bar_km:g} km',
                         ha='center', va='bottom', fontsize=8, transform=pc, zorder=8,
                         bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                   edgecolor='none', alpha=0.7))
        obstacles += [bar, sb_txt]

    # Basemap note (lower left)
    if basemap_note:
        note = ax.text(0.01, 0.01, basemap_note, transform=ax.transAxes, fontsize=8,
                       ha='left', va='bottom', color='black', zorder=8,
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                 edgecolor='none', alpha=0.7))
        obstacles.append(note)

    leg = ax.legend(loc='upper right')
    obstacles.append(leg)
    ax.set_title(title or f'HYSPLIT back-trajectories ({points["traj"].nunique()}) and precipitation')

    sm = plt.cm.ScalarMappable(cmap=blues, norm=norm)
    cb_label = 'ERA5 precipitation along trajectory [mm/h]'
    if axz is not None:
        fig.canvas.draw()                      # apply map aspect -> real zoom position
        pz = axz.get_position()
        cax = fig.add_axes([pz.x0, pz.y0 - 0.09, pz.width, 0.02])
        fig.colorbar(sm, cax=cax, orientation='horizontal', label=cb_label)
    else:
        fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.8, label=cb_label)
        plt.tight_layout()

    # Place boxes after the final layout (pixel positions are then fixed)
    if labels and texts:
        n_bad = _place_labels(ax, texts, origins, site_xy, traj_xy_list, obstacles)
        if n_bad:
            print(f"Warning: {n_bad} box(es) could not be placed without overlap "
                  f"-> increase padding/figsize or decrease label_fontsize")

        # Number badges on the lower-left corner of each box
        if numbers:
            renderer = fig.canvas.get_renderer()
            inv = ax.transData.inverted()
            for txt, n in zip(texts, text_nums):
                bb = txt.get_window_extent(renderer)
                bx, by = inv.transform((bb.x0 +3, bb.y0 +3))
                badge(ax, bx, by, n)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    plt.show()

    if not numbers:
        return pd.DataFrame(columns=['traj_folder', 'traj_num'])
    date_of = points.groupby('traj')['date_str'].first()
    return (pd.DataFrame({'traj_folder': [date_of[t] for t in num_of],
                          'traj_num': list(num_of.values())})
              .sort_values('traj_num').reset_index(drop=True))
