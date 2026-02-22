"""
Brent Crude Implied Volatility Surface — Animated 3D Video  (DAILY version)
Style: 3Blue1Brown aesthetics × Bloomberg Terminal colours
Data:  ICE Brent options, strikes 90%–110%, tenors 1M–24M, 2006–2026
One frame per trading day (~4 800 frames, ~160 s at 30 fps).
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from scipy.interpolate import RectBivariateSpline
import openpyxl
import imageio
import imageio_ffmpeg
import os

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_PATH   = "/Users/poctave/Desktop/Brent surface video/COA_Historical_surface - Copy.xlsx"
OUTPUT_PATH = "/Users/poctave/Desktop/Brent surface video/brent_vol_surface_daily.mp4"

# Video — 1 frame per trading day, no sub-frame interpolation needed
FPS        = 30
FIGSIZE    = (19.2, 10.8)
FIGURE_DPI = 100        # 1920×1080

# Grid raw (from Excel)
TENORS_RAW  = np.array([1, 2, 3, 6, 12, 24], dtype=float)
STRIKES_RAW = np.array([0.90, 0.95, 0.975, 1.00, 1.025, 1.05, 1.10])

# Fine evaluation grid
TENORS_FINE  = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24], dtype=float)
STRIKES_FINE = np.linspace(0.875, 1.125, 50)

# Colormap normalisation anchors
VMIN, VMAX = 10.0, 95.0

# Camera
ELEV       = 26
AZIM_START = 220
AZIM_RANGE = 20          # slow drift across full animation

# Axis Z ceiling (expands during COVID)
Z_CEIL_NORMAL = 115.0
Z_CEIL_COVID  = 290.0

# ─────────────────────────────────────────────────────────────────────────────
# BLOOMBERG × 3B1B COLOUR PALETTE
# ─────────────────────────────────────────────────────────────────────────────

BG_COLOR       = "#06080F"
PANEL_COLOR    = "#0B1020"
PANE_COLOR_X   = "#07101E"
PANE_COLOR_Y   = "#060E1B"
PANE_COLOR_Z   = "#050B16"
GRID_COLOR     = "#152235"
AXIS_COLOR     = "#243D5C"
TEXT_PRIMARY   = "#E8EDF4"
TEXT_SECONDARY = "#6A8BAD"
TEXT_ACCENT    = "#FF8C00"    # Bloomberg amber
TEXT_DIM       = "#3D5A7A"
EVENT_COLOR    = "#E03030"
POS_COLOR      = "#40C070"
NEG_COLOR      = "#E05050"

_CMAP_NODES = [
    "#04080E",
    "#1A0A00",
    "#7A2000",
    "#BF4A00",
    "#FF8C00",
    "#FFB347",
    "#FFD700",
    "#FFFACD",
]
CMAP = LinearSegmentedColormap.from_list("bloomberg_vol", _CMAP_NODES, N=512)

# ─────────────────────────────────────────────────────────────────────────────
# EVENT LABELS  (keyed by exact date for daily precision)
# ─────────────────────────────────────────────────────────────────────────────

# month-level events shown for any day in that month
EVENTS_MONTHLY = {
    (2007,  8): "Subprime stress begins",
    (2008,  9): "Lehman Brothers collapse",
    (2008, 11): "GFC vol peak — ATM > 160%",
    (2009,  3): "Markets trough — Fed QE1",
    (2010,  4): "Deepwater Horizon spill",
    (2011,  2): "Arab Spring",
    (2014, 11): "OPEC no-cut — price crash",
    (2016,  1): "Oil at 12-year lows",
    (2016, 11): "OPEC Vienna production deal",
    (2018, 10): "Iran sanctions — oil spike",
    (2020,  3): "COVID demand shock",
    (2020,  4): "WTI goes negative — ATM > 275%",
    (2022,  2): "Russia invades Ukraine",
    (2022,  3): "Ukraine war vol spike",
    (2023,  3): "SVB banking crisis",
    (2024, 10): "Middle East escalation",
}

def get_event_label(date):
    return EVENTS_MONTHLY.get((date.year, date.month), None)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

SHEET_MAP = {
    "COA 1M":  1,
    "COA 2M":  2,
    "COA 3M":  3,
    "COA 6M":  6,
    "COA 12M": 12,
    "COA 24M": 24,
}

def read_excel_data(path: str) -> dict:
    """Return {tenor_months: pd.DataFrame indexed by date, columns = STRIKES_RAW}."""
    print("Loading Excel data…")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    result = {}
    for sheet_name, tenor in SHEET_MAP.items():
        ws = wb[sheet_name]
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i < 2:
                continue
            if row[1] is None:
                continue
            try:
                date = pd.Timestamp(row[1])
                vols = [float(row[2 + j]) if row[2 + j] is not None else np.nan
                        for j in range(7)]
                rows.append([date] + vols)
            except (TypeError, ValueError):
                continue
        df = pd.DataFrame(rows, columns=["date"] + list(STRIKES_RAW))
        df = df.set_index("date").sort_index()
        result[tenor] = df
        print(f"  {sheet_name}: {len(df)} rows  "
              f"({df.index.min().date()} – {df.index.max().date()})")
    wb.close()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — DATA PROCESSING  (daily alignment, no resampling)
# ─────────────────────────────────────────────────────────────────────────────

def align_daily(tenor_data: dict) -> dict:
    """
    Align all tenors to the union of their trading-day indices.
    Forward-fill up to 3 days of gaps (e.g. a mid-week holiday for one tenor).
    Returns {tenor: DataFrame} on the shared daily index.
    """
    all_dates = None
    for df in tenor_data.values():
        all_dates = df.index if all_dates is None else all_dates.union(df.index)

    daily = {}
    for tenor, df in tenor_data.items():
        daily[tenor] = df.reindex(all_dates).ffill(limit=3)
    return daily, all_dates


def _safe_spline(vol_matrix):
    """Fit a cubic spline on the 6×7 raw grid and evaluate on the fine grid."""
    try:
        mat = vol_matrix.copy()
        for i in range(mat.shape[0]):
            row = mat[i]
            mask = np.isnan(row)
            if mask.any() and not mask.all():
                mat[i, mask] = np.interp(
                    STRIKES_RAW[mask], STRIKES_RAW[~mask], row[~mask]
                )

        valid_rows = ~np.isnan(mat).all(axis=1)
        if valid_rows.sum() < 4:
            return None
        spline = RectBivariateSpline(
            TENORS_RAW[valid_rows],
            STRIKES_RAW,
            mat[valid_rows],
            kx=min(3, valid_rows.sum() - 1),
            ky=3,
        )
        Z = spline(TENORS_FINE, STRIKES_FINE)
        return np.clip(Z, 0.5, 320.0)
    except Exception:
        return None


def build_all_surfaces(daily: dict, all_dates):
    """
    Return (dates, Z_all, raw_all) for every trading day.
      dates   — list of pd.Timestamp  (N daily snapshots)
      Z_all   — ndarray (N, len(TENORS_FINE), len(STRIKES_FINE))
      raw_all — ndarray (N, 6, 7)
    """
    print("Building daily smooth surfaces…")
    dates, Z_list, raw_list = [], [], []

    tenor_list = [1, 2, 3, 6, 12, 24]

    for date in all_dates:
        vol_matrix = np.full((6, 7), np.nan)
        for i, tenor in enumerate(tenor_list):
            row = daily[tenor].loc[date]
            vol_matrix[i] = row.values

        Z = _safe_spline(vol_matrix)
        if Z is None:
            continue
        dates.append(date)
        Z_list.append(Z)
        raw_list.append(vol_matrix)

        if len(dates) % 500 == 0:
            print(f"  … {len(dates)} surfaces built  ({date.date()})")

    print(f"  Built {len(dates)} daily surfaces.")
    return dates, np.array(Z_list), np.array(raw_list)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — FIGURE SETUP
# ─────────────────────────────────────────────────────────────────────────────

def create_figure():
    fig = plt.figure(figsize=FIGSIZE, dpi=FIGURE_DPI)
    fig.patch.set_facecolor(BG_COLOR)

    ax = fig.add_axes([0.01, 0.04, 0.82, 0.93], projection="3d")
    ax.set_facecolor(PANEL_COLOR)

    # Colorbar — created once, never redrawn
    ax_cb = fig.add_axes([0.845, 0.13, 0.016, 0.68])
    ax_cb.set_facecolor(BG_COLOR)
    norm = mcolors.Normalize(vmin=VMIN, vmax=VMAX, clip=True)
    sm   = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cb)
    cb.set_label("Impl. Vol %", color=TEXT_SECONDARY, fontsize=8.5, labelpad=8)
    cb.ax.yaxis.set_tick_params(color=TEXT_SECONDARY)
    cb.ax.tick_params(labelcolor=TEXT_SECONDARY, labelsize=7.5)
    cb.outline.set_edgecolor(AXIS_COLOR)

    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — PER-FRAME SURFACE DRAW
# ─────────────────────────────────────────────────────────────────────────────

X_MESH, Y_MESH = np.meshgrid(STRIKES_FINE, TENORS_FINE)
X_RAW,  Y_RAW  = np.meshgrid(STRIKES_RAW, TENORS_RAW)


def draw_surface(ax, Z, raw, frame_progress, display_date):
    ax.cla()

    norm = mcolors.Normalize(vmin=VMIN, vmax=VMAX, clip=True)

    # Dynamic Z ceiling
    z_max = Z_CEIL_NORMAL
    if display_date.year == 2020 and display_date.month in [3, 4, 5]:
        crisis_frac = {3: 0.5, 4: 1.0, 5: 0.6}.get(display_date.month, 0)
        z_max = Z_CEIL_NORMAL + crisis_frac * (Z_CEIL_COVID - Z_CEIL_NORMAL)
    elif display_date.year in [2008, 2009] and display_date.month in [9, 10, 11, 12, 1, 2, 3]:
        z_max = min(Z_CEIL_COVID * 0.55, max(Z.max() * 1.15, Z_CEIL_NORMAL))

    # Surface
    ax.plot_surface(
        X_MESH, Y_MESH, Z,
        cmap=CMAP, norm=norm,
        alpha=0.91, linewidth=0, antialiased=True,
        rcount=55, ccount=55, zorder=3,
    )

    # Wireframe
    ax.plot_wireframe(
        X_MESH, Y_MESH, Z,
        color=GRID_COLOR, alpha=0.30, linewidth=0.35,
        rstride=2, cstride=4, zorder=4,
    )

    # Floor shadow
    ax.plot_surface(
        X_MESH, Y_MESH, np.full_like(Z, -2.0),
        color="#08101E", alpha=0.45, linewidth=0, zorder=1,
    )

    # Raw data dots
    raw_flat = raw.ravel()
    valid    = ~np.isnan(raw_flat)
    ax.scatter(
        X_RAW.ravel()[valid], Y_RAW.ravel()[valid], raw_flat[valid],
        c="white", s=9, alpha=0.55, zorder=6, depthshade=False,
    )

    # Pane colours
    for pane, col in zip(
        [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane],
        [PANE_COLOR_X, PANE_COLOR_Y, PANE_COLOR_Z],
    ):
        pane.fill = True
        pane.set_facecolor(col)
        pane.set_alpha(0.75)
        pane.set_edgecolor(GRID_COLOR)

    for axi in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axi._axinfo["grid"].update({"color": GRID_COLOR, "linewidth": 0.5})

    ax.set_xlim(0.875, 1.125)
    ax.set_ylim(1, 24)
    ax.set_zlim(0, z_max)

    ax.set_xticks([0.90, 0.95, 1.00, 1.05, 1.10])
    ax.set_xticklabels(["90%", "95%", "100%", "105%", "110%"],
                        color=TEXT_SECONDARY, fontsize=8.5)
    ax.set_yticks([1, 3, 6, 12, 24])
    ax.set_yticklabels(["1M", "3M", "6M", "12M", "24M"],
                        color=TEXT_SECONDARY, fontsize=8.5)
    zt = [0, 20, 40, 60, 80, 100] + ([200, 275] if z_max > 150 else [])
    ax.set_zticks(zt)
    ax.set_zticklabels([f"{v}%" for v in zt], color=TEXT_SECONDARY, fontsize=8)

    ax.tick_params(colors=AXIS_COLOR, pad=2)

    ax.set_xlabel("Moneyness  (Strike / Spot)",
                   color=TEXT_ACCENT, fontsize=10.5, labelpad=14)
    ax.set_ylabel("Time to Expiry",
                   color=TEXT_ACCENT, fontsize=10.5, labelpad=14)
    ax.set_zlabel("Implied Volatility (%)",
                   color=TEXT_ACCENT, fontsize=10.5, labelpad=12)

    azim = AZIM_START + frame_progress * AZIM_RANGE
    ax.view_init(elev=ELEV, azim=azim)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — TEXT OVERLAYS
# ─────────────────────────────────────────────────────────────────────────────

def draw_overlays(fig, date, atm_vol, rr_25d, frame_progress) -> list:
    artists = []

    def ft(x, y, s, **kw):
        a = fig.text(x, y, s, **kw)
        artists.append(a)
        return a

    ft(0.045, 0.97,
       "BRENT CRUDE  —  IMPLIED VOLATILITY SURFACE",
       color=TEXT_PRIMARY, fontsize=15, fontweight="bold",
       fontfamily="monospace", va="top")

    ft(0.045, 0.930,
       "ICE Brent Options   ·   Strikes 90 % – 110 %   ·   Tenors 1M – 24M   ·   Daily",
       color=TEXT_DIM, fontsize=8.5, fontfamily="monospace", va="top")

    # Full date — daily granularity
    ft(0.885, 0.970,
       date.strftime("%d %b %Y"),
       color=TEXT_ACCENT, fontsize=26, fontweight="bold",
       fontfamily="monospace", va="top", ha="right")

    ft(0.885, 0.885,
       f"ATM Vol  (1M)   {atm_vol:>6.1f} %",
       color=TEXT_PRIMARY, fontsize=9.5, fontfamily="monospace",
       va="top", ha="right")

    rr_color = POS_COLOR if rr_25d >= 0 else NEG_COLOR
    rr_sign  = "+" if rr_25d >= 0 else ""
    ft(0.885, 0.858,
       f"25Δ Risk Rev     {rr_sign}{rr_25d:.1f} %",
       color=rr_color, fontsize=9.5, fontfamily="monospace",
       va="top", ha="right")

    ft(0.885, 0.835,
       "─" * 26,
       color=TEXT_DIM, fontsize=7, fontfamily="monospace",
       va="top", ha="right")

    label = get_event_label(date)
    if label:
        ft(0.50, 0.975,
           f"▶  {label}",
           color=EVENT_COLOR, fontsize=10.5, fontweight="bold",
           fontfamily="monospace", ha="center", va="top")

    # Progress bar
    bar_left  = 0.045
    bar_right = 0.830
    bar_y     = 0.038
    bar_w     = bar_right - bar_left

    rail = plt.Rectangle(
        (bar_left, bar_y - 0.004), bar_w, 0.008,
        transform=fig.transFigure, figure=fig,
        facecolor=AXIS_COLOR, edgecolor="none", zorder=10,
    )
    fig.add_artist(rail)
    artists.append(rail)

    fill = plt.Rectangle(
        (bar_left, bar_y - 0.004), bar_w * frame_progress, 0.008,
        transform=fig.transFigure, figure=fig,
        facecolor=TEXT_ACCENT, edgecolor="none", zorder=11,
    )
    fig.add_artist(fill)
    artists.append(fill)

    for yr in range(2006, 2027, 2):
        tick_prog = (yr - 2006) / (2026 - 2006)
        tick_x    = bar_left + bar_w * tick_prog
        ft(tick_x, bar_y - 0.016, str(yr),
           color=TEXT_DIM, fontsize=6.5, fontfamily="monospace",
           ha="center", va="top")

    ft(0.885, 0.025,
       "Source: ICE  |  Visualisation: Bloomberg × 3B1B  |  Daily resolution",
       color=TEXT_DIM, fontsize=7, fontfamily="monospace",
       ha="right", va="bottom")

    return artists


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — RENDER LOOP
# ─────────────────────────────────────────────────────────────────────────────

def render_video(dates, Z_all, raw_all, output_path):
    n_days       = len(dates)
    total_frames = n_days          # one frame per trading day
    duration_s   = total_frames / FPS
    print(f"\nRendering {total_frames} frames  "
          f"({n_days} trading days, {duration_s:.0f}s at {FPS}fps)  →  {output_path}")

    os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()

    fig, ax = create_figure()
    text_artists: list = []

    writer = imageio.get_writer(
        output_path,
        fps=FPS,
        codec="libx264",
        quality=None,
        ffmpeg_params=["-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p"],
    )

    W = int(FIGSIZE[0] * FIGURE_DPI)
    H = int(FIGSIZE[1] * FIGURE_DPI)

    for frame_idx in range(total_frames):
        display_date   = dates[frame_idx]
        Z_frame        = Z_all[frame_idx]
        raw_frame      = raw_all[frame_idx]
        frame_progress = frame_idx / total_frames

        atm_vol = raw_frame[0, 3]                  # 1M, 100% strike
        rr_25d  = raw_frame[0, 0] - raw_frame[0, 6]  # 90% put − 110% call

        draw_surface(ax, Z_frame, raw_frame, frame_progress, display_date)

        for a in text_artists:
            try:
                a.remove()
            except Exception:
                pass
        text_artists.clear()
        text_artists.extend(
            draw_overlays(fig, display_date, atm_vol, rr_25d, frame_progress)
        )

        fig.canvas.draw()
        buf       = fig.canvas.buffer_rgba()
        frame_rgb = np.asarray(buf)[:H, :W, :3]

        writer.append_data(frame_rgb)

        if frame_idx % 100 == 0:
            pct = 100 * frame_idx / total_frames
            print(f"  [{pct:5.1f}%]  day {frame_idx:4d}/{total_frames}  "
                  f"|  {display_date.strftime('%d %b %Y')}  "
                  f"|  ATM {atm_vol:.1f}%")

    writer.close()
    plt.close(fig)
    print(f"\nDone.  Video saved → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # 1. Load
    tenor_data = read_excel_data(DATA_PATH)

    # 2. Align to common daily index (no resampling)
    daily, all_dates = align_daily(tenor_data)
    print(f"  Common daily index: {all_dates.min().date()} – {all_dates.max().date()}  "
          f"({len(all_dates)} days)")

    # 3. Build one smooth surface per trading day
    dates, Z_all, raw_all = build_all_surfaces(daily, all_dates)

    # 4. Render
    render_video(dates, Z_all, raw_all, OUTPUT_PATH)


if __name__ == "__main__":
    main()
