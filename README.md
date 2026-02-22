# Brent Crude — Implied Volatility Surface

Animated 3D vol surface for ICE Brent options (2006–2026). Bloomberg colours, 3Blue1Brown style.

![preview](preview_composite.png)

## Usage

```bash
pip install numpy pandas matplotlib scipy openpyxl imageio imageio-ffmpeg pillow

python3 brent_vol_surface.py        # monthly snapshots  (~48s video)
python3 brent_vol_surface_daily.py  # one frame per day  (~160s video)
```

Data source: `COA_Historical_surface - Copy.xlsx` (ICE Brent options, strikes 90–110%, tenors 1M–24M).
