"""Shared feature code: used for training AND for live predictions, so both are built the same way."""
import numpy as np
import pandas as pd

LAT, LON = 31.56, 74.34          # Lahore (training location: US Embassy monitor)
CITIES = {                       # city: (lat, lon). Models are trained on Lahore; other cities use the same models (transfer)
    "Lahore": (31.56, 74.34), "Gujranwala": (32.16, 74.19), "Faisalabad": (31.42, 73.08), "Islamabad": (33.68, 73.05),
    "Peshawar": (34.01, 71.58), "Multan": (30.20, 71.47), "Karachi": (24.86, 67.01)}
FIRE_BBOX = (72.0, 29.0, 76.5, 33.0)   # west, south, east, north: Pakistani + Indian Punjab (stubble-burning belt)
FIRE_FEATURES = ["fires_today", "fires_3d"]
HAZ = 300                        # US AQI "Hazardous" threshold
WX_VARS = ["temp_mean", "temp_min", "temp_range", "rh_mean", "dew_mean", "wind_mean", "wind_max",
           "wind_night", "calm_hours", "pres_mean", "precip", "u", "v"]
# Features the live model uses: today's AQI + today's weather + tomorrow's forecast weather + season
FEATURES = (["aqi_today"] + [f"{v}_today" for v in WX_VARS] + [f"{v}_tomorrow" for v in WX_VARS]
            + ["doy_sin", "doy_cos", "smog_season"])


def hourly_to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """hourly needs columns: time, temp, rh, dew, wind, wdir, pres, precip. Returns one row per day."""
    wx = hourly.copy()
    wx["time"] = pd.to_datetime(wx["time"])
    wx["date"] = wx["time"].dt.normalize()
    wx["hour"] = wx["time"].dt.hour
    wx["u"] = -wx["wind"] * np.sin(np.radians(wx["wdir"]))
    wx["v"] = -wx["wind"] * np.cos(np.radians(wx["wdir"]))
    g = wx.groupby("date")
    d = pd.DataFrame({
        "temp_mean": g.temp.mean(), "temp_min": g.temp.min(), "temp_max": g.temp.max(),
        "rh_mean": g.rh.mean(), "dew_mean": g.dew.mean(), "wind_mean": g.wind.mean(),
        "wind_max": g.wind.max(), "wind_night": wx[wx.hour < 7].groupby("date").wind.mean(),
        "calm_hours": g.wind.apply(lambda s: int((s < 5).sum())), "pres_mean": g.pres.mean(),
        "precip": g.precip.sum(), "u": g.u.mean(), "v": g.v.mean(),
        "n_hours": g.size()})
    d["temp_range"] = d.temp_max - d.temp_min
    return d


def season(date: pd.Timestamp) -> dict:
    doy = date.dayofyear
    return {"doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "smog_season": int(date.month in (10, 11, 12, 1, 2))}


def feature_row(aqi_today: float, wx_today: pd.Series, wx_tomorrow: pd.Series, tomorrow: pd.Timestamp, fires: dict | None = None) -> pd.DataFrame:
    row = {"aqi_today": aqi_today}
    for v in WX_VARS:
        row[f"{v}_today"] = wx_today[v]
        row[f"{v}_tomorrow"] = wx_tomorrow[v]
    row.update(season(tomorrow))
    if fires is not None:
        row.update(fires)
        return pd.DataFrame([row])[FEATURES + FIRE_FEATURES]
    return pd.DataFrame([row])[FEATURES]


def fire_features_from_counts(daily_counts: pd.Series, today: pd.Timestamp) -> dict:
    """daily_counts: fires per day (index = date). Fires 'today' and summed over the last 3 days."""
    c = daily_counts.reindex(pd.date_range(today - pd.Timedelta(days=2), today, freq="D")).fillna(0)
    return {"fires_today": float(c.iloc[-1]), "fires_3d": float(c.sum())}


def aqi_category(aqi: float):
    for lim, name, color in [(50, "Good", "#00a65a"), (100, "Moderate", "#e6b800"), (150, "Unhealthy for sensitive groups", "#ff8c00"),
                             (200, "Unhealthy", "#e0312b"), (300, "Very unhealthy", "#8f3f97"), (10_000, "Hazardous", "#7e0023")]:
        if aqi <= lim:
            return name, color


GROUPS = {
    "Today's AQI": ["aqi_today"],
    "Wind & calm air": [f"{v}_{w}" for v in ["wind_mean", "wind_max", "wind_night", "calm_hours", "u", "v"] for w in ("today", "tomorrow")],
    "Temperature": [f"{v}_{w}" for v in ["temp_mean", "temp_min", "temp_range"] for w in ("today", "tomorrow")],
    "Humidity": [f"{v}_{w}" for v in ["rh_mean", "dew_mean"] for w in ("today", "tomorrow")],
    "Pressure": [f"pres_mean_{w}" for w in ("today", "tomorrow")],
    "Rain": [f"precip_{w}" for w in ("today", "tomorrow")],
    "Season": ["doy_sin", "doy_cos", "smog_season"],
}


def group_shapley(model, x: pd.DataFrame, baseline: pd.Series) -> dict:
    """Exact Shapley values over feature GROUPS: how much each group moves the forecast away from a typical day."""
    from itertools import combinations
    from math import factorial
    groups = dict(GROUPS)
    if "fires_today" in x.columns:
        groups["Crop fires"] = FIRE_FEATURES
    cols = list(x.columns)
    names = list(groups)
    n = len(names)
    subsets = [frozenset(c) for r in range(n + 1) for c in combinations(range(n), r)]
    rows = []
    for sset in subsets:
        row = baseline.reindex(cols).copy()
        for i in sset:
            for f in groups[names[i]]:
                row[f] = x.iloc[0][f]
        rows.append(row)
    preds = dict(zip(subsets, np.clip(model.predict(pd.DataFrame(rows)[cols]), 0, 500)))
    phi = {}
    for i, name in enumerate(names):
        tot = 0.0
        for sset in subsets:
            if i in sset:
                continue
            w = factorial(len(sset)) * factorial(n - len(sset) - 1) / factorial(n)
            tot += w * (preds[sset | {i}] - preds[sset])
        phi[name] = tot
    return {"base": float(preds[frozenset()]), "values": phi}


def load_fire_counts(path: str):
    """data/fires_daily.csv (date, fires) made by fetch_fires.py, or None if absent."""
    import os
    if not os.path.exists(path):
        return None
    f = pd.read_csv(path, parse_dates=["date"])
    return f.set_index("date")["fires"].astype(float)


def add_fire_columns(rows: pd.DataFrame, counts: pd.Series) -> pd.DataFrame:
    """'today' for a target day D is D-1, so fire features use counts up to D-1."""
    c = counts.reindex(pd.date_range(rows.index.min() - pd.Timedelta(days=5), rows.index.max(), freq="D")).fillna(0)
    rows = rows.copy()
    rows["fires_today"] = c.shift(1).reindex(rows.index)
    rows["fires_3d"] = c.shift(1).rolling(3).sum().reindex(rows.index)
    return rows


def typical_winter_day(pm_csv: str, wx_csv: str, fire_csv: str | None = None) -> pd.Series:
    """Median feature values over smog-season days (Oct–Feb) in the training data: the 'typical day' baseline."""
    pm = pd.read_csv(pm_csv, skipinitialspace=True)
    pm.columns = [c.strip() for c in pm.columns]
    pm["date"] = pd.to_datetime(pm["date"].astype(str).str.strip(), format="%Y/%m/%d")
    pm = pd.to_numeric(pm.set_index("date")["pm25"], errors="coerce").dropna()
    pm = pm[pm > 10].groupby(level=0).first().sort_index()
    days = pd.date_range(pm.index.min(), pm.index.max(), freq="D")
    pm = pm.reindex(days)
    wx = pd.read_csv(wx_csv, skiprows=3)
    wx.columns = ["time", "temp", "rh", "dew", "wind", "wdir", "pres", "precip"]
    W = hourly_to_daily(wx).reindex(days)
    rows = pd.DataFrame(index=days)
    rows["aqi_today"] = pm.shift(1)
    for v in WX_VARS:
        rows[f"{v}_today"] = W[v].shift(1)
        rows[f"{v}_tomorrow"] = W[v]
    rows = rows.join(pd.DataFrame([season(d) for d in days], index=days))
    cols = list(FEATURES)
    counts = load_fire_counts(fire_csv) if fire_csv else None
    if counts is not None:
        rows = add_fire_columns(rows, counts)
        cols += FIRE_FEATURES
    rows = rows[rows.index.month.isin([10, 11, 12, 1, 2])].dropna(subset=cols)
    return rows[cols].median()


HEALTH = {
    "Good": ("✅", "Air is clean. Enjoy outdoor activities."),
    "Moderate": ("🙂", "Acceptable. Unusually sensitive people should limit long or heavy outdoor exertion."),
    "Unhealthy for sensitive groups": ("😷", "Children, the elderly and people with asthma or heart disease should reduce outdoor activity."),
    "Unhealthy": ("😷", "Everyone should reduce outdoor exercise. Sensitive groups stay indoors. Wear an N95 mask outside."),
    "Very unhealthy": ("🚫", "Avoid outdoor activity. Keep windows closed, run an air purifier, wear an N95 mask if you must go out. Keep children indoors."),
    "Hazardous": ("☠️", "Health emergency: stay indoors with windows shut, use an air purifier, N95 mask outside, avoid all outdoor exercise. Schools often close."),
}
