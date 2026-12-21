"""Lahore Smog Forecast: a live machine-learning air-quality dashboard.

Run:  streamlit run app.py
Pages: Forecast · Maps · Explain · Model performance · Trends · About & model card
Live data (no keys needed): Open-Meteo weather forecast and CAMS air-quality model.
Optional keys (sidebar or .streamlit/secrets.toml): aqicn.org token (ground monitors), NASA FIRMS MAP_KEY (crop fires).
"""
import json, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from features import (CITIES, FEATURES, FIRE_BBOX, FIRE_FEATURES, HAZ, HEALTH, aqi_category, feature_row,
                      fire_features_from_counts, group_shapley, hourly_to_daily, typical_winter_day)

# ===================== EDIT THESE: your project details (shown in the header, footer and About page) =====================
PROJECT = {
    "title": "Lahore Smog Forecast",
    "subtitle": "Next-day PM2.5 air-quality forecasting with machine learning",
    "student": "Nimra Ehsan",
    "course": "Applied Machine Learning: term project",
    "university": "National University of Sciences & Technology",
    "supervisor": "Dr. Hammad Gilani",
    "year": "2026",
}
# ==========================================================================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
TZ = ZoneInfo("Asia/Karachi")
LOG = os.path.join(HERE, "results", "forecast_log.csv")
st.set_page_config(page_title=PROJECT["title"], page_icon="🌫️", layout="wide")

st.markdown("""
<style>
.sg-header {background: linear-gradient(90deg,#3b0764 0%,#7e0023 55%,#b45309 100%); color:#fff; padding:18px 24px; border-radius:14px; margin-bottom:14px;}
.sg-title {color:#fff; margin:0; font-size:1.9rem; font-weight:800; line-height:1.2;}
.sg-header p {color:#f3e8ff; margin:4px 0 0; font-size:0.95rem;}
.sg-badges {margin-top:10px;}
.sg-badge {display:inline-block; background:rgba(255,255,255,0.16); border:1px solid rgba(255,255,255,0.3); color:#fff; border-radius:999px;
           padding:2px 10px; margin:2px 6px 2px 0; font-size:0.78rem;}
.sg-card {border:1px solid rgba(128,128,128,0.28); border-radius:12px; padding:14px 16px; background:rgba(128,128,128,0.06); height:100%;}
.sg-card .lbl {font-size:0.82rem; opacity:0.75;}
.sg-card .val {font-size:2rem; font-weight:700; line-height:1.15;}
.sg-card .sub {font-size:0.85rem; opacity:0.8;}
.sg-advice {border-left:6px solid; padding:10px 14px; border-radius:8px; background:rgba(128,128,128,0.08); margin:10px 0;}
.sg-footer {margin-top:36px; padding:14px 4px 4px; border-top:1px solid rgba(128,128,128,0.3); font-size:0.8rem; opacity:0.75;}
</style>""", unsafe_allow_html=True)


# ===================== helpers =====================
def pm25_to_aqi(c: float) -> float:
    """US EPA PM2.5 (24-h, µg/m³) to AQI (2024 breakpoints)."""
    bp = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
          (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
    c = max(0.0, round(c, 1))
    for lo, hi, a_lo, a_hi in bp:
        if c <= hi:
            return a_lo + (a_hi - a_lo) * (c - lo) / (hi - lo)
    return 500.0


def aqi_to_pm25(aqi: float) -> float:
    """Inverse of pm25_to_aqi: AQI back to 24-h PM2.5 in µg/m³."""
    bp = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
          (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
    aqi = float(np.clip(aqi, 0, 500))
    for c_lo, c_hi, a_lo, a_hi in bp:
        if aqi <= a_hi:
            return c_lo + (c_hi - c_lo) * max(0.0, aqi - a_lo) / (a_hi - a_lo)
    return 325.4


CIG_UGM3 = 22.0   # Berkeley Earth (Muller & Muller, 2015): one day at 22 µg/m³ PM2.5 ≈ one cigarette, in health impact

# ---------- English / Urdu text for the Forecast page ----------
TXT = {
    "now": ("Right now in {c}", "{c} میں اس وقت"), "temp": ("Temperature", "درجۂ حرارت"), "low": ("Tonight's low", "آج رات کم از کم"),
    "rh": ("Humidity", "نمی"), "wind": ("Wind", "ہوا"), "tomorrow": ("Tomorrow", "کل"),
    "range": ("likely range {a}–{b} (80%) · model error ± {m}", "متوقع حد {a} تا {b} (80٪) · ماڈل کی غلطی ± {m}"),
    "cat": ("Category", "درجہ"), "vs": ("{d:+.0f} vs today ({t:.0f})", "آج ({t:.0f}) کے مقابلے میں {d:+.0f}"),
    "phaz": ("Chance of Hazardous", "خطرناک ہونے کا امکان"), "above": ("AQI above 300", "AQI 300 سے زیادہ"),
    "cig": ("Like smoking", "سگریٹ نوشی کے برابر"), "cigsub": ("cigarettes a day (Berkeley Earth estimate)", "سگریٹ روزانہ (برکلے ارتھ کا اندازہ)"),
    "cams": ("Second opinion: CAMS model", "دوسری رائے: CAMS ماڈل"), "camssub": ("{d:+.0f} vs our forecast", "ہماری پیش گوئی سے {d:+.0f}"),
    "health": ("Health advice for tomorrow", "کل کے لیے صحت کا مشورہ"), "todo": ("What to do tomorrow", "کل کیا کریں"),
    "alert": ("⚠️ Smog alert: tomorrow's forecast AQI {p:.0f} is in the Hazardous range.", "⚠️ اسموگ الرٹ: کل کا متوقع AQI {p:.0f} خطرناک حد میں ہے۔"),
    "hours": ("Next 48 hours, hour by hour", "اگلے 48 گھنٹے، ہر گھنٹے کا حال"), "week": ("7-day outlook", "7 دن کی پیش گوئی"),
    "whatif": ("What-if: change tomorrow's weather", "اگر کل کا موسم بدل جائے تو؟"),
    "streak_h": ("🔴 {c} has been Hazardous (AQI above 300) for {n} day(s) in a row.", "🔴 {c} میں مسلسل {n} دن سے ہوا خطرناک ہے (AQI 300 سے زیادہ)۔"),
    "streak_v": ("🟣 {c} has been above AQI 200 for {n} day(s) in a row.", "🟣 {c} میں مسلسل {n} دن سے AQI 200 سے زیادہ ہے۔"),
    "streak_0": ("🟢 No smog streak: {c} has not had a Hazardous day in the last {n} days.", "🟢 {c} میں پچھلے {n} دنوں میں کوئی خطرناک دن نہیں آیا۔"),
    "streak_ok": ("🟢 {c} is below AQI 200 now.", "🟢 {c} میں اس وقت AQI 200 سے کم ہے۔"),
    "streak_since": (" Last Hazardous day: {d} days ago.", " آخری خطرناک دن: {d} دن پہلے۔"),
}
CAT_UR = {"Good": "اچھی", "Moderate": "معتدل", "Unhealthy for sensitive groups": "حساس افراد کے لیے مضر", "Unhealthy": "مضرِ صحت",
          "Very unhealthy": "انتہائی مضرِ صحت", "Hazardous": "خطرناک"}
HEALTH_UR = {
    "Good": "ہوا صاف ہے۔ باہر کی سرگرمیوں سے لطف اٹھائیں۔",
    "Moderate": "ہوا قابلِ قبول ہے۔ بہت حساس افراد باہر لمبی یا سخت مشقت کم کریں۔",
    "Unhealthy for sensitive groups": "بچے، بزرگ اور دمہ یا دل کے مریض باہر کی سرگرمیاں کم کریں۔",
    "Unhealthy": "سب لوگ باہر ورزش کم کریں۔ حساس افراد گھر کے اندر رہیں۔ باہر N95 ماسک پہنیں۔",
    "Very unhealthy": "باہر کی سرگرمیوں سے گریز کریں۔ کھڑکیاں بند رکھیں، ایئر پیوریفائر چلائیں، باہر جانا ضروری ہو تو N95 ماسک پہنیں۔ بچوں کو گھر کے اندر رکھیں۔",
    "Hazardous": "صحت کی ہنگامی صورتحال: کھڑکیاں بند کر کے گھر کے اندر رہیں، ایئر پیوریفائر استعمال کریں، باہر N95 ماسک پہنیں اور ہر قسم کی بیرونی ورزش سے پرہیز کریں۔ اکثر اسکول بند ہو جاتے ہیں۔",
}
CATS = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
# activity: (English name, Urdu name, [(icon, English, Urdu) for each of the 6 categories])
_ok, _lim, _no = "✅", "⚠️", "⛔"
ACTIVITIES = [
    ("🏃 Outdoor exercise", "🏃 باہر ورزش", [(_ok, "OK", "ٹھیک ہے"), (_ok, "OK", "ٹھیک ہے"), (_lim, "Take it easy", "کم کریں"),
                                             (_lim, "Shorten it", "مختصر کریں"), (_no, "Avoid", "پرہیز کریں"), (_no, "Avoid", "پرہیز کریں")]),
    ("🧒 Children playing outside", "🧒 بچوں کا باہر کھیلنا", [(_ok, "OK", "ٹھیک ہے"), (_ok, "OK", "ٹھیک ہے"), (_lim, "Limit", "محدود کریں"),
                                                              (_no, "Keep indoors", "اندر رکھیں"), (_no, "Keep indoors", "اندر رکھیں"), (_no, "Keep indoors", "اندر رکھیں")]),
    ("🪟 Opening windows", "🪟 کھڑکیاں کھولنا", [(_ok, "Open", "کھولیں"), (_ok, "Open", "کھولیں"), (_lim, "Briefly", "تھوڑی دیر"),
                                                (_lim, "Briefly", "تھوڑی دیر"), (_no, "Keep shut", "بند رکھیں"), (_no, "Keep shut", "بند رکھیں")]),
    ("😷 N95 mask outdoors", "😷 باہر N95 ماسک", [(_ok, "Not needed", "ضرورت نہیں"), (_ok, "Not needed", "ضرورت نہیں"), (_lim, "Sensitive groups", "حساس افراد"),
                                                  (_no, "Wear one", "ضرور پہنیں"), (_no, "Wear one", "ضرور پہنیں"), (_no, "Wear one", "ضرور پہنیں")]),
    ("💨 Air purifier indoors", "💨 گھر میں ایئر پیوریفائر", [(_ok, "Not needed", "ضرورت نہیں"), (_ok, "Not needed", "ضرورت نہیں"), (_lim, "Helpful", "مفید"),
                                                               (_lim, "Helpful", "مفید"), (_no, "Run it", "ضرور چلائیں"), (_no, "Run it", "ضرور چلائیں")]),
]


def secret(name):
    try:
        return st.secrets.get(name, "") or os.environ.get(name, "")
    except Exception:
        return os.environ.get(name, "")


def card(col, label, value, sub="", color=None, rtl_on=False):
    style = f"color:{color}" if color else ""
    rtl = " ur" if rtl_on else ""
    col.markdown(f"<div class='sg-card{rtl}'><div class='lbl'>{label}</div><div class='val' style='{style}'>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


BANDS = [(0, 50, "#00a65a"), (50, 100, "#e6b800"), (100, 150, "#ff8c00"), (150, 200, "#e0312b"), (200, 300, "#8f3f97"), (300, 500, "#7e0023")]
SCALE = []
for _lo, _hi, _c in BANDS:
    SCALE += [[_lo / 500, _c], [_hi / 500, _c]]
CBAR = dict(title="AQI", tickvals=[25, 75, 125, 175, 250, 400], ticktext=["Good", "Moderate", "Sensitive", "Unhealthy", "Very unhealthy", "Hazardous"])
NEW_PLOTLY = hasattr(go, "Scattermap")
MapTrace = go.Scattermap if NEW_PLOTLY else go.Scattermapbox
ChoroTrace = go.Choroplethmap if NEW_PLOTLY else go.Choroplethmapbox


def map_layout(lat, lon, zoom):
    m = dict(style="carto-darkmatter", center=dict(lat=lat, lon=lon), zoom=zoom)
    return {"map": m} if NEW_PLOTLY else {"mapbox": m}


# ===================== data loading (cached) =====================
@st.cache_resource(show_spinner="First run: training the models on the real Lahore data (about 1 minute)…")
def load_models():
    mdir = os.path.join(HERE, "models")
    if not os.path.exists(os.path.join(mdir, "interval_q10.joblib")):
        import train_model
        train_model.main(verbose=False)
    base, fire = {}, {}
    names = {"SVM_SVR": "SVM (SVR)", "ANN_MLP": "ANN (MLP)", "Random_Forest": "Random Forest", "Gradient_Boosting": "Gradient Boosting", "Decision_Tree": "Decision Tree", "KNN": "KNN"}
    for f, n in names.items():
        base[n] = joblib.load(os.path.join(mdir, f + ".joblib"))
        if os.path.exists(os.path.join(mdir, f + "_fires.joblib")):
            fire[n] = joblib.load(os.path.join(mdir, f + "_fires.joblib"))
    base["Persistence (baseline)"] = type("Persistence", (), {"predict": lambda self, X: np.asarray(X["aqi_today"], dtype=float)})(); return (base, fire, joblib.load(os.path.join(mdir, "interval_q10.joblib")), joblib.load(os.path.join(mdir, "interval_q90.joblib")),
            joblib.load(os.path.join(mdir, "hazard_classifier.joblib")))


@st.cache_data
def load_results():
    r = os.path.join(HERE, "results")
    fs = os.path.join(r, "model_scores_fires.csv")
    return (pd.read_csv(os.path.join(r, "model_scores.csv")), pd.read_csv(os.path.join(r, "test_predictions.csv"), parse_dates=["date"]),
            pd.read_csv(os.path.join(r, "daily_history.csv"), parse_dates=["date"]), json.load(open(os.path.join(r, "training_info.json"))),
            json.load(open(os.path.join(r, "model_card.json"))), pd.read_csv(fs) if os.path.exists(fs) else None)


@st.cache_data
def load_baseline(with_fires: bool):
    d = lambda f: os.path.join(HERE, "data", f)
    return typical_winter_day(d("lahore_pm25_aqi.csv"), d("lahore_weather_hourly.csv"), d("fires_daily.csv") if with_fires else None)


@st.cache_data(ttl=1800)
def fetch_weather(lat, lon):
    params = {"latitude": lat, "longitude": lon, "timezone": "Asia/Karachi", "past_days": 1, "forecast_days": 8,
              "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,wind_speed_10m,wind_direction_10m,surface_pressure,precipitation"}
    h = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=20).json()["hourly"]
    hourly = pd.DataFrame({"time": h["time"], "temp": h["temperature_2m"], "rh": h["relative_humidity_2m"], "dew": h["dew_point_2m"],
                           "wind": h["wind_speed_10m"], "wdir": h["wind_direction_10m"], "pres": h["surface_pressure"], "precip": h["precipitation"]})
    return hourly_to_daily(hourly), datetime.now(TZ).strftime("%H:%M")


@st.cache_data(ttl=600)
def fetch_current(lat, lon):
    """Live conditions right now (Open-Meteo 'current', refreshed every 10 minutes)."""
    params = {"latitude": lat, "longitude": lon, "timezone": "Asia/Karachi",
              "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m"}
    c = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=20).json()["current"]
    return {"temp": c["temperature_2m"], "feels": c["apparent_temperature"], "rh": c["relative_humidity_2m"],
            "wind": c["wind_speed_10m"], "time": c["time"][-5:]}


@st.cache_data(ttl=1800)
def fetch_cams(lat, lon, past_days=1):
    """CAMS PM2.5 (Open-Meteo air-quality API): last-24-hour AQI and daily AQI for past days."""
    params = {"latitude": lat, "longitude": lon, "timezone": "Asia/Karachi", "hourly": "pm2_5", "past_days": past_days, "forecast_days": 1}
    h = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=20).json()["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(h["time"]), "pm25": h["pm2_5"]}).dropna()
    now_h = pd.Timestamp(datetime.now(TZ).replace(tzinfo=None))
    last24 = df[(df.time <= now_h) & (df.time > now_h - pd.Timedelta(hours=24))]
    daily = df[df.time <= now_h].groupby(df.time.dt.normalize()).pm25.agg(["mean", "size"])
    daily = daily[daily["size"] >= 18]["mean"].apply(pm25_to_aqi).round()
    return {"aqi": round(pm25_to_aqi(float(last24.pm25.mean()))), "conc": round(float(last24.pm25.mean()), 1),
            "time": now_h.strftime("%H:%M"), "daily": daily}


@st.cache_data(ttl=1800)
def fetch_cams_hourly(lat, lon):
    """CAMS hourly PM2.5: yesterday to 3 days ahead, for the 48-hour curve and CAMS's own forecast for tomorrow."""
    params = {"latitude": lat, "longitude": lon, "timezone": "Asia/Karachi", "hourly": "pm2_5", "past_days": 1, "forecast_days": 3}
    h = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=20).json()["hourly"]
    return pd.DataFrame({"time": pd.to_datetime(h["time"]), "pm25": h["pm2_5"]}).dropna()


@st.cache_data(ttl=1800, show_spinner="Forecasting every city…")
def forecast_all_cities(model_key, day):
    """Tomorrow's forecast for every city: its own live CAMS AQI and weather, through the Lahore-trained model."""
    out = []
    for name, (la, lo_) in CITIES.items():
        try:
            wd, _ = fetch_weather(la, lo_)
            cm = fetch_cams(la, lo_, 1)
            x = feature_row(float(cm["aqi"]), wd.loc[day - pd.Timedelta(days=1)], wd.loc[day], day)
            p_ = float(np.clip(base_models[model_key].predict(x)[0], 0, 500))
            out.append({"city": name, "today": float(cm["aqi"]), "forecast": p_, "wind": float(wd.loc[day].wind_mean),
                        "tmin": float(wd.loc[day].temp_min)})
        except Exception:
            continue
    return pd.DataFrame(out)


@st.cache_data(ttl=1800)
def fetch_aqicn(token, lat, lon):
    j = requests.get(f"https://api.waqi.info/feed/geo:{lat};{lon}/", params={"token": token}, timeout=20).json()
    if j.get("status") != "ok":
        raise RuntimeError(str(j.get("data")))
    d = j["data"]
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    avg = next((x["avg"] for x in d.get("forecast", {}).get("daily", {}).get("pm25", []) if x.get("day") == today), None)
    cur = d.get("iaqi", {}).get("pm25", {}).get("v", d.get("aqi"))
    val = avg if avg is not None else cur
    return {"aqi": float(val), "station": d.get("city", {}).get("name", ""), "time": d.get("time", {}).get("s", "")}


@st.cache_data(ttl=900)
def fetch_stations(token, lat, lon):
    box = f"{lat - 0.3},{lon - 0.33},{lat + 0.3},{lon + 0.33}"
    j = requests.get("https://api.waqi.info/map/bounds/", params={"latlng": box, "token": token}, timeout=20).json()
    if j.get("status") != "ok":
        raise RuntimeError(str(j.get("data")))
    rows = []
    for s_ in j["data"]:
        try:
            rows.append({"name": s_["station"]["name"], "lat": float(s_["lat"]), "lon": float(s_["lon"]), "aqi": float(s_["aqi"]),
                         "time": s_["station"].get("time", "")})
        except (ValueError, TypeError, KeyError):
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600)
def fetch_fires(map_key, days=3):
    bbox = ",".join(str(v) for v in FIRE_BBOX)
    r = requests.get(f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/VIIRS_SNPP_NRT/{bbox}/{days}", timeout=40)
    txt = r.text.strip()
    if r.status_code != 200 or "acq_date" not in txt.split("\n")[0]:
        raise RuntimeError(txt[:150] or f"HTTP {r.status_code}")
    import io
    df = pd.read_csv(io.StringIO(txt))
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    return df


@st.cache_data(ttl=1800)
def fetch_grid(lat, lon):
    lats = np.round(np.linspace(lat - 0.22, lat + 0.22, 7), 3)
    lons = np.round(np.linspace(lon - 0.24, lon + 0.24, 7), 3)
    pts = [(a, b) for a in lats for b in lons]
    common = {"latitude": ",".join(str(p[0]) for p in pts), "longitude": ",".join(str(p[1]) for p in pts),
              "timezone": "Asia/Karachi", "past_days": 1, "forecast_days": 2}
    aq = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params={**common, "hourly": "pm2_5"}, timeout=40).json()
    wd = requests.get("https://api.open-meteo.com/v1/forecast", params={**common, "hourly": "wind_speed_10m,wind_direction_10m"}, timeout=40).json()
    aq, wd = (aq if isinstance(aq, list) else [aq]), (wd if isinstance(wd, list) else [wd])
    frames = []
    for (la, lo), r, w in zip(pts, aq, wd):
        d = pd.DataFrame({"time": pd.to_datetime(r["hourly"]["time"]), "pm25": r["hourly"]["pm2_5"]})
        d["pm25_24h"] = d.pm25.rolling(24, min_periods=6).mean()
        d = d.merge(pd.DataFrame({"time": pd.to_datetime(w["hourly"]["time"]), "wind": w["hourly"]["wind_speed_10m"],
                                  "wdir": w["hourly"]["wind_direction_10m"]}), on="time", how="left")
        d["lat"], d["lon"] = la, lo
        frames.append(d)
    g = pd.concat(frames).dropna(subset=["pm25_24h"])
    g["aqi"] = g.pm25_24h.apply(pm25_to_aqi).round()
    return g, float(lats[1] - lats[0]), float(lons[1] - lons[0])


def log_forecast(city, target, model, value, lo, hi, aqi_in, source):
    """Keep the first forecast made for each (city, target day, model): the honest day-ahead forecast."""
    row = pd.DataFrame([{"city": city, "target_date": target.strftime("%Y-%m-%d"), "model": model, "forecast": round(value, 1),
                         "lo": round(lo, 1), "hi": round(hi, 1), "aqi_input": round(aqi_in, 1), "input_source": source,
                         "made_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M")}])
    try:
        old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=row.columns)
        if ((old.city == city) & (old.target_date == row.target_date[0]) & (old.model == model)).any():
            return
        pd.concat([old, row]).to_csv(LOG, index=False)
    except Exception:
        pass                                               # read-only hosting: tracking is skipped


# ===================== sidebar =====================
base_models, fire_models, q10, q90, hazard_clf = load_models()
scores, test_preds, history, info, model_card, fire_scores = load_results()

st.sidebar.markdown(f"### 🌫️ {PROJECT['title']}")
city = st.sidebar.selectbox("City", list(CITIES), index=0,
                            help="Models are trained on Lahore. Other cities use the same models with their own live data (transfer, not validated).")
LAT, LON = CITIES[city]
model_name = st.sidebar.selectbox("Forecast model", list(base_models), index=list(base_models).index(info["best_model"]))
lang = st.sidebar.radio("Language / زبان", ["English", "اردو"], horizontal=True,
                        help="Urdu covers the Forecast page: headings, health advice and what to do.")
UR = lang == "اردو"


def T(key, **kw):
    return TXT[key][1 if UR else 0].format(**kw)


CITY_UR = {"Lahore": "لاہور", "Gujranwala": "گوجرانوالہ", "Faisalabad": "فیصل آباد", "Islamabad": "اسلام آباد", "Peshawar": "پشاور", "Multan": "ملتان", "Karachi": "کراچی"}


def city_name(c):
    return CITY_UR.get(c, c) if UR else c


def cat_name(c):
    return CAT_UR[c] if UR else c


if UR:
    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');
.ur {direction:rtl; text-align:right;}
.ur, .ur * {font-family:'Noto Nastaliq Urdu', serif; line-height:2.1;}
.ur .val {font-family:inherit; line-height:1.3;}
</style>""", unsafe_allow_html=True)


def head(text, level=3):
    """A heading that switches to right-to-left Nastaliq when Urdu is on."""
    st.markdown(f"<h{level} class='{'ur' if UR else ''}'>{text}</h{level}>", unsafe_allow_html=True)


with st.sidebar.expander("🔑 Optional data keys"):
    token = st.text_input("aqicn.org token (ground monitors)", value=secret("WAQI_TOKEN"), type="password",
                          help="Free from aqicn.org/data-platform/token. Without it, today's AQI comes from the CAMS model.")
    firms_key = st.text_input("NASA FIRMS MAP_KEY (crop fires)", value=secret("FIRMS_KEY"), type="password",
                              help="Free from firms.modaps.eosdis.nasa.gov/api/map_key. Adds live crop-fire counts and the fire map.")
st.sidebar.caption(f"Trained on {info['train_period']} · tested on {info['test_period']}")

now = datetime.now(TZ)
today_d, tomorrow_d = pd.Timestamp(now.date()), pd.Timestamp(now.date() + timedelta(days=1))

# ===================== live inputs (shared by all pages) =====================
status = {}
try:
    wx_daily, wx_time = fetch_weather(LAT, LON)
    wx_today, wx_tomorrow = wx_daily.loc[today_d], wx_daily.loc[tomorrow_d]
    status["Weather"] = f"✅ Open-Meteo forecast · {wx_time}"
except Exception as e:
    st.error(f"Could not load the weather forecast from Open-Meteo: {e}. Check your internet connection and press R to retry.")
    st.stop()
try:
    now_wx = fetch_current(LAT, LON)
    status["Now"] = f"🌡️ {now_wx['temp']:.1f} °C · {now_wx['time']}"
except Exception:
    now_wx = None

aqi_live, aqi_source = None, ""
if token:
    try:
        a = fetch_aqicn(token, LAT, LON)
        aqi_live, aqi_source = a["aqi"], f"ground monitor: {a['station']} ({a['time']})"
        status["Today's AQI"] = "✅ aqicn ground monitor"
    except Exception as e:
        st.sidebar.warning(f"aqicn token not working ({e}). Using the CAMS model instead.")
cams = None
try:
    cams = fetch_cams(LAT, LON, past_days=31)
    if aqi_live is None:
        aqi_live, aqi_source = cams["aqi"], f"CAMS model estimate (24-h mean PM2.5 {cams['conc']} µg/m³), {cams['time']}"
        status["Today's AQI"] = f"✅ CAMS model · {cams['time']}"
except Exception:
    status["Today's AQI"] = "⚠️ unavailable, enter by hand"

fires_now, fire_df = None, None
if firms_key:
    try:
        fire_df = fetch_fires(firms_key, 3)
        counts = fire_df.groupby(fire_df.acq_date.dt.normalize()).size()
        fires_now = fire_features_from_counts(counts, today_d)
        status["Crop fires"] = f"✅ NASA FIRMS · {int(fires_now['fires_3d'])} in 3 days"
    except Exception as e:
        st.sidebar.warning(f"NASA FIRMS key not working ({str(e)[:80]}).")
use_fires = fires_now is not None and model_name in fire_models

# ===================== forecast (shared) =====================
aqi_today = st.session_state.get("aqi_override")
if aqi_today is None:
    aqi_today = float(aqi_live) if aqi_live is not None else 250.0
X_base = feature_row(aqi_today, wx_today, wx_tomorrow, tomorrow_d)
X = feature_row(aqi_today, wx_today, wx_tomorrow, tomorrow_d, fires_now) if use_fires else X_base
model = fire_models[model_name] if use_fires else base_models[model_name]
pred = float(np.clip(model.predict(X)[0], 0, 500))
lo = float(np.clip(min(q10.predict(X_base)[0], pred), 0, 500))
hi = float(np.clip(max(q90.predict(X_base)[0], pred), 0, 500))
p_haz = float(hazard_clf.predict_proba(X_base)[0, 1])
cat, color = aqi_category(pred)
mae = float(scores.loc[scores.model == model_name, "MAE"].iloc[0])
log_forecast(city, tomorrow_d, model_name, pred, lo, hi, aqi_today, "manual" if "aqi_override" in st.session_state else aqi_source.split(" ")[0])


def header():
    badges = "".join(f"<span class='sg-badge'>{k}: {v}</span>" for k, v in status.items())
    st.markdown(f"""<div class='sg-header'><div class='sg-title'>🌫️ {'Lahore Smog Forecast' if city == 'Lahore' else f'Smog Forecast: {city}'}</div>
<p>{PROJECT['subtitle']} · {PROJECT['course']} · {PROJECT['student']}, {PROJECT['university']}</p>
<div class='sg-badges'>{badges}<span class='sg-badge'>Model: {model_name}{' + fires' if use_fires else ''}</span></div></div>""",
                unsafe_allow_html=True)


def footer():
    st.markdown(f"""<div class='sg-footer'>
<b>{PROJECT['title']}</b> · {PROJECT['student']} · {PROJECT['university']} · Supervisor: {PROJECT['supervisor']} · {PROJECT['year']}<br>
Data: US Embassy Lahore PM2.5 monitor (via aqicn.org) · Open-Meteo weather & CAMS air-quality model · NASA FIRMS active fires · World Air Quality Index project.<br>
Educational project, <b>not an official air-quality forecast</b>. Follow Punjab EPA and health-department advisories.</div>""", unsafe_allow_html=True)


# ===================== pages =====================
def smog_streak():
    """Consecutive recent days above 300 / above 200, from CAMS daily AQI (last 31 days)."""
    if cams is None or len(cams["daily"]) == 0:
        return None
    d = cams["daily"].sort_index()
    def run(th):
        n_ = 0
        for v in d.values[::-1]:
            if v > th:
                n_ += 1
            else:
                break
        return n_
    haz_days = d[d > HAZ]
    since = (today_d - haz_days.index.max()).days if len(haz_days) else None
    return run(HAZ), run(200), len(d), since


def page_forecast():
    if now_wx:
        head(f"{T('now', c=city_name(city))} · {now_wx['time']}")
        n = st.columns(4)
        n[0].metric(T("temp"), f"{now_wx['temp']:.1f} °C")
        low = float(wx_tomorrow.temp_min)
        risk = (("5 °C سے کم: اسموگ کا شدید خطرہ" if low < 5 else "5–8 °C: اسموگ کا بڑھا ہوا خطرہ" if low < 8 else "معتدل رات: کم خطرہ") if UR else
                ("below 5 °C: high smog risk" if low < 5 else "5–8 °C: raised smog risk" if low < 8 else "milder night: lower risk"))
        n[1].metric(T("low"), f"{low:.1f} °C", delta=risk, delta_color="off",
                    help="Lahore smog seasons 2019–2025: days with a low below 5 °C were Hazardous 55% of the time; days with a low of 5–8 °C, 41%.")
        n[2].metric(T("rh"), f"{now_wx['rh']:.0f}%")
        n[3].metric(T("wind"), f"{now_wx['wind']:.1f} km/h")

    s = smog_streak()
    if s:
        h_run, v_run, ndays, since = s
        if h_run:
            st.error(T("streak_h", c=city_name(city), n=h_run))
        elif v_run:
            st.warning(T("streak_v", c=city_name(city), n=v_run) + (T("streak_since", d=since) if since is not None else ""))
        else:
            st.success(T("streak_0", c=city_name(city), n=ndays) if since is None else T("streak_ok", c=city_name(city)) + T("streak_since", d=since))

    head(f"{T('tomorrow')} · {tomorrow_d.strftime('%A %d %B %Y')}")
    g, right = st.columns([1.05, 2])
    with g:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=pred, number=dict(font=dict(size=56, color=color)),
            title=dict(text=f"<b>{'متوقع AQI' if UR else 'Forecast AQI'}</b><br><span style='font-size:0.8em'>"
                            f"{T('range', a=round(lo), b=round(hi), m=round(mae))}</span>"),
            gauge=dict(axis=dict(range=[0, 500], tickvals=[0, 50, 100, 150, 200, 300, 500]),
                       bar=dict(color="rgba(255,255,255,0.9)", thickness=0.22),
                       steps=[dict(range=[a_, b_], color=c_) for a_, b_, c_ in BANDS],
                       threshold=dict(line=dict(color="#ffffff", width=3), thickness=0.9, value=hi))))
        gauge.update_layout(height=300, margin=dict(l=25, r=25, t=80, b=5))
        st.plotly_chart(gauge, width="stretch")
    pm_t = aqi_to_pm25(pred)
    cams_t = None
    try:
        ch = fetch_cams_hourly(LAT, LON)
        tm = ch[ch.time.dt.normalize() == tomorrow_d]
        if len(tm) >= 18:
            cams_t = round(pm25_to_aqi(float(tm.pm25.mean())))
    except Exception:
        ch = None
    with right:
        r1 = st.columns(2)
        card(r1[0], T("cat"), cat_name(cat), T("vs", d=pred - aqi_today, t=aqi_today), color, rtl_on=UR)
        card(r1[1], T("phaz"), f"{p_haz * 100:.0f}%", T("above"), rtl_on=UR)
        st.write("")
        r2 = st.columns(2)
        card(r2[0], T("cig"), f"🚬 ≈ {pm_t / CIG_UGM3:.0f}", T("cigsub") + f" · {pm_t:.0f} µg/m³", rtl_on=UR)
        if cams_t is not None:
            card(r2[1], T("cams"), f"{cams_t}", T("camssub", d=cams_t - pred), aqi_category(cams_t)[1], rtl_on=UR)
        else:
            card(r2[1], T("cams"), "–", "CAMS forecast unavailable", rtl_on=UR)
    st.caption("The white needle shows the forecast and the white tick the top of its 80% range. Cigarette equivalent: Berkeley Earth's rule of thumb, "
               "one day at 22 µg/m³ of PM2.5 ≈ one cigarette in health impact. CAMS is the Copernicus physics-based air-quality model, a "
               "different method from ours, so close agreement adds confidence.")

    icon, advice = HEALTH[cat]
    st.markdown(f"<div class='sg-advice {'ur' if UR else ''}' style='border-color:{color}'><b>{icon} {T('health')} ({cat_name(cat)})</b><br>"
                f"{HEALTH_UR[cat] if UR else advice}</div>", unsafe_allow_html=True)
    if pred > HAZ:
        st.error(T("alert", p=pred))

    head(T("todo"), 4)
    ci = CATS.index(cat)
    acts = st.columns(len(ACTIVITIES))
    for col_, (en, ur, rule) in zip(acts, ACTIVITIES):
        ic, a_en, a_ur = rule[ci]
        col_.markdown(f"<div class='sg-card {'ur' if UR else ''}' style='text-align:center;min-height:{150 if UR else 128}px'><div class='lbl'>{ur if UR else en}</div>"
                      f"<div style='font-size:1.7rem'>{ic}</div><div style='font-weight:600'>{a_ur if UR else a_en}</div></div>",
                      unsafe_allow_html=True)
    st.write("")

    w = st.columns(6 if use_fires else 5)
    w[0].metric("Wind tomorrow", f"{wx_tomorrow.wind_mean:.1f} km/h")
    w[1].metric("Calm hours", f"{int(wx_tomorrow.calm_hours)}")
    w[2].metric("Min temperature", f"{wx_tomorrow.temp_min:.1f} °C")
    w[3].metric("Humidity", f"{wx_tomorrow.rh_mean:.0f}%")
    w[4].metric("Rain", f"{wx_tomorrow.precip:.1f} mm")
    if use_fires:
        w[5].metric("Crop fires (3 days)", f"{int(fires_now['fires_3d'])}")

    with st.expander(f"Today's AQI input: {aqi_today:.0f} · source: {aqi_source or 'manual'}"):
        v = st.number_input("Override today's AQI (e.g. a value read from aqicn.org)", 0.0, 999.0, float(round(aqi_today)), 1.0)
        b1, b2 = st.columns(2)
        if b1.button("Use this value"):
            st.session_state["aqi_override"] = v; st.rerun()
        if b2.button("Back to live value"):
            st.session_state.pop("aqi_override", None); st.rerun()

    if ch is not None and len(ch):
        head(T("hours"))
        now_h = pd.Timestamp(datetime.now(TZ).replace(tzinfo=None)).floor("h")
        nx = ch[(ch.time >= now_h) & (ch.time < now_h + pd.Timedelta(hours=48))]
        if len(nx):
            fh = go.Figure()
            for (c_lo, c_hi), (_, _, c_) in zip([(0, 9), (9, 35.4), (35.4, 55.4), (55.4, 125.4), (125.4, 225.4), (225.4, 600)], BANDS):
                fh.add_hrect(y0=c_lo, y1=c_hi, fillcolor=c_, opacity=0.13, line_width=0, layer="below")
            pk = nx.loc[nx.pm25.idxmax()]
            fh.add_trace(go.Scatter(x=nx.time, y=nx.pm25, mode="lines+markers", line=dict(color="#e5e7eb", width=2),
                                    marker=dict(size=7, color=[aqi_category(pm25_to_aqi(v))[1] for v in nx.pm25]),
                                    hovertemplate="%{x|%a %H:%M}<br>PM2.5 %{y:.0f} µg/m³<extra></extra>", name="PM2.5"))
            fh.add_annotation(x=pk.time, y=pk.pm25, text=f"peak {pk.pm25:.0f} µg/m³, {pk.time:%a %H:%M}", showarrow=True, arrowhead=2, ay=-34)
            fh.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="PM2.5 (µg/m³)", showlegend=False,
                             yaxis_range=[0, max(260, float(nx.pm25.max()) * 1.2)])
            st.plotly_chart(fh, width="stretch")
            st.caption("Hourly PM2.5 from the CAMS model. Background colours are the AQI bands; AQI is defined for 24-hour averages, "
                       "so hourly colours are indicative. Smog usually peaks at night and early morning, when the air is calm and cold.")

    head(T("week"))
    rows, prev, prev_wx = [], aqi_today, wx_today
    for k in range(1, 8):
        d = today_d + pd.Timedelta(days=k)
        if d not in wx_daily.index or wx_daily.loc[d, "n_hours"] < 20:
            break
        wd = wx_daily.loc[d]
        xb = feature_row(prev, prev_wx, wd, d)
        p = float(np.clip(base_models[model_name].predict(xb)[0], 0, 500))
        l_, h_ = min(q10.predict(xb)[0], p), max(q90.predict(xb)[0], p)
        grow = np.sqrt(k)
        c_, col_ = aqi_category(p)
        rows.append({"day": d.strftime("%a %d %b"), "aqi": p, "lo": max(0, p - (p - l_) * grow), "hi": min(500, p + (h_ - p) * grow),
                     "category": c_, "color": col_, "wind": wd.wind_mean, "tmin": wd.temp_min, "rain": wd.precip})
        prev, prev_wx = p, wd
    f7 = pd.DataFrame(rows)
    fig7 = go.Figure(go.Bar(x=f7.day, y=f7.aqi, marker_color=f7.color, text=f7.aqi.round().astype(int), textposition="outside",
                            error_y=dict(type="data", symmetric=False, array=f7.hi - f7.aqi, arrayminus=f7.aqi - f7.lo, color="gray"),
                            customdata=np.stack([f7.category, f7.wind.round(1), f7.tmin.round(1), f7.rain.round(1), f7.lo.round(), f7.hi.round()], axis=1),
                            hovertemplate="<b>%{x}</b><br>AQI %{y:.0f} (%{customdata[4]}–%{customdata[5]}) · %{customdata[0]}<br>"
                                          "Wind %{customdata[1]} km/h · min %{customdata[2]} °C · rain %{customdata[3]} mm<extra></extra>"))
    fig7.add_hline(y=HAZ, line_dash="dash", line_color="#7e0023", annotation_text="Hazardous (300)")
    fig7.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Forecast AQI", yaxis_range=[0, 560])
    st.plotly_chart(fig7, width="stretch")
    st.caption("Each day feeds the next (recursive forecast), so the 80% ranges widen further ahead. Uses the Open-Meteo 7-day weather forecast.")
    out = f7.assign(city=city, model=model_name, made_at=datetime.now(TZ).strftime("%Y-%m-%d %H:%M"),
                    cigarettes=[round(aqi_to_pm25(a_) / CIG_UGM3, 1) for a_ in f7.aqi])
    out = out[["city", "day", "aqi", "lo", "hi", "category", "cigarettes", "wind", "tmin", "rain", "model", "made_at"]].round(1)
    d1, d2 = st.columns([1, 3])
    d1.download_button("⬇️ Download forecast (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"{city}_smog_forecast_{tomorrow_d:%Y-%m-%d}.csv", mime="text/csv")
    d2.caption("Opens in Excel. To save any chart as a picture, hover over it and click the camera icon.")

    head(T("whatif"))
    a, b = st.columns(2)
    wi = wx_tomorrow.copy()
    with a:
        wi_aqi = st.slider("Today's AQI", 0, 600, int(aqi_today))
        wi["wind_mean"] = st.slider("Mean wind (km/h)", 0.0, 25.0, float(round(wx_tomorrow.wind_mean, 1)), 0.5)
        wi["wind_night"] = wi["wind_mean"] * (wx_tomorrow.wind_night / wx_tomorrow.wind_mean if wx_tomorrow.wind_mean else 1)
        wi["calm_hours"] = st.slider("Calm hours", 0, 24, int(wx_tomorrow.calm_hours))
    with b:
        wi["temp_min"] = st.slider("Minimum temperature (°C)", -2.0, 35.0, float(round(wx_tomorrow.temp_min, 1)), 0.5)
        wi["rh_mean"] = st.slider("Mean humidity (%)", 10.0, 100.0, float(round(wx_tomorrow.rh_mean)), 1.0)
        wi["precip"] = st.slider("Rain (mm)", 0.0, 40.0, float(round(wx_tomorrow.precip, 1)), 0.5)
    xw = feature_row(wi_aqi, wx_today, wi, tomorrow_d)
    pw = float(np.clip(base_models[model_name].predict(xw)[0], 0, 500))
    cw, colw = aqi_category(pw)
    st.markdown(f"**What-if forecast:** AQI **{pw:.0f}** · <span style='color:{colw};font-weight:600'>{cw}</span> · "
                f"hazardous chance **{hazard_clf.predict_proba(xw)[0, 1] * 100:.0f}%**", unsafe_allow_html=True)


def page_cities():
    st.subheader(f"Tomorrow in {len(CITIES)} cities · {tomorrow_d:%A %d %B}")
    df = forecast_all_cities(model_name, tomorrow_d)
    if df.empty:
        st.warning("Could not load live data for the cities right now. Press R to retry.")
        return
    df = df.sort_values("forecast", ascending=True)
    worst = df.iloc[-1]
    st.markdown(f"**Worst air tomorrow: {worst.city}**, forecast AQI {worst.forecast:.0f} ({aqi_category(worst.forecast)[0]}).")
    fig = go.Figure(go.Bar(
        y=df.city, x=df.forecast, orientation="h", marker_color=[aqi_category(v)[1] for v in df.forecast],
        marker_line=dict(color=["#ffffff" if c_ == city else "rgba(0,0,0,0)" for c_ in df.city], width=3),
        text=[f"{v:.0f} · {aqi_category(v)[0]}" for v in df.forecast], textposition="inside", insidetextanchor="end",
        textfont=dict(color="#ffffff"),
        customdata=np.stack([df.today, df.wind.round(1), df.tmin.round(1)], axis=1),
        hovertemplate="<b>%{y}</b><br>Tomorrow AQI %{x:.0f}<br>Today %{customdata[0]:.0f} · wind %{customdata[1]} km/h · "
                      "min %{customdata[2]} °C<extra></extra>"))
    fig.add_vline(x=HAZ, line_dash="dash", line_color="#9ca3af", annotation_text="Hazardous (300)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(title="Forecast AQI for tomorrow", range=[0, 560]))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df.sort_values("forecast", ascending=False).rename(columns={
        "city": "City", "today": "Today's AQI (CAMS)", "forecast": "Tomorrow (forecast)", "wind": "Wind tomorrow (km/h)",
        "tmin": "Min temp tomorrow (°C)"}).round(1), hide_index=True, width="stretch")
    st.caption(f"Each city uses its own live CAMS air quality and Open-Meteo weather, run through the {model_name} model. The models were "
               "trained on Lahore only, so other cities are an untested transfer: treat their numbers as indicative. The selected city is outlined.")


def page_maps():
    t1, t2, t3 = st.tabs(["🌬️ Wind + smog animation", "📍 Monitoring stations", "🔥 Crop fires"])
    with t1:
        st.markdown("**How to read it:** each coloured square (~7 km) shows the air quality there: 🟩 Good · 🟨 Moderate · 🟧 Sensitive · "
                    "🟥 Unhealthy · 🟪 Very unhealthy · 🟫 Hazardous. White arrows point where the wind blows (longer = stronger). "
                    "Press **▶ Play** under the map: calm air lets smog build up, wind clears it. Hover a square for its exact AQI.")
        try:
            grid, dlat, dlon = fetch_grid(LAT, LON)
            step_h = 3 if st.radio("Step", ["Every 3 hours", "Every hour"], horizontal=True, label_visibility="collapsed").startswith("Every 3") else 1
            times = [t for t in sorted(grid.time.unique()) if pd.Timestamp(t).hour % step_h == 0]
            now_h = pd.Timestamp(datetime.now(TZ).replace(tzinfo=None)).floor("h")
            start = int(np.argmin([abs((pd.Timestamp(t) - now_h).total_seconds()) for t in times]))
            cells = grid[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
            cells["id"] = cells.index.astype(str)
            geo = {"type": "FeatureCollection", "features": [{"type": "Feature", "id": r.id, "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
                [r.lon - dlon / 2, r.lat - dlat / 2], [r.lon + dlon / 2, r.lat - dlat / 2], [r.lon + dlon / 2, r.lat + dlat / 2],
                [r.lon - dlon / 2, r.lat + dlat / 2], [r.lon - dlon / 2, r.lat - dlat / 2]]]}} for r in cells.itertuples()]}
            grid = grid.merge(cells, on=["lat", "lon"])

            def layers(t):
                d = grid[grid.time == t].sort_values("id")
                tiles = ChoroTrace(geojson=geo, locations=d.id, z=d.aqi, zmin=0, zmax=500, colorscale=SCALE, colorbar=CBAR,
                                   marker=dict(opacity=0.65, line=dict(width=0.5, color="#0b0b0f")),
                                   customdata=np.stack([d.aqi, d.wind.round(0), d.aqi.apply(lambda v: aqi_category(v)[0])], axis=1),
                                   hovertemplate="AQI %{customdata[0]:.0f} · %{customdata[2]}<br>Wind %{customdata[1]} km/h<extra></extra>")
                la_, lo_, hl, ho = [], [], [], []
                for r in d.itertuples():
                    if pd.isna(r.wind):
                        continue
                    ang = np.radians((r.wdir + 180) % 360)
                    k = 0.15 + min(r.wind, 20) / 20 * 0.35
                    a0, b0 = r.lat - np.cos(ang) * dlat * k / 2, r.lon - np.sin(ang) * dlon * k / 2
                    a1, b1 = a0 + np.cos(ang) * dlat * k, b0 + np.sin(ang) * dlon * k
                    la_ += [a0, a1, None]; lo_ += [b0, b1, None]; hl.append(a1); ho.append(b1)
                return [tiles, MapTrace(lat=la_, lon=lo_, mode="lines", line=dict(width=3, color="white"), hoverinfo="skip"),
                        MapTrace(lat=hl, lon=ho, mode="markers", marker=dict(size=9, color="white"), hoverinfo="skip")]

            labels = [pd.Timestamp(t).strftime("%a %d %b, %H:00") for t in times]
            fig = go.Figure(data=layers(times[start]), frames=[go.Frame(data=layers(t), name=l, traces=[0, 1, 2]) for t, l in zip(times, labels)])
            fig.update_layout(**map_layout(LAT, LON, 9.3), height=660, showlegend=False, margin=dict(l=0, r=0, t=10, b=110),
                              updatemenus=[dict(type="buttons", x=0, y=-0.03, xanchor="left", yanchor="top", direction="left", buttons=[
                                  dict(label="▶ Play", method="animate", args=[None, {"frame": {"duration": 700, "redraw": True}, "fromcurrent": True}]),
                                  dict(label="⏸ Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}])])],
                              sliders=[dict(active=start, x=0.18, len=0.8, y=-0.02, yanchor="top", currentvalue=dict(prefix="Showing: ", font=dict(size=15)),
                                            steps=[dict(label=l, method="animate", args=[[l], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}])
                                                   for l in labels])])
            now_d = grid[grid.time == times[start]]
            c1, c2, c3 = st.columns(3)
            card(c1, "City-average AQI now", f"{now_d.aqi.mean():.0f}", aqi_category(now_d.aqi.mean())[0], aqi_category(now_d.aqi.mean())[1])
            card(c2, "Worst area now", f"{now_d.aqi.max():.0f}", aqi_category(now_d.aqi.max())[0], aqi_category(now_d.aqi.max())[1])
            card(c3, "Mean wind now", f"{now_d.wind.mean():.1f} km/h", "calm < 5 km/h")
            st.plotly_chart(fig, width="stretch")
            cty = grid.groupby("time").agg(aqi=("aqi", "mean"), wind=("wind", "mean"))
            figc = go.Figure([go.Scatter(x=cty.index, y=cty.aqi, name="City-average AQI", line=dict(color="#8f3f97", width=3)),
                              go.Scatter(x=cty.index, y=cty.wind, name="Mean wind (km/h)", yaxis="y2", line=dict(color="#2563eb", dash="dot"))])
            figc.add_vline(x=now_h, line_dash="dot", annotation_text="now")
            figc.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(title="AQI"),
                               yaxis2=dict(title="Wind km/h", overlaying="y", side="right"), legend=dict(orientation="h", y=1.15))
            st.plotly_chart(figc, width="stretch")
            st.caption("Source: CAMS air-quality model via Open-Meteo (~10 km resolution): the regional pattern, not street-level hotspots; "
                       "often lower than ground monitors in heavy smog.")
        except Exception as e:
            st.warning(f"Could not draw the wind + smog map: {e}")
    with t2:
        shown = False
        if token:
            try:
                stn = fetch_stations(token, LAT, LON)
                if not stn.empty:
                    stn["category"] = stn.aqi.apply(lambda v: aqi_category(v)[0])
                    fig_s = go.Figure(MapTrace(lat=stn.lat, lon=stn.lon, mode="markers", marker=dict(size=24, color=stn.aqi, cmin=0, cmax=500,
                                               colorscale=SCALE, colorbar=CBAR), text=stn.aqi.round().astype(int).astype(str),
                                               customdata=np.stack([stn.name, stn.category, stn.time], axis=1),
                                               hovertemplate="<b>%{customdata[0]}</b><br>AQI %{text} · %{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
                    fig_s.update_layout(**map_layout(LAT, LON, 10), height=560, margin=dict(l=0, r=0, t=10, b=0))
                    st.plotly_chart(fig_s, width="stretch")
                    st.dataframe(stn.sort_values("aqi", ascending=False)[["name", "aqi", "category", "time"]].reset_index(drop=True), width="stretch")
                    shown = True
            except Exception as e:
                st.warning(f"Could not load stations from aqicn.org ({e}).")
        if not shown:
            url = f"https://aqicn.org/map/{city.lower()}/#@g/{LAT}/{LON}/11z"
            st.caption("Live ground monitoring stations from the World Air Quality Index project. If the map opens zoomed out, drag it to "
                       f"Pakistan and zoom in on {city}. Add an aqicn.org token (sidebar → Optional data keys) to draw them in your own map with a table.")
            if hasattr(st, "iframe"):
                st.iframe(url, height=650)
            else:
                import streamlit.components.v1 as components
                components.iframe(url, height=650, scrolling=True)
            st.link_button("Open the live stations map in a new tab", url)
    with t3:
        if fire_df is None:
            st.info("Add a free NASA FIRMS MAP_KEY (sidebar → Optional data keys) to see live crop fires across Punjab. "
                    "Get one at firms.modaps.eosdis.nasa.gov/api/map_key (enter your email; the key arrives by email).")
        elif fire_df.empty:
            st.success("No active fires detected over Punjab in the last 3 days.")
        else:
            fd = fire_df.copy()
            fd["day"] = fd.acq_date.dt.strftime("%a %d %b")
            figf = go.Figure([MapTrace(lat=g_.latitude, lon=g_.longitude, mode="markers", name=dname,
                                       marker=dict(size=7, color=c_, opacity=0.8), hovertemplate=f"Fire detected {dname}<extra></extra>")
                              for (dname, g_), c_ in zip(fd.groupby("day", sort=False), ["#fbbf24", "#f97316", "#dc2626", "#7f1d1d"])])
            figf.add_trace(MapTrace(lat=[LAT], lon=[LON], mode="markers", marker=dict(size=16, color="white"), name=city))
            figf.update_layout(**map_layout(31.0, 74.2, 6.3), height=560, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.02))
            st.plotly_chart(figf, width="stretch")
            st.caption(f"{len(fd)} active-fire detections in the last 3 days over the Punjab stubble-burning belt (NASA FIRMS, VIIRS satellite). "
                       "Smoke from these fires drifts into Lahore, especially in October–November with north-westerly winds.")


def page_explain():
    st.subheader("Why this forecast? (explainable AI)")
    st.caption("Shapley values over feature groups: how much each factor pushes tomorrow's AQI up (red) or down (green) compared with a "
               "typical smog-season day. The bars add up exactly from the typical day to the forecast.")
    try:
        sh = group_shapley(model, X, load_baseline(use_fires))
        vals = sorted(sh["values"].items(), key=lambda kv: -abs(kv[1]))
        fig = go.Figure(go.Waterfall(orientation="h", measure=["absolute"] + ["relative"] * len(vals) + ["total"],
                                     y=["Typical winter day"] + [k for k, _ in vals] + ["Tomorrow's forecast"],
                                     x=[sh["base"]] + [v for _, v in vals] + [0],
                                     text=[f"{sh['base']:.0f}"] + [f"{v:+.0f}" for _, v in vals] + [f"{pred:.0f}"], textposition="outside",
                                     increasing=dict(marker_color="#e0312b"), decreasing=dict(marker_color="#00a65a"),
                                     totals=dict(marker_color="#8f3f97"), connector=dict(line=dict(color="gray", width=1))))
        fig.update_layout(height=440, margin=dict(l=10, r=40, t=10, b=10), yaxis=dict(autorange="reversed"), xaxis_title="AQI")
        st.plotly_chart(fig, width="stretch")
        up = [k for k, v in vals if v > 3][:2]; down = [k for k, v in vals if v < -3][:2]
        msg = ([f"pushing smog **up**: {', '.join(up)}"] if up else []) + ([f"pulling it **down**: {', '.join(down)}"] if down else [])
        if msg:
            st.info("Main factors " + "; ".join(msg) + ".")
    except Exception as e:
        st.warning(f"Could not compute the explanation: {e}")
    st.subheader("What every model forecasts for tomorrow")
    allp = {n: float(np.clip(m.predict(X_base)[0], 0, 500)) for n, m in base_models.items()}
    s = pd.Series(allp).sort_values()
    figm = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=[aqi_category(v)[1] for v in s.values],
                            text=s.round().astype(int), textposition="outside"))
    figm.add_vrect(x0=lo, x1=hi, fillcolor="gray", opacity=0.12, line_width=0, annotation_text="80% range", annotation_position="top left")
    figm.update_layout(height=320, margin=dict(l=10, r=30, t=30, b=10), xaxis_title="Forecast AQI", xaxis_range=[0, max(520, s.max() + 60)])
    st.plotly_chart(figm, width="stretch")
    st.caption(f"Models agree within {s.max() - s.min():.0f} AQI points. Close agreement = more confidence.")


def page_performance():
    st.subheader("Test-set performance (Jan 2024 – Feb 2025, never seen in training)")
    sc = scores.sort_values("MAE").reset_index(drop=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(sc, width="stretch", hide_index=True)
        ev = model_card["evaluation"]
        st.markdown(f"- Best model **{ev['best_model_test']['model']}** cuts error by **{ev['improvement_over_baseline_pct']}%** vs the persistence baseline.\n"
                    f"- 80% prediction interval: covers **{ev['interval_80pct_coverage'] * 100:.0f}%** of test days (target 80%), "
                    f"mean width {ev['interval_mean_width']:.0f} AQI.\n"
                    f"- Hazardous-day warning (Random Forest): caught **{ev['hazard_classifier']['caught']} of {ev['hazard_classifier']['hazardous_test_days']}** "
                    f"hazardous days (recall {ev['hazard_classifier']['recall']}, precision {ev['hazard_classifier']['precision']}, "
                    f"ROC-AUC {ev['hazard_classifier']['roc_auc']}).")
        if fire_scores is not None:
            st.markdown("**With NASA crop-fire features:**")
            st.dataframe(fire_scores.sort_values("MAE"), width="stretch", hide_index=True)
    with c2:
        figb = go.Figure(go.Bar(x=sc.MAE, y=sc.model, orientation="h", text=sc.MAE, textposition="outside",
                                marker_color=["#8f3f97" if i == 0 else ("#9ca3af" if "Persistence" in m else "#c4b5fd") for i, m in enumerate(sc.model)]))
        figb.update_layout(height=320, margin=dict(l=10, r=30, t=10, b=10), xaxis_title="Mean absolute error (AQI), lower is better",
                           yaxis=dict(autorange="reversed"))
        st.plotly_chart(figb, width="stretch")
    pick = st.selectbox("Model to plot", [c for c in test_preds.columns if c not in ("date", "actual", "interval_lo", "interval_hi")],
                        index=[c for c in test_preds.columns if c not in ("date", "actual", "interval_lo", "interval_hi")].index(info["best_model"]))
    tp = test_preds
    fig2 = go.Figure([go.Scatter(x=tp.date, y=tp.interval_hi, line=dict(width=0), showlegend=False, hoverinfo="skip"),
                      go.Scatter(x=tp.date, y=tp.interval_lo, fill="tonexty", fillcolor="rgba(143,63,151,0.15)", line=dict(width=0), name="80% interval"),
                      go.Scatter(x=tp.date, y=tp.actual, name="Actual", line=dict(color="#111827")),
                      go.Scatter(x=tp.date, y=tp[pick], name=pick, line=dict(color="#e0312b"))])
    fig2.add_hline(y=HAZ, line_dash="dash", line_color="#7e0023")
    fig2.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="PM2.5 AQI", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig2, width="stretch")

    st.subheader("Live tracker: forecasts vs what actually happened")
    st.caption("Every time the dashboard is opened, tomorrow's forecast is saved (first forecast per day). Once that day has passed, it is "
               "compared with the CAMS daily AQI for the city. Open the dashboard daily to build up the record.")
    if not os.path.exists(LOG):
        st.info("No forecasts logged yet; one is saved each time you open the dashboard.")
        return
    lg = pd.read_csv(LOG)
    lg = lg[(lg.city == city) & (lg.model == model_name)].copy()
    lg["target_date"] = pd.to_datetime(lg.target_date)
    if cams is not None:
        lg["actual (CAMS)"] = lg.target_date.map(cams["daily"])
    else:
        lg["actual (CAMS)"] = np.nan
    done = lg.dropna(subset=["actual (CAMS)"])
    c1, c2, c3 = st.columns(3)
    card(c1, "Forecasts logged", f"{len(lg)}", f"{city} · {model_name}")
    card(c2, "Days verified", f"{len(done)}", "target day has passed")
    if len(done):
        err = (done.forecast - done["actual (CAMS)"]).abs()
        inside = ((done["actual (CAMS)"] >= done.lo) & (done["actual (CAMS)"] <= done.hi)).mean()
        card(c3, "Live mean error", f"± {err.mean():.0f}", f"{inside * 100:.0f}% inside the 80% range")
        figt = go.Figure([go.Scatter(x=done.target_date, y=done.forecast, name="Forecast (made the day before)", mode="lines+markers",
                                     error_y=dict(type="data", symmetric=False, array=done.hi - done.forecast, arrayminus=done.forecast - done.lo)),
                          go.Scatter(x=done.target_date, y=done["actual (CAMS)"], name="Actual (CAMS)", mode="lines+markers")])
        figt.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="AQI", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(figt, width="stretch")
    else:
        card(c3, "Live mean error", "–", "available from tomorrow")
    st.dataframe(lg.sort_values("target_date", ascending=False), width="stretch", hide_index=True)
    st.caption("Note: the models were trained on a ground monitor; CAMS is a model estimate, so part of any difference is the data source itself.")


def page_trends():
    st.subheader("Every day, 2019–2025: the smog season glows dark red at both ends of every year")
    h = history.assign(year=history.date.dt.year, doy=history.date.dt.dayofyear)
    years = sorted(h.year.unique())
    z = h.pivot_table(index="year", columns="doy", values="aqi").reindex(index=years, columns=range(1, 367))
    dates = [[(pd.Timestamp(y_, 1, 1) + pd.Timedelta(days=d_ - 1)).strftime("%d %b %Y") for d_ in range(1, 367)] for y_ in years]
    starts = [pd.Timestamp(2001, mo, 1).dayofyear for mo in range(1, 13)]
    figc = go.Figure(go.Heatmap(z=z.values, x=list(range(1, 367)), y=[str(y_) for y_ in years], customdata=dates,
                                colorscale=SCALE, zmin=0, zmax=500, colorbar=CBAR, xgap=0, ygap=3, hoverongaps=False,
                                hovertemplate="%{customdata}<br>AQI %{z:.0f}<extra></extra>"))
    figc.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis=dict(tickvals=starts, ticktext=[pd.Timestamp(2001, mo, 1).strftime("%b") for mo in range(1, 13)]),
                       yaxis=dict(autorange="reversed"))
    st.plotly_chart(figc, width="stretch")
    st.caption("One thin stripe per day, coloured by its daily AQI. Gaps are days with no valid monitor reading.")

    st.subheader("Lahore daily AQI, 2019–2025 (US Embassy monitor)")
    fig = go.Figure(go.Scatter(x=history.date, y=history.aqi, mode="lines", line=dict(width=1, color="#8f3f97"), name="Daily AQI"))
    fig.add_hline(y=HAZ, line_dash="dash", line_color="#7e0023", annotation_text="Hazardous (300)")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="PM2.5 AQI")
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Smog season: average AQI by month**")
        m = history.assign(month=history.date.dt.month).groupby("month").aqi.mean()
        figm = go.Figure(go.Bar(x=[pd.Timestamp(2000, i, 1).strftime("%b") for i in m.index], y=m.values,
                                marker_color=[aqi_category(v)[1] for v in m.values], text=m.round().astype(int), textposition="outside"))
        figm.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 380])
        st.plotly_chart(figm, width="stretch")
    with c2:
        st.markdown("**Is Lahore's smog getting better or worse? (Nov–Jan each winter)**")
        h = history.copy()
        h["season"] = np.where(h.date.dt.month >= 7, h.date.dt.year, h.date.dt.year - 1)
        win = h[h.date.dt.month.isin([11, 12, 1])].groupby("season").agg(mean_aqi=("aqi", "mean"), days=("aqi", "size"),
                                                                         hazardous=("aqi", lambda s_: (s_ > HAZ).mean() * 100))
        win = win[win.days >= 45]
        win.index = [f"{y}–{str(y + 1)[-2:]}" for y in win.index]
        figy = go.Figure([go.Bar(x=win.index, y=win.mean_aqi, name="Mean AQI", marker_color="#8f3f97", text=win.mean_aqi.round().astype(int), textposition="outside"),
                          go.Scatter(x=win.index, y=win.hazardous, name="% hazardous days", yaxis="y2", mode="lines+markers", line=dict(color="#7e0023"))])
        figy.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(title="Mean AQI", range=[0, 420]),
                           yaxis2=dict(title="% hazardous", overlaying="y", side="right", range=[0, 100]), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(figy, width="stretch")
    st.markdown("**Monthly average AQI, one line per year**")
    yr = history.assign(year=history.date.dt.year, month=history.date.dt.month).groupby(["year", "month"]).aqi.mean().reset_index()
    months = [pd.Timestamp(2000, mo, 1).strftime("%b") for mo in range(1, 13)]
    figl = go.Figure([go.Scatter(x=[months[mo - 1] for mo in g_.month], y=g_.aqi, name=str(y_), mode="lines+markers") for y_, g_ in yr.groupby("year")])
    figl.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Monthly mean AQI", xaxis=dict(categoryorder="array", categoryarray=months))
    st.plotly_chart(figl, width="stretch")


def page_about():
    st.subheader("About this project")
    st.markdown(f"""
**{PROJECT['title']}**: {PROJECT['subtitle']}.
{PROJECT['course']} · **{PROJECT['student']}** · {PROJECT['university']} · Supervisor: {PROJECT['supervisor']}

Lahore regularly ranks among the most polluted cities in the world. Each winter, cold calm air, temperature inversions, vehicle and
industrial emissions, and smoke from crop-stubble burning trap fine particles (PM2.5) near the ground. This project trains machine-learning
models on six years of real monitor and weather data to forecast **tomorrow's air quality** and warn of **hazardous days**, and serves them
in this live dashboard.""")
    st.markdown("**Method**")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f5f3ff", fontname="Helvetica", fontsize=11];
      a [label="US Embassy PM2.5\\n(aqicn.org)"]; b [label="Open-Meteo\\nhourly weather"]; f [label="NASA FIRMS\\ncrop fires (optional)"];
      c [label="Cleaning\\n(sensor errors)"]; d [label="Features\\nlags · weather · season"]; e [label="Chronological split\\ntrain 2019–23 · test 2024–25"];
      m [label="Models\\nSVM · ANN · Random Forest · Gradient Boosting\\n+ quantile intervals"]; v [label="Evaluation\\nMAE · R² · recall · coverage"];
      x [label="Explainability\\nShapley values"]; l [label="Live dashboard\\nforecast · maps · tracker", fillcolor="#fde68a"];
      a->c; b->d; f->d; c->d; d->e; e->m; m->v; m->x; v->l; x->l; }""")
    st.subheader("Model card")
    mc = model_card
    ev = mc["evaluation"]
    st.markdown(f"""
| | |
|---|---|
| **Model** | {mc['model_name']} (trained {mc['trained_on']}) |
| **Task** | {mc['task']} |
| **Intended use** | {mc['intended_use']} |
| **Not intended for** | {mc['not_intended_for']} |
| **Air-quality data** | {mc['training_data']['air_quality']} |
| **Weather data** | {mc['training_data']['weather']} |
| **Fire data** | {mc['training_data']['fires']} |
| **Features** | {mc['features']} |
| **Evaluation** | {ev['split']}; {ev['tuning']} |
| **Test results** | MAE {ev['best_model_test']['MAE']} · RMSE {ev['best_model_test']['RMSE']} · R² {ev['best_model_test']['R2']} ({ev['improvement_over_baseline_pct']}% better than persistence, MAE {ev['persistence_baseline_test']['MAE']}) |
| **Uncertainty** | 80% interval covers {ev['interval_80pct_coverage'] * 100:.0f}% of test days (slightly narrow if below 80%); mean width {ev['interval_mean_width']:.0f} AQI |
| **Hazard warning** | recall {ev['hazard_classifier']['recall']} · precision {ev['hazard_classifier']['precision']} · F1 {ev['hazard_classifier']['f1']} · ROC-AUC {ev['hazard_classifier']['roc_auc']} |
| **Ethics** | {mc['ethics']} |
""")
    st.markdown("**Known limitations**\n" + "\n".join(f"- {x}" for x in mc["limitations"]))
    st.subheader("Data sources")
    st.markdown("""
- **Air quality (training):** US Embassy Lahore reference PM2.5 monitor (US EPA / State Department), daily AQI via the World Air Quality Index project (aqicn.org).
- **Weather:** Open-Meteo: historical reanalysis (training) and forecast API (live).
- **Live air quality:** Copernicus Atmosphere Monitoring Service (CAMS) via Open-Meteo; optional aqicn.org ground monitors.
- **Crop fires:** NASA FIRMS (VIIRS active fires), optional.
- **Software:** Python, pandas, scikit-learn, Plotly, Streamlit.""")


# ===================== navigation =====================
PAGES = [st.Page(page_forecast, title="Forecast", icon="🏠", url_path="forecast", default=True),
         st.Page(page_cities, title="Compare cities", icon="🏙️", url_path="cities"),
         st.Page(page_maps, title="Maps", icon="🗺️", url_path="maps"),
         st.Page(page_explain, title="Explain the forecast", icon="🧠", url_path="explain"),
         st.Page(page_performance, title="Model performance", icon="📈", url_path="performance"),
         st.Page(page_trends, title="Trends 2019–2025", icon="📊", url_path="trends"),
         st.Page(page_about, title="About & model card", icon="📄", url_path="about")]
header()
if os.environ.get("SMOG_RENDER_ALL"):            # used by the offline test to render every page
    for p in (page_forecast, page_cities, page_maps, page_explain, page_performance, page_trends, page_about):
        p()
else:
    st.navigation(PAGES, position="sidebar").run()
footer()
