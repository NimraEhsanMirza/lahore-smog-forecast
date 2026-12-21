"""Download daily crop-fire counts for the Punjab stubble-burning belt from NASA FIRMS (VIIRS satellite).

1. Get a free MAP_KEY:  https://firms.modaps.eosdis.nasa.gov/api/map_key/  (enter your email; the key arrives by email)
2. Run:                 python fetch_fires.py YOUR_MAP_KEY
3. Then retrain:        python train_model.py

Creates data/fires_daily.csv with one row per day: date, fires (number of active-fire detections in the box).
About 220 requests are made (10 days each); FIRMS allows plenty, but the download takes a few minutes.
"""
import io, os, sys, time
import pandas as pd
import requests
from features import FIRE_BBOX

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "fires_daily.csv")
START, END = pd.Timestamp("2019-05-01"), pd.Timestamp("2025-02-28")
SOURCES = ["VIIRS_SNPP_SP", "VIIRS_SNPP_NRT"]          # standard (archive) first, near-real-time as fallback
URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{bbox}/{days}/{date}"


def fetch_chunk(key, start, days=10):
    bbox = ",".join(str(v) for v in FIRE_BBOX)
    for src in SOURCES:
        r = requests.get(URL.format(key=key, src=src, bbox=bbox, days=days, date=start.strftime("%Y-%m-%d")), timeout=60)
        txt = r.text.strip()
        if r.status_code != 200 or txt.lower().startswith(("invalid", "error")) or "acq_date" not in txt.split("\n")[0]:
            continue
        df = pd.read_csv(io.StringIO(txt))
        return df, src
    raise RuntimeError(f"No data for {start.date()} (last response: {txt[:120]})")


def main(key):
    counts, d, n = {}, START, 0
    while d <= END:
        try:
            df, src = fetch_chunk(key, d)
            for day, k in df.groupby("acq_date").size().items():
                counts[pd.Timestamp(day)] = int(k)
            n += 1
            print(f"{d.date()} +10 days: {len(df):5d} fire detections ({src})")
        except Exception as e:
            print(f"{d.date()}: skipped ({e})")
        d += pd.Timedelta(days=10)
        time.sleep(0.5)
    days = pd.date_range(START, END, freq="D")
    out = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "fires": [counts.get(x, 0) for x in days]})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Saved {OUT}: {len(out)} days, {out.fires.sum():,} fire detections in total.")
    print("Peak fire days:\n", out.sort_values("fires", ascending=False).head(5).to_string(index=False))
    print("Now run:  python train_model.py")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python fetch_fires.py YOUR_MAP_KEY   (free key: https://firms.modaps.eosdis.nasa.gov/api/map_key/)")
    main(sys.argv[1])
