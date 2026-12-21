# Lahore Smog Forecast: live ML dashboard

**Pages:** Forecast (tomorrow + 80% range, health advice, 7-day outlook, what-if) · Maps (wind + smog animation, monitoring stations, crop fires) · Explain (Shapley values) · Model performance (test results, prediction intervals, live forecast-vs-actual tracker) · Trends 2019–2025 · About & model card.

**Cities:** Lahore (trained), plus Faisalabad, Islamabad, Peshawar, Multan, Karachi using the same models.

Predicts **tomorrow's PM2.5 air quality (US AQI) in Lahore** using models trained on real data,
fed with **live** inputs every time you open it.

| What | Source |
|---|---|
| Training: daily PM2.5 AQI, May 2019 – Feb 2025 | US Embassy Lahore monitor, downloaded from aqicn.org |
| Training: hourly weather | Open-Meteo historical weather API |
| Live: today's AQI | aqicn.org (World Air Quality Index) API, nearest live Lahore station |
| Live: today's and tomorrow's weather | Open-Meteo forecast API |

## Run it (Windows, Mac or Linux)

1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH" on Windows).
2. Open a terminal **in this folder** and install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Train the models (about one minute). This creates the `models` and `results` folders:
   ```
   python train_model.py
   ```
4. Get a free aqicn.org API token at https://aqicn.org/data-platform/token (enter your email; the token arrives by email).
5. Start the dashboard:
   ```
   streamlit run app.py
   ```
   Your browser opens at http://localhost:8501. Paste the token into the sidebar box.
   Without a token the app still works: type today's AQI into the box yourself.

## Files

- `features.py`: builds the features (shared by training and live prediction so they always match)
- `train_model.py`: cleans the data, trains and tests 6 models plus a baseline, saves them
- `app.py`: the Streamlit dashboard (live data, forecast, what-if sliders, evaluation charts)
- `data/`: the two real raw data files

## Models (test period Jan 2024 – Feb 2025)

Persistence baseline, Decision Tree, Random Forest, Gradient Boosting, SVM (SVR), KNN, ANN (MLP),
plus a Random Forest classifier for "hazardous tomorrow" (AQI > 300).
Scores are written to `results/model_scores.csv` when you train.

## Optional: NASA crop-fire data

1. Get a free MAP_KEY at https://firms.modaps.eosdis.nasa.gov/api/map_key/
2. `python fetch_fires.py YOUR_MAP_KEY` (downloads 2019–2025 daily fire counts, a few minutes)
3. `python train_model.py` (trains a second set of models with fire features and compares them)
4. Paste the same key in the dashboard sidebar → Optional data keys, for live fires and the fire map.

## Your details

Edit the `PROJECT = {...}` block at the top of `app.py` (name, university, supervisor).

## Share it online (optional)

See **DEPLOY.md** for step-by-step instructions.


Push this folder to a GitHub repository, then deploy it free at https://share.streamlit.io.
Add the token there under **Settings → Secrets** as `WAQI_TOKEN = "your-token"` and set it as an
environment variable, or just paste it into the sidebar.

*Educational project, not an official air-quality forecast.*
