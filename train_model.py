"""Train the forecasting models on the real historical Lahore data.

Run once (about 1–2 minutes):   python train_model.py
Creates: models/ (saved models) and results/ (scores, data and the model card the dashboard shows).
If data/fires_daily.csv exists (made by fetch_fires.py), a second set of models with NASA crop-fire
features is also trained and compared.
"""
import json, os, warnings
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, recall_score, precision_score,
                             f1_score, roc_auc_score)
from features import FEATURES, FIRE_FEATURES, HAZ, WX_VARS, add_fire_columns, hourly_to_daily, load_fire_counts, season

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PM_CSV = os.path.join(HERE, "data", "lahore_pm25_aqi.csv")
WX_CSV = os.path.join(HERE, "data", "lahore_weather_hourly.csv")
FIRE_CSV = os.path.join(HERE, "data", "fires_daily.csv")
TEST_START = pd.Timestamp("2024-01-01")
SEED = 42


def model_grid():
    return {
        "Decision Tree": (DecisionTreeRegressor(random_state=SEED), {"max_depth": [3, 5, 8], "min_samples_leaf": [5, 10, 20]}),
        "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), {"max_depth": [6, 12], "min_samples_leaf": [2, 5]}),
        "Gradient Boosting": (HistGradientBoostingRegressor(random_state=SEED), {"learning_rate": [0.03, 0.1], "max_depth": [3, 6]}),
        "SVM (SVR)": (make_pipeline(StandardScaler(), SVR()), {"svr__C": [30, 100, 300], "svr__epsilon": [5, 15], "svr__gamma": ["scale", 0.01]}),
        "KNN": (make_pipeline(StandardScaler(), KNeighborsRegressor()), {"kneighborsregressor__n_neighbors": [5, 10, 20], "kneighborsregressor__weights": ["uniform", "distance"]}),
        "ANN (MLP)": (make_pipeline(StandardScaler(), MLPRegressor(max_iter=3000, early_stopping=True, random_state=SEED)),
                      {"mlpregressor__hidden_layer_sizes": [(32,), (64, 32)], "mlpregressor__alpha": [1e-3, 1e-1, 1.0]}),
    }


def fname(name, suffix=""):
    return name.replace(" ", "_").replace("(", "").replace(")", "") + suffix + ".joblib"


def score(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 1), "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 1), "R2": round(r2_score(y, p), 3)}


def main(verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    # 1. Air quality: daily PM2.5 AQI, US Embassy Lahore (aqicn.org)
    pm = pd.read_csv(PM_CSV, skipinitialspace=True)
    pm.columns = [c.strip() for c in pm.columns]
    pm["date"] = pd.to_datetime(pm["date"].astype(str).str.strip(), format="%Y/%m/%d")
    pm["pm25"] = pd.to_numeric(pm["pm25"], errors="coerce")
    pm = pm.dropna().drop_duplicates("date").sort_values("date").set_index("date")["pm25"]
    raw_days = len(pm)
    bad = set(pm[pm <= 10].index)                                   # impossible readings
    rng = pm.rolling(5).max() - pm.rolling(5).min()
    for d in rng[(rng < 8) & (pm.rolling(5).mean() < 50)].index:   # flat-lined sensor runs
        bad.update(pm.loc[d - pd.Timedelta(days=4):d].index)
    pm = pm.drop(sorted(bad))
    days = pd.date_range(pm.index.min(), pm.index.max(), freq="D")
    pm = pm.reindex(days)

    # 2. Weather: Open-Meteo hourly -> daily
    wx = pd.read_csv(WX_CSV, skiprows=3)
    wx.columns = ["time", "temp", "rh", "dew", "wind", "wdir", "pres", "precip"]
    W = hourly_to_daily(wx).reindex(days)

    # 3. One row per target day D: today = D-1, tomorrow = D
    rows = pd.DataFrame(index=days)
    rows["target"] = pm
    rows["aqi_today"] = pm.shift(1)
    for v in WX_VARS:
        rows[f"{v}_today"] = W[v].shift(1)
        rows[f"{v}_tomorrow"] = W[v]
    rows = rows.join(pd.DataFrame([season(d) for d in days], index=days))
    fire_counts = load_fire_counts(FIRE_CSV)
    if fire_counts is not None:
        rows = add_fire_columns(rows, fire_counts)

    M = rows.dropna(subset=["target"] + FEATURES)
    tr, te = M[M.index < TEST_START], M[M.index >= TEST_START]
    ytr, yte = tr.target, te.target
    cv = TimeSeriesSplit(n_splits=4)

    scores, preds = [], {"date": te.index.strftime("%Y-%m-%d"), "actual": yte.values}
    p0 = te["aqi_today"].values
    scores.append({"model": "Persistence (baseline)", **score(yte, p0)}); preds["Persistence (baseline)"] = p0
    best_params = {}
    for name, (model, grid) in model_grid().items():
        gs = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).fit(tr[FEATURES], ytr)
        p = np.clip(gs.predict(te[FEATURES]), 0, 500)
        preds[name] = p.round(1); best_params[name] = gs.best_params_
        scores.append({"model": name, **score(yte, p)})
        say(f"{name:20s} MAE {scores[-1]['MAE']:6.1f}  R2 {scores[-1]['R2']:.3f}")
    best_model = min(scores[1:], key=lambda s: s["MAE"])["model"]

    # Prediction intervals: 10th and 90th percentile gradient-boosting models (80% interval)
    q = {}
    for a in (0.1, 0.9):
        qm = HistGradientBoostingRegressor(loss="quantile", quantile=a, learning_rate=0.05, max_depth=4, max_iter=300, random_state=SEED)
        q[a] = qm.fit(tr[FEATURES], ytr)
    lo, hi = q[0.1].predict(te[FEATURES]), q[0.9].predict(te[FEATURES])
    best_p = np.asarray(preds[best_model])
    lo, hi = np.minimum(lo, best_p), np.maximum(hi, best_p)
    coverage = float(((yte.values >= lo) & (yte.values <= hi)).mean())
    preds["interval_lo"], preds["interval_hi"] = lo.round(1), hi.round(1)
    say(f"80% prediction interval: test coverage {coverage:.1%}, mean width {np.mean(hi - lo):.0f} AQI")

    # Optional: the same models with NASA FIRMS crop-fire features
    fire_info = None
    if fire_counts is not None:
        F = FEATURES + FIRE_FEATURES
        Mf = M.dropna(subset=FIRE_FEATURES)
        trf, tef = Mf[Mf.index < TEST_START], Mf[Mf.index >= TEST_START]
        fire_scores = []
        for name, (model, grid) in model_grid().items():
            gs = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).fit(trf[F], trf.target)
            fire_scores.append({"model": name, **score(tef.target, np.clip(gs.predict(tef[F]), 0, 500))})
            joblib.dump(model.set_params(**gs.best_params_).fit(Mf[F], Mf.target), os.path.join(HERE, "models", fname(name, "_fires")))
            say(f"{name:20s} + fires  MAE {fire_scores[-1]['MAE']:6.1f}  R2 {fire_scores[-1]['R2']:.3f}")
        pd.DataFrame(fire_scores).to_csv(os.path.join(HERE, "results", "model_scores_fires.csv"), index=False)
        fb = min(fire_scores, key=lambda s: s["MAE"])
        fire_info = {"days_with_fire_data": int(len(Mf)), "best_model": fb["model"], "best_MAE": fb["MAE"], "best_R2": fb["R2"],
                     "first_day": str(fire_counts.index.min().date()), "last_day": str(fire_counts.index.max().date())}

    # Refit every model on ALL data (train + test) so live forecasts use everything we know
    for name, (model, _) in model_grid().items():
        joblib.dump(model.set_params(**best_params[name]).fit(M[FEATURES], M.target), os.path.join(HERE, "models", fname(name)))
    for a, tag in ((0.1, "q10"), (0.9, "q90")):
        qm = HistGradientBoostingRegressor(loss="quantile", quantile=a, learning_rate=0.05, max_depth=4, max_iter=300, random_state=SEED)
        joblib.dump(qm.fit(M[FEATURES], M.target), os.path.join(HERE, "models", f"interval_{tag}.joblib"))

    # Hazardous-day classifier (AQI > 300 tomorrow)
    clf = RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    clf.fit(tr[FEATURES], (ytr > HAZ).astype(int))
    pp = clf.predict_proba(te[FEATURES])[:, 1]; pc = (pp >= 0.5).astype(int); yc = (yte > HAZ).astype(int)
    cls = {"recall": round(recall_score(yc, pc), 3), "precision": round(precision_score(yc, pc), 3), "f1": round(f1_score(yc, pc), 3),
           "roc_auc": round(roc_auc_score(yc, pp), 3), "hazardous_test_days": int(yc.sum()), "caught": int((pc & yc).sum())}
    joblib.dump(clf.fit(M[FEATURES], (M.target > HAZ).astype(int)), os.path.join(HERE, "models", "hazard_classifier.joblib"))

    # Save results
    R = lambda f: os.path.join(HERE, "results", f)
    pd.DataFrame(scores).to_csv(R("model_scores.csv"), index=False)
    pd.DataFrame(preds).to_csv(R("test_predictions.csv"), index=False)
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "aqi": pm.values, "wind_mean": W.wind_mean.round(1).values,
                  "temp_min": W.temp_min.round(1).values, "rh_mean": W.rh_mean.round(0).values}).dropna(subset=["aqi"]).to_csv(R("daily_history.csv"), index=False)
    best = next(s for s in scores if s["model"] == best_model)
    base = scores[0]
    info = {"train_period": f"{tr.index.min().date()} to {tr.index.max().date()}", "test_period": f"{te.index.min().date()} to {te.index.max().date()}",
            "train_days": len(tr), "test_days": len(te), "removed_sensor_errors": len(bad), "classifier": cls, "best_model": best_model}
    json.dump(info, open(R("training_info.json"), "w"), indent=1)
    card = {
        "model_name": f"Lahore next-day PM2.5 AQI forecaster ({best_model})",
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "task": "Regression: tomorrow's daily PM2.5 US AQI for Lahore. Classification: will tomorrow exceed AQI 300 (Hazardous)?",
        "intended_use": "Teaching and research: an Applied Machine Learning term project; awareness of next-day smog risk in Lahore.",
        "not_intended_for": "Official public-health warnings, medical decisions, or legal/regulatory use.",
        "training_data": {"air_quality": f"US Embassy Lahore reference PM2.5 monitor via aqicn.org: {raw_days} raw days, {len(bad)} sensor-error days removed",
                          "weather": "Open-Meteo historical hourly reanalysis (ERA5-based) for Lahore, aggregated to daily values",
                          "fires": ("NASA FIRMS VIIRS active-fire counts over the Punjab stubble-burning belt" if fire_counts is not None else "not used")},
        "features": f"{len(FEATURES)} base features (today's AQI; today's and tomorrow's temperature, humidity, dew point, wind, calm hours, pressure, rain; season)"
                    + (f" + {len(FIRE_FEATURES)} fire features" if fire_counts is not None else ""),
        "evaluation": {"split": f"chronological: train {info['train_period']}, test {info['test_period']}",
                       "tuning": "GridSearchCV with 4-fold TimeSeriesSplit (no shuffling)",
                       "best_model_test": best, "persistence_baseline_test": base,
                       "improvement_over_baseline_pct": round((1 - best["MAE"] / base["MAE"]) * 100, 1),
                       "interval_80pct_coverage": round(coverage, 3), "interval_mean_width": round(float(np.mean(hi - lo)), 1),
                       "hazard_classifier": cls, "with_fire_features": fire_info},
        "limitations": [
            "Trained on one monitor (US Embassy Lahore); that monitor stopped publishing in Feb 2025.",
            "Live AQI input comes from the CAMS model or another station, which can read differently from the training monitor.",
            "Tomorrow's weather is assumed known; live use relies on the Open-Meteo forecast, which has its own errors.",
            "AQI is a converted scale capped near 500; extreme episodes are compressed.",
            "Other cities use the Lahore-trained models (transfer); accuracy there is not validated.",
            "Traffic, industry and festival emissions are not modelled" + ("" if fire_counts is not None else "; crop burning is not included."),
        ],
        "ethics": "Forecasts can be wrong; health advice is generic. People should follow official Punjab EPA and health-department guidance.",
    }
    json.dump(card, open(R("model_card.json"), "w"), indent=1)
    say(json.dumps(info, indent=1))
    say("Done. Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
