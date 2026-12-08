"""
AgriVision v2 - interactive decision-support dashboard for the leakage-audited crop-yield models.

Backend (FastAPI). Uses exactly the same features, model bundle and scenario method as the paper:
  * model bundle models/v21_champion_train2001_2019.joblib (Random Forest = CV champion, plus XGBoost)
  * a unit's "today" = its 2015-2019 mean conditions with yield history as of 2020
  * climate sliders shift temperature (heat days, degree days, GDD, VPD re-counted from daily ERA5 via
    data/processed/dashboard_temperature_response.csv), rainfall (SPI-3 follows rainfall), dry days and
    irrigation; the climate effect = prediction(scenario) - prediction(no change)
  * 90% split-conformal prediction intervals; SHAP (XGBoost) explains what moved the prediction

Run from the repository root:   python -m uvicorn dashboard.app:app --port 8000
"""
import os, sys, json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from v2_common import (load_base, history_as_of, engineer, predict_bundle, apply_te, TARGET, DEV_VARS, REG_VARS,  # noqa: E402
                       HISTORY, TE_COLS, NDVI_LIKE, CLIMATE_LIKE, SOIL, IRRIG, IRRIG_ENG, MONTH_T, MONTH_R)

STATIC = ROOT / "dashboard" / "static"
RES = ROOT / "results"
PROFILE_CACHE = ROOT / "data" / "processed" / "dashboard_unit_profiles.csv"
TEMP_RESPONSE = ROOT / "data" / "processed" / "dashboard_temperature_response.csv"
TEMP_COLS = ["Tmax_S", "Tmin_S", "Tmean_S", "VPD_S", "GDD_b5", "GDD_b10", "GDD_b15", "KDD30_S", "KDD34_S", "Hot35_S", "Hot40_S"] + MONTH_T
MAP = {"Maximum Temperature - tasmax (C)": "Tmax_S", "Minimum Temperature - tasmin (C)": "Tmin_S",
       "Mean Temperature - tas (C)": "Tmean_S", "VPD": "VPD_S", "Heat_Stress_Days_35": "Hot35_S",
       "Extreme_Heat_Days_40": "Hot40_S", "KDD30_S": "KDD30_S", "KDD34_S": "KDD34_S", **{m: m for m in MONTH_T}}
UNIFORM = {"Maximum Temperature - tasmax (C)": 1.15, "Minimum Temperature - tasmin (C)": 0.85, "Mean Temperature - tas (C)": 1.0}

app = FastAPI(title="AgriVision v2 - Leakage-audited crop yield decision support", version="2.1")
S = {}


def family(f):
    if f in HISTORY: return "Yield history"
    if f in TE_COLS: return "Location & crop"
    if f in NDVI_LIKE: return "Satellite NDVI"
    if f.endswith("_reg"): return "Regional weather"
    if f in ("Rainfall (mm)", "Rainfall_Sq", "SPI-3", "Dry_Days_Count", "VPD_x_DryDays", "SPI3_x_IrrigFrac") or f.startswith("Rain_") or f.startswith("Rainfall"):
        return "Rainfall & drought"
    if f in CLIMATE_LIKE or f in IRRIG_ENG: return "Temperature & heat"
    if f in SOIL + IRRIG: return "Soil & irrigation"
    return "Year & area"


def build_profiles():
    if PROFILE_CACHE.exists():
        return pd.read_csv(PROFILE_CACHE)
    df = load_base()
    num = [c for c in df.columns if c not in ("State", "District", "Crop", "Season", "_unit", TARGET) and pd.api.types.is_numeric_dtype(df[c])
           and c not in HISTORY + ["Yield_HistSD", "Year"]]
    recent = df[df["Year"] >= 2015]
    prof = recent.groupby("_unit").agg(**{c: (c, "first") for c in ["State", "District", "Crop", "Season"]},
                                       Baseline_Yield=(TARGET, "mean"), **{c: (c, "median" if c == "Area" else "mean") for c in num}).reset_index()
    prof = prof.merge(history_as_of(df, 2020), on="_unit", how="left")
    prof["Year"] = 2020; prof["Yield_BaseFill"] = np.nan
    hist = df[df["Year"] >= 2005].pivot_table(index="_unit", columns="Year", values=TARGET)
    prof["History_JSON"] = prof["_unit"].map(lambda u: json.dumps({int(k): round(float(v), 3) for k, v in hist.loc[u].dropna().items()}) if u in hist.index else "{}")
    prof.to_csv(PROFILE_CACHE, index=False)
    return prof


@app.on_event("startup")
def startup():
    S["bundle"] = joblib.load(ROOT / "models" / "v21_champion_train2001_2019.joblib")
    b = S["bundle"]
    S["xgb"] = {**b, "models": {"xgboost": b["xgboost"]}, "ensemble": None, "champion": "xgboost"}
    S["prof"] = build_profiles()
    S["tr"] = pd.read_csv(TEMP_RESPONSE)
    meta = json.loads((RES / "v21_cmip6_meta.json").read_text())
    S["beta"] = float(meta.get("spi_beta", 0.95))
    import shap
    S["explainer"] = shap.TreeExplainer(b["xgboost"][0])
    S["families"] = [family(f) for f in b["features"]]


def unit_row(state, district, crop, season):
    p = S["prof"]
    r = p[(p["State"] == state) & (p["District"] == district) & (p["Crop"] == crop) & (p["Season"] == season)]
    if r.empty:
        raise HTTPException(404, "No data for this district / crop / season combination.")
    return r.reset_index(drop=True)


def temp_delta(state, district, season, dT):
    t = S["tr"]; sub = t[(t["State"] == state) & (t["District"] == district) & (t["Season"] == season)].sort_values("dT")
    if sub.empty:
        return None
    return {c: float(np.interp(dT, sub["dT"], sub[c])) for c in TEMP_COLS}


def scenario(row, dT=0.0, rain_pct=0.0, dry_pct=0.0, irrigation=None):
    f = row.copy(); base = row.iloc[0]
    if dT:
        d = temp_delta(base["State"], base["District"], base["Season"], dT)
        for col, src in MAP.items():
            if col in f:
                f[col] = f[col] + (d[src] if d else UNIFORM.get(col, 0.0) * dT)
        if d:
            src = "GDD_b5" if base["Crop"] == "Wheat" else "GDD_b15" if base["Crop"] == "Cotton(lint)" else "GDD_b10"
            f["GDD"] = f["GDD"] + d[src]
    rf = 1 + rain_pct / 100.0
    for c in ["Rainfall (mm)", "Rain_Pre", "Rain_NEM"] + MONTH_R:
        if c in f:
            f[c] = f[c] * rf
    f["SPI-3"] = f["SPI-3"] + S["beta"] * np.log(max(rf, 0.05))
    f["Dry_Days_Count"] = f["Dry_Days_Count"] * (1 + dry_pct / 100.0)
    if irrigation is not None:
        f["Irrigation_Coverage"] = float(irrigation)
    for v in DEV_VARS:          # departures and regional shocks move with their variable (shift assumed statewide)
        if v + "_dev" in f:
            f[v + "_dev"] = row[v + "_dev"] + (f[v] - row[v])
    for v in REG_VARS:
        if v + "_reg" in f:
            f[v + "_reg"] = row[v + "_reg"] + (f[v] - row[v])
    return engineer(f)


class Req(BaseModel):
    state: str
    district: str
    crop: str
    season: str
    temp_anomaly: float = Field(0.0, ge=-2, le=5)
    rain_pct: float = Field(0.0, ge=-60, le=60)
    dry_days_pct: float = Field(0.0, ge=-50, le=100)
    irrigation: Optional[float] = Field(None, ge=0, le=100)


@app.get("/api/metadata")
def metadata():
    p = S["prof"]; h = {}
    for (s, d, c, se) in p[["State", "District", "Crop", "Season"]].itertuples(index=False):
        h.setdefault(s, {}).setdefault(d, {}).setdefault(c, []).append(se)
    return {"hierarchy": h, "units": int(len(p)), "states": sorted(h)}


@app.get("/api/unit")
def unit(state: str, district: str, crop: str, season: str):
    r = unit_row(state, district, crop, season).iloc[0]
    return {"baseline_yield": round(float(r["Baseline_Yield"]), 3), "irrigation": round(float(r["Irrigation_Coverage"]), 1),
            "area": round(float(r["Area"]), 0), "tmax": round(float(r["Maximum Temperature - tasmax (C)"]), 2),
            "rainfall": round(float(r["Rainfall (mm)"]), 1), "heat35": round(float(r["Heat_Stress_Days_35"]), 1),
            "dry_days": round(float(r["Dry_Days_Count"]), 1), "history": json.loads(r["History_JSON"])}


@app.post("/api/predict")
def predict(q: Req):
    row = unit_row(q.state, q.district, q.crop, q.season)
    f0 = scenario(row); f1 = scenario(row, q.temp_anomaly, q.rain_pct, q.dry_days_pct, q.irrigation)
    b = S["bundle"]; out = {}
    for key, bund in [("champion", b), ("xgboost", S["xgb"])]:
        p0, p1 = float(predict_bundle(bund, f0)[0]), float(predict_bundle(bund, f1)[0])
        out[key] = {"today": round(p0, 3), "scenario": round(p1, 3), "effect": round(p1 - p0, 3)}
    base = float(row["Baseline_Yield"].iloc[0]); sd = float(row["Yield_ScaleSD"].iloc[0])
    qv = b["conformal_q_scaled"].get(q.crop, b["conformal_q_scaled"].get("__all__"))
    eff = out["champion"]["effect"]
    out["observed_baseline"] = round(base, 3)
    out["projected"] = round(max(base + eff, 0), 3)
    out["pct_change"] = round(eff / base * 100, 2) if base > 0 else 0.0
    out["interval90"] = [round(max(out["champion"]["scenario"] - qv * sd, 0), 3), round(out["champion"]["scenario"] + qv * sd, 3)]
    X0 = apply_te(f0, b["te_maps"], b["te_gmean"])[b["features"]].to_numpy(np.float32)
    X1 = apply_te(f1, b["te_maps"], b["te_gmean"])[b["features"]].to_numpy(np.float32)
    dsv = S["explainer"].shap_values(X1)[0] - S["explainer"].shap_values(X0)[0]
    fam = pd.Series(dsv, index=S["families"]).groupby(level=0).sum()
    out["drivers"] = [{"name": k, "impact": round(float(v), 4)} for k, v in fam.sort_values(key=abs, ascending=False).items() if abs(v) > 1e-4]
    pct = out["pct_change"]
    out["risk"] = ("High climate stress" if pct <= -5 else "Moderate climate stress" if pct <= -2 else "Low climate stress" if pct < 2 else "Favourable conditions")
    out["notes"] = notes(row.iloc[0], q, out)
    return out


def notes(r, q, out):
    n = []
    irr = q.irrigation if q.irrigation is not None else float(r["Irrigation_Coverage"])
    if q.temp_anomaly >= 1.5 and r["Crop"] == "Wheat":
        n.append("Warmer Rabi seasons shorten wheat grain filling; earlier sowing and heat-tolerant varieties are the standard response.")
    if irr < 30:
        n.append(f"Only {irr:.0f}% of this district is irrigated: in our scenario analysis, districts under 30% irrigation lose about 3x more yield to warming than districts above 60%.")
    if q.rain_pct <= -20 or q.dry_days_pct >= 30:
        n.append("Drier conditions: rainfed crops (jowar, groundnut, cotton) are most exposed; moisture conservation and contingency crop plans apply.")
    if r["Crop"] in ("Cotton(lint)", "Jowar"):
        n.append("Note: test skill for this crop is low (R2 < 0.4), so treat the numbers as indicative only.")
    if not n:
        n.append("No strong stress signal for these settings. The interval shows the model's typical uncertainty.")
    return n


@app.get("/api/scenarios")
def scenarios(crop: str = "Wheat"):
    s = pd.read_csv(RES / "v21_cmip6_summary.csv")
    s = s[s["Crop"] == crop]
    return s[["Scenario", "Year", "Baseline_Yield", "Champion_Projected_Yield", "XGBoost_Projected_Yield", "Champion_Pct_Change"]].to_dict("records")


@app.get("/api/leaderboard")
def leaderboard():
    t = pd.read_csv(RES / "v21_test_results.csv")
    rows = [{"model": r.Model, "family": fam_of(r.key), "cv_r2": None if pd.isna(r.CV_R2) else round(r.CV_R2, 3), "r2": round(r.R2, 3),
             "rmse": round(r.RMSE, 3), "mae": round(r.MAE, 3), "skill": round(r.Skill_vs_Roll3 * 100, 1), "champion": bool(r.Champion)} for r in t.itertuples()]
    dl = pd.read_csv(RES / "v21_deep_learning.csv")
    roll3_mse = float(t[t["key"] == "naive_roll3"]["RMSE"].iloc[0]) ** 2
    for r in dl.itertuples():
        rows.append({"model": r.Model, "family": "Deep learning (GPU)", "cv_r2": round(r.CV_R2, 3), "r2": round(r.Test_R2_all, 3), "rmse": round(r.Test_RMSE_all, 3),
                     "mae": round(r.Test_MAE_all, 3), "skill": round((1 - r.Test_RMSE_all ** 2 / roll3_mse) * 100, 1), "champion": False})
    return sorted(rows, key=lambda x: -x["r2"])


def fam_of(k):
    if k.startswith("naive"): return "Naive baseline"
    if k in ("voting", "weighted", "stacking"): return "Ensemble"
    if k in ("xgboost", "lightgbm", "catboost"): return "Gradient boosting"
    if k in ("random_forest", "extra_trees"): return "Bagging"
    if k == "mlp": return "Neural network"
    return "Linear"


@app.get("/api/findings")
def findings():
    inf = pd.read_csv(RES / "v21_inflation_analysis.csv")
    hs = pd.read_csv(RES / "v21_headline_scores.csv"); dl = pd.read_csv(RES / "v21_deep_learning.csv")
    return {"inflation": inf.round(3).to_dict("records"), "headline": hs.round(3).to_dict("records"),
            "deep": dl.round(3).to_dict("records"), "loyo_mean_r2": round(float(pd.read_csv(RES / "v21_loyo.csv")["R2"].mean()), 3)}


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
