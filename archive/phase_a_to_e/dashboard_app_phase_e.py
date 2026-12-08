"""
AgriVision AI - Phase F Web Dashboard & Decision Support System
================================================================
FastAPI Backend connecting to:
- Champion Voting Ensemble (models/voting_ensemble_best.joblib)
- Champion XGBoost (models/xgboost_optuna_best.json)
- Feature metadata (models/model_metadata.joblib)
- Historical district profiles (datasets/Merged_Dataset_6States_6Crops.csv)
- CMIP6 Future Projections (results/phase_e_cmip6_summary.csv)
- Model Leaderboard (results/phase_e_results.csv)
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

# Workspace paths
BASE_DIR = r"d:\Crop_Yield_ML\Work"
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
STATIC_DIR = os.path.join(BASE_DIR, "dashboard", "static")

app = FastAPI(
    title="AgriVision AI - Climate-Resilient Crop Yield Decision Support System",
    description="Interactive dual-model prediction, CMIP6 climate risk simulation, and agronomic advisory.",
    version="1.0.0"
)

# Global model & data cache
CACHE = {}

def load_system_assets():
    print("[System] Initializing AgriVision AI backend cache...")
    
    # 1. Load Model Metadata
    meta_path = os.path.join(MODELS_DIR, "model_metadata.joblib")
    if not os.path.exists(meta_path):
        ckpt_path = os.path.join(MODELS_DIR, "best_model_checkpoint.joblib")
        ckpt = joblib.load(ckpt_path)
        meta = {
            'feature_cols': ckpt['feature_cols'],
            'target_enc_maps': ckpt['target_enc_maps'],
            'results': ckpt.get('results', [])
        }
        joblib.dump(meta, meta_path)
    else:
        meta = joblib.load(meta_path)
        
    CACHE['feature_cols'] = meta['feature_cols']
    CACHE['target_enc_maps'] = meta['target_enc_maps']
    print(f"  Loaded {len(CACHE['feature_cols'])} feature definitions and target encodings.")

    # 2. Load Models
    voting_path = os.path.join(MODELS_DIR, "voting_ensemble_best.joblib")
    model_voting = joblib.load(voting_path)
    CACHE['model_voting'] = model_voting

    xgb_path = os.path.join(MODELS_DIR, "xgboost_optuna_best.json")
    model_xgb = xgb.XGBRegressor()
    model_xgb.load_model(xgb_path)
    CACHE['model_xgb'] = model_xgb
    print("  Loaded Champion Voting Ensemble and XGBoost models.")

    # 3. Load Historical Baseline Data
    data_path = os.path.join(DATASETS_DIR, "Merged_Dataset_6States_6Crops.csv")
    df = pd.read_csv(data_path)
    
    crop_col = next(c for c in df.columns if c.lower() == 'crop')
    state_col = next(c for c in df.columns if 'state' in c.lower())
    dist_col = next(c for c in df.columns if 'district' in c.lower())
    season_col = next(c for c in df.columns if 'season' in c.lower())
    year_col = next(c for c in df.columns if 'year' in c.lower())
    yield_col = next(c for c in df.columns if 'yield' in c.lower())
    area_col = next(c for c in df.columns if c.lower() == 'area')
    
    # 2015-2019 baseline records
    baseline_df = df[df[year_col] >= 2015].copy()
    group_cols = [state_col, dist_col, crop_col, season_col]
    
    profiles = baseline_df.groupby(group_cols).agg({
        yield_col: 'mean',
        area_col: 'median',
        'Soil pH': 'mean',
        'Irrigation_Coverage': 'mean',
        'Mean Temperature - tas (C)': 'mean',
        'Maximum Temperature - tasmax (C)': 'mean',
        'Minimum Temperature - tasmin (C)': 'mean',
        'Rainfall (mm)': 'mean',
        'NDVI': 'mean',
        'NDVI_peak': 'mean',
        'NDVI_min': 'mean',
        'NDVI_range': 'mean',
        'VPD': 'mean',
        'GDD': 'mean',
        'SPI-3': 'mean',
        'Dry_Days_Count': 'mean',
        'Heat_Stress_Days_35': 'mean',
        'Extreme_Heat_Days_40': 'mean',
    }).reset_index()
    
    CACHE['profiles'] = profiles
    CACHE['states'] = sorted(profiles[state_col].unique().tolist())
    
    # Build hierarchical metadata map
    hierarchy = {}
    for st in CACHE['states']:
        st_sub = profiles[profiles[state_col] == st]
        districts = sorted(st_sub[dist_col].unique().tolist())
        dist_map = {}
        for d in districts:
            d_sub = st_sub[st_sub[dist_col] == d]
            crops = sorted(d_sub[crop_col].unique().tolist())
            crop_map = {}
            for c in crops:
                c_sub = d_sub[d_sub[crop_col] == c]
                seasons = sorted(c_sub[season_col].unique().tolist())
                crop_map[c] = seasons
            dist_map[d] = crop_map
        hierarchy[st] = dist_map
        
    CACHE['hierarchy'] = hierarchy
    
    # Pre-index profile lookup dict
    profile_dict = {}
    for _, row in profiles.iterrows():
        key = f"{row[state_col]}|{row[dist_col]}|{row[crop_col]}|{row[season_col]}"
        profile_dict[key] = {
            'baseline_yield': round(float(row[yield_col]), 3),
            'area': round(float(row[area_col]), 1),
            'soil_ph': round(float(row['Soil pH']), 2),
            'irrig': round(float(row['Irrigation_Coverage']), 1),
            'tas_mean': round(float(row['Mean Temperature - tas (C)']), 2),
            'tas_max': round(float(row['Maximum Temperature - tasmax (C)']), 2),
            'tas_min': round(float(row['Minimum Temperature - tasmin (C)']), 2),
            'rainfall': round(float(row['Rainfall (mm)']), 1),
            'ndvi': round(float(row['NDVI']), 3),
            'ndvi_peak': round(float(row['NDVI_peak']), 3),
            'ndvi_min': round(float(row['NDVI_min']), 3),
            'vpd': round(float(row['VPD']), 2),
            'gdd': round(float(row['GDD']), 1),
            'spi3': round(float(row['SPI-3']), 2),
            'dry_days': round(float(row['Dry_Days_Count']), 1),
            'heat_days_35': round(float(row['Heat_Stress_Days_35']), 1),
            'extreme_heat_days_40': round(float(row['Extreme_Heat_Days_40']), 1),
        }
    CACHE['profile_dict'] = profile_dict
    
    # 4. Load CMIP6 Summary
    cmip6_path = os.path.join(RESULTS_DIR, "phase_e_cmip6_summary.csv")
    if os.path.exists(cmip6_path):
        CACHE['cmip6_df'] = pd.read_csv(cmip6_path)
    else:
        CACHE['cmip6_df'] = pd.DataFrame()
        
    # 5. Load Leaderboard
    lb_path = os.path.join(RESULTS_DIR, "phase_e_results.csv")
    if os.path.exists(lb_path):
        CACHE['leaderboard_df'] = pd.read_csv(lb_path)
    else:
        CACHE['leaderboard_df'] = pd.DataFrame()

    print("[System] Initialization complete. All models and lookups cached.")

# Run asset loader on startup
load_system_assets()

# Request schemas
class PredictionRequest(BaseModel):
    state: str
    district: str
    crop: str
    season: str
    area: Optional[float] = None
    irrigation_coverage: Optional[float] = None
    temp_anomaly: Optional[float] = 0.0          # deg C shift
    rain_pct_change: Optional[float] = 0.0       # % shift (-50 to +50)
    heat_days_35: Optional[float] = None         # override days >35C
    dry_days: Optional[float] = None             # override dry days count
    vpd: Optional[float] = None                  # override VPD
    spi3: Optional[float] = None                 # override SPI-3 drought
    ndvi_peak: Optional[float] = None            # override peak NDVI

# API Endpoints
@app.get("/api/metadata")
def get_metadata():
    return {
        "states": CACHE['states'],
        "hierarchy": CACHE['hierarchy'],
        "crops": ['Cotton(lint)', 'Groundnut', 'Jowar', 'Maize', 'Rice', 'Wheat'],
        "seasons": ['Kharif', 'Rabi', 'Summer', 'Whole Year'],
        "total_units": len(CACHE['profile_dict'])
    }

@app.get("/api/baseline")
def get_baseline(state: str, district: str, crop: str, season: str):
    key = f"{state}|{district}|{crop}|{season}"
    if key in CACHE['profile_dict']:
        return CACHE['profile_dict'][key]
    
    # Fallback to closest match
    for k, v in CACHE['profile_dict'].items():
        if k.startswith(f"{state}|{district}|{crop}"):
            return v
    raise HTTPException(status_code=404, detail="No baseline profile found for this combination.")

@app.post("/api/predict")
def predict_yield(req: PredictionRequest):
    key = f"{req.state}|{req.district}|{req.crop}|{req.season}"
    base = CACHE['profile_dict'].get(key)
    
    # If not exact match, search fallback
    if not base:
        for k, v in CACHE['profile_dict'].items():
            if k.startswith(f"{req.state}|{req.district}|{req.crop}"):
                base = v
                break
    if not base:
        base = {
            'baseline_yield': 2.0, 'area': 5000.0, 'soil_ph': 7.0, 'irrig': 40.0,
            'tas_mean': 26.0, 'tas_max': 33.0, 'tas_min': 19.0, 'rainfall': 750.0,
            'ndvi': 0.45, 'ndvi_peak': 0.65, 'ndvi_min': 0.15, 'vpd': 1.6,
            'gdd': 2200.0, 'spi3': 0.0, 'dry_days': 15.0, 'heat_days_35': 12.0,
            'extreme_heat_days_40': 2.0
        }

    # Resolve inputs with sliders / defaults
    area = req.area if req.area is not None else base['area']
    irrig = req.irrigation_coverage if req.irrigation_coverage is not None else base['irrig']
    
    # Climate adjustments
    delta_t = req.temp_anomaly or 0.0
    rain_factor = 1.0 + ((req.rain_pct_change or 0.0) / 100.0)
    
    tas_mean = base['tas_mean'] + delta_t
    tas_max = base['tas_max'] + (delta_t * 1.15)
    tas_min = base['tas_min'] + (delta_t * 0.85)
    temp_range = tas_max - tas_min
    
    rain = max(0.0, base['rainfall'] * rain_factor)
    rain_sq = rain ** 2
    
    heat_days_35 = req.heat_days_35 if req.heat_days_35 is not None else max(0.0, base['heat_days_35'] + (delta_t * 3.5))
    extreme_heat_days_40 = max(0.0, base['extreme_heat_days_40'] + (delta_t * 1.8))
    dry_days = req.dry_days if req.dry_days is not None else base['dry_days']
    vpd = req.vpd if req.vpd is not None else max(0.2, base['vpd'] * (1.0 + delta_t * 0.06))
    spi3 = req.spi3 if req.spi3 is not None else base['spi3']
    
    ndvi_peak = req.ndvi_peak if req.ndvi_peak is not None else base['ndvi_peak']
    ndvi = base['ndvi']
    ndvi_min = base['ndvi_min']
    ndvi_range = max(0.01, ndvi_peak - ndvi_min)
    
    gdd = base['gdd'] * (1.0 + delta_t * 0.03)
    soil_ph = base['soil_ph']
    area_log = np.log1p(area)
    
    # Interactions -- must match scripts/phase_e_train.py exactly, where
    # Irrigation_Coverage is used as a 0-100 percentage (not a 0-1 fraction).
    gdd_x_ndvi_peak = gdd * ndvi_peak
    spi3_x_irrig = spi3 * irrig
    vpd_x_drydays = vpd * dry_days
    heatstress_x_irrig = heat_days_35 * (1.0 - irrig)
    
    # Dynamic lags initialize to baseline
    base_yield = base['baseline_yield']
    lag1 = base_yield
    lag2 = base_yield
    
    # Target encodings
    te_maps = CACHE['target_enc_maps']
    state_default = float(np.mean(list(te_maps['State'].values())))
    dist_default = float(np.mean(list(te_maps['District'].values())))
    season_default = float(np.mean(list(te_maps['Season'].values())))
    crop_default = float(np.mean(list(te_maps['Crop'].values())))
    
    state_te = te_maps['State'].get(req.state, state_default)
    dist_te = te_maps['District'].get(req.district, dist_default)
    season_te = te_maps['Season'].get(req.season, season_default)
    crop_te = te_maps['Crop'].get(req.crop, crop_default)
    
    feature_dict = {
        'Year': 2025,
        'Area': area,
        'Soil pH': soil_ph,
        'Irrigation_Coverage': irrig,
        'Mean Temperature - tas (C)': tas_mean,
        'Maximum Temperature - tasmax (C)': tas_max,
        'Minimum Temperature - tasmin (C)': tas_min,
        'Rainfall (mm)': rain,
        'NDVI': ndvi,
        'NDVI_peak': ndvi_peak,
        'NDVI_min': ndvi_min,
        'NDVI_range': ndvi_range,
        'VPD': vpd,
        'GDD': gdd,
        'SPI-3': spi3,
        'Dry_Days_Count': dry_days,
        'Heat_Stress_Days_35': heat_days_35,
        'Extreme_Heat_Days_40': extreme_heat_days_40,
        'Area_Log': area_log,
        'Rainfall_Sq': rain_sq,
        'GDD_x_NDVI_peak': gdd_x_ndvi_peak,
        'SPI3_x_Irrigation': spi3_x_irrig,
        'VPD_x_DryDays': vpd_x_drydays,
        'HeatStress_x_Irrigation': heatstress_x_irrig,
        'Yield_Lag1': lag1,
        'Yield_Lag2': lag2,
        'Temp_Range': temp_range,
        'State_te': state_te,
        'District_te': dist_te,
        'Season_te': season_te,
        'Crop_te': crop_te
    }
    
    feature_cols = CACHE['feature_cols']
    X_df = pd.DataFrame([feature_dict])[feature_cols]
    
    # 1. Predict with Voting Ensemble
    voting_pred = float(CACHE['model_voting'].predict(X_df)[0])
    voting_pred = max(0.05, round(voting_pred, 3))
    voting_delta = round(voting_pred - base_yield, 3)
    voting_pct = round(((voting_pred - base_yield) / max(0.01, base_yield)) * 100.0, 2)
    
    # 95% Confidence Band (RMSE = 0.8045)
    se = 0.8045 / np.sqrt(20)
    ci_lower = max(0.05, round(voting_pred - 1.96 * se, 3))
    ci_upper = round(voting_pred + 1.96 * se, 3)
    
    # 2. Predict with XGBoost
    xgb_pred = float(CACHE['model_xgb'].predict(X_df)[0])
    xgb_pred = max(0.05, round(xgb_pred, 3))
    xgb_delta = round(xgb_pred - base_yield, 3)
    xgb_pct = round(((xgb_pred - base_yield) / max(0.01, base_yield)) * 100.0, 2)
    
    # Risk Assessment
    if voting_pct <= -10.0 or xgb_pct <= -10.0:
        risk_level = "High Vulnerability"
        risk_color = "#ef4444"
    elif voting_pct <= -3.0 or xgb_pct <= -3.0:
        risk_level = "Moderate Stress"
        risk_color = "#f59e0b"
    else:
        risk_level = "Resilient / Positive"
        risk_color = "#10b981"
        
    # Agronomic Advisory Generation
    advisories = []
    if heat_days_35 >= 15:
        advisories.append({
            "topic": "Terminal Heat Warning",
            "text": f"Projected {heat_days_35:.0f} days >35°C will shorten grain filling. Apply foliar potassium nitrate (1%) and scheduled light irrigation to cool crop canopy."
        })
    if spi3 <= -0.8 or dry_days >= 18:
        advisories.append({
            "topic": "Moisture Deficit Mitigation",
            "text": "Severe drying trend detected. Promote mulching, drip fertigation, and activate farm-pond supplementary watering during critical flowering."
        })
    if irrig >= 70.0:
        advisories.append({
            "topic": "Irrigation Shield Active",
            "text": f"High district irrigation coverage ({irrig:.1f}%) effectively buffers against {abs(min(0, delta_t)):.1f}°C temperature shocks."
        })
    elif irrig < 30.0:
        advisories.append({
            "topic": "Rainfed Exposure",
            "text": f"Low irrigation coverage ({irrig:.1f}%) leaves yields vulnerable to rainfall pauses. Recommend drought-hardy seed cultivars."
        })
    if req.crop == 'Wheat' and delta_t >= 1.0:
        advisories.append({
            "topic": "Wheat Anthesis Alert",
            "text": "Rising minimum winter temperatures will accelerate maturation. Consider zero-tillage early sowing to escape late heatwaves."
        })
    if not advisories:
        advisories.append({
            "topic": "Optimal Agro-Climatic Window",
            "text": "Conditions reflect a balanced physiological growth envelope. Continue standard nutrient management."
        })

    # Factor Contribution breakdown (Simulated SHAP attribution proxies)
    factors = [
        {"name": "Heat Stress (>35°C)", "impact": round(-0.022 * max(0, heat_days_35 - 10), 3)},
        {"name": "Vapor Pressure Deficit (VPD)", "impact": round(-0.15 * max(0, vpd - 1.5), 3)},
        {"name": "Drought / SPI-3", "impact": round(0.12 * spi3, 3)},
        {"name": "NDVI Vigor", "impact": round(0.35 * (ndvi_peak - 0.5), 3)},
        {"name": "Irrigation Buffering", "impact": round(0.005 * irrig, 3)}
    ]

    return {
        "inputs": {
            "state": req.state, "district": req.district, "crop": req.crop, "season": req.season,
            "area": area, "irrigation_coverage": irrig, "temp_anomaly": delta_t,
            "rain_pct": req.rain_pct_change or 0.0, "heat_days_35": heat_days_35
        },
        "baseline_yield": base_yield,
        "voting_ensemble": {
            "yield": voting_pred,
            "delta": voting_delta,
            "pct_change": voting_pct,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper
        },
        "xgboost": {
            "yield": xgb_pred,
            "delta": xgb_delta,
            "pct_change": xgb_pct
        },
        "risk": {
            "level": risk_level,
            "color": risk_color
        },
        "advisories": advisories,
        "factors": factors
    }

@app.get("/api/cmip6")
def get_cmip6_data(crop: Optional[str] = None):
    df = CACHE.get('cmip6_df')
    if df is None or df.empty:
        return []
    
    if crop and crop.lower() != 'all':
        sub = df[df['Crop'].str.lower() == crop.lower()]
    else:
        sub = df.copy()
        
    records = sub.to_dict(orient='records')
    return records

@app.get("/api/leaderboard")
def get_leaderboard():
    df = CACHE.get('leaderboard_df')
    if df is None or df.empty:
        return []
    return df.to_dict(orient='records')

# Serve static dashboard files
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "AgriVision AI API running. Please place static files in dashboard/static/."})

if __name__ == '__main__':
    import socket, threading, time, webbrowser, uvicorn

    def find_port(start=8000):
        for p in range(start, start + 50):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(('127.0.0.1', p)) != 0:
                    return p
        return start

    port = find_port(8000)
    url = f"http://127.0.0.1:{port}"
    print(f"\n[AgriVision AI] Starting server on {url} ...")

    def open_b():
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=open_b, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port)
