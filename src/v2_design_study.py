"""
Phase G (v2) step 1 - design study on rolling-origin CV (2011-2015 validation years).
Chooses the feature set and target form WITHOUT touching the 2016-2019 test set.

Also runs one diagnostic on the test set (reported, not used for selection):
the original Phase E XGBoost settings on the original features, with the buggy
same-year lags vs corrected lags, to quantify how much the lag bug inflated the score.
"""
import sys, os, json, time
import numpy as np, pandas as pd
import xgboost as xgb
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *

OLD_XGB = dict(n_estimators=725, max_depth=8, learning_rate=0.017194679179804336, subsample=0.6487015415880426,
               colsample_bytree=0.5514796544410616, min_child_weight=7, gamma=0.2721227861194785,
               reg_alpha=0.07569758725355015, reg_lambda=2.46e-7, random_state=SEED, n_jobs=16, tree_method="hist")

df = load_base()
FIX_OLDSET = BASE[:1] + ["Area"] + SOIL + IRRIG + CLIMATE + NDVI + ["Area_Log", "Rainfall_Sq", "GDD_x_NDVI_peak",
             "SPI3_x_IrrigFrac", "VPD_x_DryDays", "HeatStress_x_RainfedFrac", "Yield_Lag1", "Yield_Lag2", "Temp_Range"] + TE_COLS
VARIANTS = {
    "A_fixed_lags_only":        dict(feats=FIX_OLDSET, target="raw"),
    "B_plus_history":           dict(feats=ALL_FEATURES, target="raw"),
    "C_plus_history_log":       dict(feats=ALL_FEATURES, target="log"),
    "D_plus_history_anomaly":   dict(feats=ALL_FEATURES, target="anom"),
}


def baseline_of(frame, fill_map):
    b = frame["Yield_HistMean"].copy()
    fb = frame[["Crop", "Season"]].astype(str).agg("|".join, axis=1).map(fill_map)
    return b.fillna(fb).fillna(np.mean(list(fill_map.values())))


def fit_predict(tr, va, feats, target):
    fill_map = tr.assign(k=tr[["Crop", "Season"]].astype(str).agg("|".join, axis=1)).groupby("k")[TARGET].mean().to_dict()
    y = tr[TARGET].to_numpy()
    if target == "log":
        yt = np.log1p(y)
    elif target == "anom":
        yt = y - baseline_of(tr, fill_map).to_numpy()
    else:
        yt = y
    m = xgb.XGBRegressor(**OLD_XGB)
    m.fit(tr[feats].astype(np.float32), yt)
    p = m.predict(va[feats].astype(np.float32))
    if target == "log":
        p = np.expm1(p)
    elif target == "anom":
        p = p + baseline_of(va, fill_map).to_numpy()
    return np.maximum(p, 0.0)


out = {}
for name, cfg in VARIANTS.items():
    t0 = time.time(); ys, ps, fold_r2 = [], [], []
    for v in CV_VAL_YEARS:
        trm = (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < v)
        tr, (va,) = add_target_encodings(df[trm], [df[df["Year"] == v]])
        p = fit_predict(tr, va, cfg["feats"], cfg["target"])
        ys.append(va[TARGET].to_numpy()); ps.append(p); fold_r2.append(metrics(va[TARGET], p)["R2"])
    m = metrics(np.concatenate(ys), np.concatenate(ps))
    m["fold_R2_mean"] = float(np.mean(fold_r2)); m["fold_R2"] = [round(x, 4) for x in fold_r2]
    out[name] = m
    print(f"{name:26s} CV R2={m['R2']:.4f} RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f} folds={m['fold_R2']} ({time.time()-t0:.0f}s)", flush=True)

# ---------------- diagnostic on the test set: old lag bug vs fixed lags ----------------
old = pd.read_csv(DATA_PATH).sort_values(["District", "Crop", "Year"]).reset_index(drop=True)
old["Yield_Lag1_bug"] = old.groupby(["District", "Crop"])[TARGET].shift(1)
old["Yield_Lag2_bug"] = old.groupby(["District", "Crop"])[TARGET].shift(2)
bug = df.merge(old[UNIT + ["Year", "Yield_Lag1_bug", "Yield_Lag2_bug"]], on=UNIT + ["Year"], how="left")
trm = year_mask(bug, *TRAIN_YEARS); tem = year_mask(bug, *TEST_YEARS)
diag = {}
for label, (l1, l2) in {"buggy_same_year_lags": ("Yield_Lag1_bug", "Yield_Lag2_bug"),
                        "fixed_season_lags": ("Yield_Lag1", "Yield_Lag2")}.items():
    b2 = bug.copy(); b2["L1"] = b2[l1]; b2["L2"] = b2[l2]
    # old-style fill (training-year crop mean) and old-style in-sample target encoding
    cm = b2[trm].groupby("Crop")[TARGET].mean()
    b2["L1"] = b2["L1"].fillna(b2["Crop"].map(cm)); b2["L2"] = b2["L2"].fillna(b2["Crop"].map(cm))
    for c in CAT_COLS:
        mp = b2[trm].groupby(c)[TARGET].mean(); b2[c + "_te"] = b2[c].map(mp).fillna(b2[trm][TARGET].mean())
    feats = [f for f in FIX_OLDSET if f not in ("Yield_Lag1", "Yield_Lag2")] + ["L1", "L2"]
    m = xgb.XGBRegressor(**OLD_XGB).fit(b2[trm][feats].astype(np.float32), b2[trm][TARGET])
    diag[label] = metrics(b2[tem][TARGET], m.predict(b2[tem][feats].astype(np.float32)))
    print(f"DIAG {label:22s} TEST R2={diag[label]['R2']:.4f} RMSE={diag[label]['RMSE']:.4f}", flush=True)

json.dump({"cv_design": out, "test_diagnostic_lag_bug": diag}, open(os.path.join(RESULTS_V2, "design_study.json"), "w"), indent=2)
print("saved", os.path.join(RESULTS_V2, "design_study.json"))
