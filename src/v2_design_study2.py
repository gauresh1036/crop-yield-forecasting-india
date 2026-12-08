"""Phase G (v2) design study round 2 - variants of the anomaly target (rolling CV only, no test data)."""
import sys, os, json, time
import numpy as np, pandas as pd
import xgboost as xgb
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *

OLD_XGB = dict(n_estimators=725, max_depth=8, learning_rate=0.0172, subsample=0.6487, colsample_bytree=0.5515,
               min_child_weight=7, gamma=0.2721, reg_alpha=0.0757, reg_lambda=2.46e-7,
               random_state=SEED, n_jobs=16, tree_method="hist")

df = load_base()
# past-only area history (sown/harvested area relative to the unit's own past)
ah = []
for _, g in df.groupby("_unit", sort=False):
    yrs, a = g["Year"].to_numpy(), g["Area"].to_numpy(float)
    ah += [a[yrs < y].mean() if (yrs < y).any() else np.nan for y in yrs]
df["Area_HistMean"] = ah
df["Area_Ratio"] = df["Area"] / df["Area_HistMean"]


def run(name, feats, base_col="Yield_HistMean"):
    t0 = time.time(); ys, ps, fr = [], [], []
    for v in CV_VAL_YEARS:
        trm = (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < v)
        tr, (va,) = add_target_encodings(df[trm], [df[df["Year"] == v]])
        k_tr = tr[["Crop", "Season"]].astype(str).agg("|".join, axis=1)
        fill = tr.groupby(k_tr)[TARGET].mean()
        def base(f):
            b = f[base_col].copy()
            if base_col != "Yield_HistMean":
                b = b.fillna(f["Yield_HistMean"])
            return b.fillna(f[["Crop", "Season"]].astype(str).agg("|".join, axis=1).map(fill)).fillna(fill.mean()).to_numpy()
        m = xgb.XGBRegressor(**OLD_XGB).fit(tr[feats].astype(np.float32), tr[TARGET].to_numpy() - base(tr))
        p = np.maximum(m.predict(va[feats].astype(np.float32)) + base(va), 0)
        ys.append(va[TARGET].to_numpy()); ps.append(p); fr.append(metrics(va[TARGET], p)["R2"])
    r = metrics(np.concatenate(ys), np.concatenate(ps)); r["fold_R2"] = [round(x, 4) for x in fr]
    print(f"{name:34s} CV R2={r['R2']:.4f} RMSE={r['RMSE']:.4f} MAE={r['MAE']:.4f} folds={r['fold_R2']} ({time.time()-t0:.0f}s)", flush=True)
    return r


F = list(ALL_FEATURES)
res = {
    "D_ref_anomaly_histmean": run("D_ref_anomaly_histmean", F),
    "E_baseline_roll3": run("E_baseline_roll3", F, "Yield_Roll3"),
    "E2_baseline_trend": run("E2_baseline_trend", F, "Yield_TrendPred"),
    "F_no_year": run("F_no_year", [f for f in F if f != "Year"]),
    "G_plus_area_ratio": run("G_plus_area_ratio", F + ["Area_Ratio"]),
    "H_no_district_te": run("H_no_district_te", [f for f in F if f != "District_te"]),
}
json.dump(res, open(os.path.join(RESULTS_V2, "design_study2.json"), "w"), indent=2)
