"""
Phase G (v2.1) - extra data-quality and significance checks requested during review.
1. Ablation significance: district-cluster bootstrap of the R2 difference for key ablation pairs.
2. Units/outliers behind high Maize and Tamil Nadu RMSE; cotton unit check (lint vs seed cotton).
3. Missing-value shares before imputation; raw-variable list with resolution.
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *
from v2_tune import make_model, fit_model, FEATURES, CFG

P = json.load(open(os.path.join(V2_DIR, "best21_xgboost.json")))["params"]
df = load_base(); trm, tem = year_mask(df, *TRAIN_YEARS), year_mask(df, *TEST_YEARS)
out = {}


def run(feats, target):
    tr, (te,) = add_target_encodings(df[trm], [df[tem]], pool=pool_for(df, trm))
    lin = fit_lin(tr) if (target == "anom" and CFG.get("lin_base")) else None
    btr, bte = (baseline(tr, lin=lin), baseline(te, lin=lin)) if target == "anom" else (0.0, 0.0)
    ps = [fit_model(make_model("xgboost", P, 16, s), tr[feats].to_numpy(np.float32), tr[TARGET].to_numpy() - btr).predict(te[feats].to_numpy(np.float32)) for s in (42, 43)]
    return np.maximum(np.mean(ps, 0) + bte, 0), te


base_nh = [f for f in FEATURES if f in set(BASE + ["Crop_te", "Season_te"])]
clim = [f for f in FEATURES if f in CLIMATE_LIKE]
ndvi = [f for f in FEATURES if f in NDVI_LIKE and f not in NDVI_ENG]
soil = SOIL + IRRIG
sets = {
    "nohist_base": ([f for f in FEATURES if f in set(base_nh)], "raw"),
    "nohist_climate": ([f for f in FEATURES if f in set(base_nh + clim)], "raw"),
    "nohist_all": ([f for f in FEATURES if f in set(base_nh + clim + ndvi + soil + NDVI_ENG + IRRIG_ENG)], "raw"),
    "hist_base": ([f for f in FEATURES if f in set(base_nh + HISTORY + ["State_te", "District_te"])], "anom"),
    "hist_climate": ([f for f in FEATURES if f in set(base_nh + HISTORY + ["State_te", "District_te"] + clim)], "anom"),
    "hist_all": (FEATURES, "anom"),
}
pred = {}
for k, (f, t) in sets.items():
    pred[k], te = run(f, t)
y = te[TARGET].to_numpy(); cl = (te["State"] + "|" + te["District"]).to_numpy(); u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
rng = np.random.default_rng(SEED)
from sklearn.metrics import r2_score
pairs = [("nohist_climate", "nohist_base"), ("nohist_all", "nohist_climate"), ("hist_climate", "hist_base"), ("hist_all", "hist_climate"), ("hist_all", "hist_base")]
boots = {p: [] for p in pairs}
for _ in range(1000):
    i = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
    for a, b in pairs:
        boots[(a, b)].append(r2_score(y[i], pred[a][i]) - r2_score(y[i], pred[b][i]))
rows = []
for a, b in pairs:
    d = np.array(boots[(a, b)])
    rows.append({"comparison": f"{a} vs {b}", "R2_a": r2_score(y, pred[a]), "R2_b": r2_score(y, pred[b]), "diff": r2_score(y, pred[a]) - r2_score(y, pred[b]),
                 "ci_lo": np.quantile(d, 0.025), "ci_hi": np.quantile(d, 0.975), "p_value": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
sig = pd.DataFrame(rows).round(4); sig.to_csv(os.path.join(RESULTS_V2, "v21_ablation_significance.csv"), index=False); print(sig.to_string(index=False))

# units / outliers
raw = pd.read_csv(DATA_PATH)
print("\nYield by crop (t/ha):\n", raw.groupby("Crop")[TARGET].describe()[["mean", "50%", "max"]].round(2).to_string())
tn = raw[(raw.State == "Tamil Nadu") & (raw.Crop == "Maize")]
print("\nTamil Nadu maize by season:\n", tn.groupby("Season")[TARGET].describe()[["count", "mean", "max"]].round(2).to_string())
print("TN maize test-year mean by year:", tn[tn.Year >= 2015].groupby("Year")[TARGET].mean().round(2).to_dict())
print("Maize mean yield by state:", raw[raw.Crop == "Maize"].groupby("State")[TARGET].mean().round(2).to_dict())
print("Rows > 8 t/ha:", int((raw[TARGET] > 8).sum()), raw[raw[TARGET] > 8].groupby(["State", "Crop"]).size().to_dict())
# missing before imputation (rebuilt climate file + main dataset)
clim_raw = pd.read_csv(CLIM_PATH)
miss = {"main dataset (all columns)": float(raw.isna().mean().mean() * 100),
        "season-specific temperature (ERA5 daily)": float(clim_raw["Tmax_S"].isna().mean() * 100),
        "irrigation imputed (flag)": float(df["Irrig_Imputed"].mean() * 100),
        "yield history: no previous-year yield": float(df["Yield_Lag1"].isna().mean() * 100),
        "yield history: no past data at all": float((df["Yield_HistCount"] == 0).mean() * 100)}
print("\nMissing / imputed (%):", {k: round(v, 2) for k, v in miss.items()})
json.dump({"missing_pct": miss}, open(os.path.join(RESULTS_V2, "v21_data_quality_checks.json"), "w"), indent=2)
