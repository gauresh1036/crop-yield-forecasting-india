"""
Phase G (v2.1) extras for the paper's novelty section (uses the tuned v2.1 settings; no new tuning):
1. Score-inflation analysis: the same XGBoost / Random Forest evaluated under common but leaky
   protocols (random row splits, buggy same-year lags) vs the strict out-of-time protocol.
2. Anomaly R2 (skill at predicting year-to-year change, y - unit past mean) for XGBoost, Random Forest
   and the naive 3-year average; exact scores with and without Tamil Nadu 2016.
3. Crop x state skill map (vs the 3-year moving average).
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *
from v2_tune import make_model, fit_model, FEATURES, CFG
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BEST = {m: json.load(open(os.path.join(V2_DIR, f"best21_{m}.json")))["params"] for m in ["xgboost", "random_forest"]}
SEEDS = (42, 43, 44)
df = load_base()
trm, tem = year_mask(df, *TRAIN_YEARS), year_mask(df, *TEST_YEARS)


def fit_pred(m, tr, te, feats=FEATURES, seeds=SEEDS):
    lin = fit_lin(tr) if CFG.get("lin_base") else None
    btr, bte = baseline(tr, lin=lin), baseline(te, lin=lin)
    w = sample_weights(tr, CFG)
    ps = [fit_model(make_model(m, BEST[m], 16, s), tr[feats].to_numpy(np.float32), tr[TARGET].to_numpy() - btr, w).predict(te[feats].to_numpy(np.float32)) for s in seeds]
    return np.maximum(np.mean(ps, 0) + bte, 0)


# ---------------- 2. exact test scores, anomaly R2, TN-2016 exclusion
tr, (te,) = add_target_encodings(df[trm], [df[tem]], pool=pool_for(df, trm))
y = te[TARGET].to_numpy(); hist = baseline(te)
roll3 = te["Yield_Roll3"].fillna(pd.Series(hist, index=te.index)).to_numpy()
preds = {"XGBoost": fit_pred("xgboost", tr, te), "Random Forest": fit_pred("random_forest", tr, te), "Naive 3-year average": roll3}
tn16 = ((te["State"] == "Tamil Nadu") & (te["Year"] == 2016)).to_numpy()
rows = []
for k, p in preds.items():
    a = metrics(y, p); b = metrics(y[~tn16], p[~tn16])
    an = 1 - np.sum(((y - hist) - (p - hist)) ** 2) / np.sum(((y - hist) - (y - hist).mean()) ** 2)
    an_b = 1 - np.sum(((y - hist)[~tn16] - (p - hist)[~tn16]) ** 2) / np.sum(((y - hist)[~tn16] - (y - hist)[~tn16].mean()) ** 2)
    rows.append({"Model": k, "Test_R2_all": a["R2"], "Test_RMSE_all": a["RMSE"], "Test_R2_excl_TN2016": b["R2"], "Test_RMSE_excl_TN2016": b["RMSE"],
                 "Anomaly_R2_all": an, "Anomaly_R2_excl_TN2016": an_b})
sc = pd.DataFrame(rows).round(4); sc.to_csv(os.path.join(RESULTS_V2, "v21_headline_scores.csv"), index=False); print(sc.to_string(index=False))

# ---------------- 1. inflation analysis (XGBoost, 1 seed each for speed)
old = pd.read_csv(DATA_PATH).sort_values(["District", "Crop", "Year"]).reset_index(drop=True)
old["L1b"] = old.groupby(["District", "Crop"])[TARGET].shift(1); old["L2b"] = old.groupby(["District", "Crop"])[TARGET].shift(2)
dfb = df.merge(old[UNIT + ["Year", "L1b", "L2b"]], on=UNIT + ["Year"], how="left")
dfb["Yield_Lag1"], dfb["Yield_Lag2"] = dfb["L1b"], dfb["L2b"]
allm = year_mask(df, 2001, 2019)
inf = []


def random_cv(frame, label, in_sample_te):
    ys, ps = [], []
    data = frame[allm].reset_index(drop=True)
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(data):
        trf, tef = data.iloc[a], data.iloc[b]
        if in_sample_te:   # common practice: plain target means from the training rows
            maps, g = fit_te_maps(trf); trf, tef = apply_te(trf, maps, g), apply_te(tef, maps, g)
        else:
            trf, (tef,) = add_target_encodings(trf, [tef], pool=trf)
        ps.append(fit_pred("xgboost", trf, tef, seeds=(42,))); ys.append(tef[TARGET].to_numpy())
    m = metrics(np.concatenate(ys), np.concatenate(ps)); inf.append({"Protocol": label, "R2": m["R2"], "RMSE": m["RMSE"]}); print(label, round(m["R2"], 4), flush=True)


random_cv(dfb, "Random 5-fold split + same-year lag leak + in-sample encodings (common in literature)", True)
random_cv(df, "Random 5-fold split, corrected features", False)
trb, (teb,) = add_target_encodings(dfb[trm], [dfb[tem]], pool=pool_for(dfb, trm))
m = metrics(teb[TARGET], fit_pred("xgboost", trb, teb, seeds=(42,))); inf.append({"Protocol": "Out-of-time test 2016-2019 + same-year lag leak", "R2": m["R2"], "RMSE": m["RMSE"]})
m = metrics(y, preds["XGBoost"]); inf.append({"Protocol": "Out-of-time test 2016-2019, corrected (this study)", "R2": m["R2"], "RMSE": m["RMSE"]})
infd = pd.DataFrame(inf).round(4); infd.to_csv(os.path.join(RESULTS_V2, "v21_inflation_analysis.csv"), index=False); print(infd.to_string(index=False))
plt.figure(figsize=(10, 4.5)); plt.barh(infd["Protocol"][::-1], infd["R2"][::-1], color=["#2a6f97", "#61a5c2", "#e9a03b", "#d62828"])
for i, v in enumerate(infd["R2"][::-1]): plt.text(v + 0.005, i, f"{v:.3f}", va="center")
plt.xlabel("R² (same XGBoost model)"); plt.title("How evaluation protocol inflates reported accuracy"); plt.xlim(0, 1.05)
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_inflation_analysis.png"), dpi=180); plt.close()

# ---------------- 3. crop x state skill map
cs = pd.read_csv(os.path.join(RESULTS_V2, "v21_per_crop_state.csv")).pivot(index="Crop", columns="State", values="Skill_vs_Roll3")
plt.figure(figsize=(9, 5)); im = plt.imshow(cs.values, cmap="RdBu", vmin=-0.5, vmax=0.5)
plt.xticks(range(cs.shape[1]), cs.columns, rotation=20); plt.yticks(range(cs.shape[0]), cs.index)
for i in range(cs.shape[0]):
    for j in range(cs.shape[1]):
        if not np.isnan(cs.values[i, j]): plt.text(j, i, f"{cs.values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="MSE skill vs 3-year average"); plt.title("Where does machine learning beat the 3-year average? (champion, test 2016-2019)")
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_skill_map_crop_state.png"), dpi=180); plt.close()
print("done")
