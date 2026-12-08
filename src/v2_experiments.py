"""
Phase G (v2.1) - final models, model comparison and research experiments.

Protocol (stated exactly): features, hyperparameters, ensemble weights and the champion are chosen
on rolling-origin CV (validation years 2011-2015, each trained on earlier years). The headline test
is a ONE-YEAR-AHEAD HINDCAST on 2016-2019: model parameters, encodings and fills are fixed at 2015,
and for test year t the history inputs include observed yields up to t-1 (including earlier test
years), exactly as in the original Phase E protocol. A stricter fixed-origin variant (history frozen
at 2015) and a retrain-every-year rolling-origin variant are also reported.
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *
from v2_tune import make_model, fit_model, FEATURES, CFG, TAG

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T0 = time.time()
THREADS = 16
MODEL_NAMES = ["xgboost", "lightgbm", "catboost", "random_forest", "extra_trees", "mlp", "ridge"]
LABEL = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost", "random_forest": "Random Forest",
         "extra_trees": "Extra Trees", "mlp": "Neural Network (MLP)", "ridge": "Ridge Regression (linear)",
         "voting": "Voting Ensemble (XGB+LGBM+CatBoost)", "weighted": "Weighted Ensemble (cross-fitted NNLS)",
         "stacking": "Stacking Ensemble (cross-fitted Ridge)", "naive_hist": "Naive: district past mean",
         "naive_lag1": "Naive: last year's yield", "naive_roll3": "Naive: 3-year moving average",
         "naive_trend": "Naive: district linear trend", "naive_mean3": "Naive: mean of past mean, 3-yr average, trend"}
BOOSTERS = ["xgboost", "lightgbm", "catboost"]
ENS = ["voting", "weighted", "stacking"]
NAIVE = ["naive_hist", "naive_lag1", "naive_roll3", "naive_trend", "naive_mean3"]
SEEDS = {"xgboost": (42, 43, 44, 45, 46), "lightgbm": (42, 43, 44, 45, 46), "catboost": (42, 43, 44, 45, 46),
         "random_forest": (42, 43, 44), "extra_trees": (42, 43, 44), "mlp": (42, 43, 44), "ridge": (42,)}
QUICK = {"xgboost": (42, 43)}
MIN_TRIALS = {"xgboost": 100, "lightgbm": 100, "catboost": 100, "random_forest": 100, "extra_trees": 100, "mlp": 30, "ridge": 20}
SMOKE = os.environ.get("V2_SMOKE") == "1"   # tiny end-to-end code-path test; writes to V2_SMOKE_DIR only
if SMOKE:
    _sd = os.environ["V2_SMOKE_DIR"]
    RESULTS_V2, VIS_V2, MODELS_V2 = (os.path.join(_sd, x) for x in ("results", "vis", "models"))
    for _d in (RESULTS_V2, VIS_V2, MODELS_V2):
        os.makedirs(_d, exist_ok=True)
    import shutil; shutil.copy(os.path.join(WORK_DIR, "results", "design_study.json"), RESULTS_V2)
    SMALL = {"xgboost": dict(n_estimators=40, max_depth=4, learning_rate=0.1), "lightgbm": dict(n_estimators=40, verbose=-1),
             "catboost": dict(iterations=40, depth=4), "random_forest": dict(n_estimators=20, max_depth=8),
             "extra_trees": dict(n_estimators=20, max_depth=8), "mlp": dict(hidden_layer_sizes=(16,), batch_size=256),
             "ridge": dict(alpha=1.0)}
    SEEDS = {m: (42,) for m in SEEDS}
BEST, WARN = {}, []
for m in MODEL_NAMES:
    if SMOKE:
        BEST[m] = {"params": SMALL[m], "n_trials": 0, "tag": TAG}; continue
    b = json.load(open(os.path.join(V2_DIR, f"best21_{m}.json")))
    if b.get("tag") != TAG:
        raise SystemExit(f"best21_{m}.json was tuned for tag {b.get('tag')}, current tag {TAG}: re-tune first")
    if b["n_trials"] < MIN_TRIALS[m]:
        WARN.append(f"{m}: only {b['n_trials']} trials (planned {MIN_TRIALS[m]})")
    BEST[m] = b


def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def save(df_, name):
    df_.to_csv(os.path.join(RESULTS_V2, name), index=False)


def naive_preds(f):
    b = pd.Series(baseline(f), index=f.index)
    roll3 = f["Yield_Roll3"].fillna(b); trend = f["Yield_TrendPred"].fillna(roll3)
    m3 = f[["Yield_HistMean", "Yield_Roll3", "Yield_TrendPred"]].mean(1).fillna(b)
    return {"naive_hist": b.to_numpy(), "naive_lag1": f["Yield_Lag1"].fillna(b).to_numpy(), "naive_roll3": roll3.to_numpy(),
            "naive_trend": trend.to_numpy(), "naive_mean3": m3.to_numpy()}


def fit_predict(df, tr_mask, te_rows, models, feats=FEATURES, target="anom", seeds=None, pool=None, cfg=CFG):
    """Fit models on df[tr_mask]; predict te_rows (a frame). Returns preds dict, encoded test frame, fitted dict."""
    seeds = SEEDS if seeds is None else seeds
    pool = pool_for(df, tr_mask) if pool is None else pool
    tr, (te,) = add_target_encodings(df[tr_mask], [te_rows], pool=pool)
    lin = fit_lin(tr) if (target == "anom" and cfg.get("lin_base")) else None
    btr, bte = (baseline(tr, lin=lin), baseline(te, lin=lin)) if target == "anom" else (0.0, 0.0)
    w = sample_weights(tr, cfg)
    Xtr, ytr, Xte = tr[feats].to_numpy(np.float32), tr[TARGET].to_numpy() - btr, te[feats].to_numpy(np.float32)
    preds, fitted = {}, {}
    for m in models:
        ss = seeds.get(m, (SEED,))
        mdls = [fit_model(make_model(m, BEST[m]["params"], THREADS, s), Xtr, ytr, w) for s in ss]
        preds[m] = np.maximum(np.mean([md.predict(Xte) for md in mdls], 0) + bte, 0)
        fitted[m] = mdls
    fitted["__lin__"] = lin
    return preds, te, fitted


def nnls_w(P, y):
    from scipy.optimize import nnls
    w, _ = nnls(P, y); return w / w.sum() if w.sum() > 0 else np.full(P.shape[1], 1 / P.shape[1])


def ens_apply(kind, P, params):
    if kind == "voting":
        return P[:, [MODEL_NAMES.index(b) for b in BOOSTERS]].mean(1)
    if kind == "weighted":
        return P @ params["weights"]
    return np.maximum(P @ params["coef"] + params["intercept"], 0)


def ens_fit(P, y):
    from sklearn.linear_model import RidgeCV
    r = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]).fit(P, y)
    return {"weighted": {"weights": nnls_w(P, y)}, "stacking": {"coef": r.coef_, "intercept": float(r.intercept_), "alpha": float(r.alpha_)}}


df = load_base()
trm, tem = year_mask(df, *TRAIN_YEARS), year_mask(df, *TEST_YEARS)
log(f"tag={TAG} features={len(FEATURES)} cfg={CFG} train={trm.sum()} test={tem.sum()} warnings={WARN}")

# ------------------------------------------------------------ 1. OOF CV predictions
log("1. rolling-origin CV out-of-fold predictions (multi-seed)")
oof = {m: [] for m in MODEL_NAMES}; oof_y, oof_meta, oof_naive = [], [], {k: [] for k in NAIVE}
for v in CV_VAL_YEARS:
    fm = (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < v)
    p, va, _ = fit_predict(df, fm, df[df["Year"] == v], MODEL_NAMES)
    for m in MODEL_NAMES:
        oof[m].append(p[m])
    for k, a in naive_preds(va).items():
        oof_naive[k].append(a)
    oof_y.append(va[TARGET].to_numpy()); oof_meta.append(va[["State", "District", "Crop", "Season", "Year", "Yield_ScaleSD"]])
    log(f"   fold {v} done")
oof = {m: np.concatenate(a) for m, a in oof.items()}; oof_naive = {k: np.concatenate(a) for k, a in oof_naive.items()}
oof_y = np.concatenate(oof_y); oof_meta = pd.concat(oof_meta, ignore_index=True)
P_oof = np.column_stack([oof[m] for m in MODEL_NAMES])

# cross-fitted ensembles: weights for year v are fitted on the other CV years only
ens_oof = {e: np.zeros(len(oof_y)) for e in ENS}
for v in CV_VAL_YEARS:
    k = (oof_meta["Year"] == v).to_numpy()
    prm = ens_fit(P_oof[~k], oof_y[~k])
    for e in ENS:
        ens_oof[e][k] = ens_apply(e, P_oof[k], prm.get(e))
FINAL_ENS = ens_fit(P_oof, oof_y)
cv_rows = [{"key": k, "Model": LABEL[k], **metrics(oof_y, a), "n_trials": BEST[k]["n_trials"] if k in BEST else None}
           for k, a in list(oof.items()) + list(ens_oof.items()) + list(oof_naive.items())]
cv_df = pd.DataFrame(cv_rows).sort_values("RMSE").reset_index(drop=True)
CHAMP = cv_df[cv_df["key"].isin(MODEL_NAMES + ENS)].iloc[0]["key"]
save(cv_df.round(4), "v21_cv_results.csv")
log("CV leaderboard:\n" + cv_df[["Model", "R2", "RMSE", "MAE", "n_trials"]].round(4).to_string(index=False))
log("CHAMPION (chosen on CV):", CHAMP)
champ_oof = ens_oof[CHAMP] if CHAMP in ENS else oof[CHAMP]
CHAMP_MEMBERS = MODEL_NAMES if CHAMP in ("weighted", "stacking") else (BOOSTERS if CHAMP == "voting" else [CHAMP])


def champ_from(preds):
    if CHAMP in ENS:
        P = np.column_stack([preds[m] if m in preds else np.zeros_like(next(iter(preds.values()))) for m in MODEL_NAMES])
        return ens_apply(CHAMP, P, FINAL_ENS.get(CHAMP))
    return preds[CHAMP]


# ------------------------------------------------------------ 2. test (one-year-ahead hindcast)
log("2. fit on 2001-2015, evaluate 2016-2019")
tp, te, fitted = fit_predict(df, trm, df[tem], MODEL_NAMES)
y = te[TARGET].to_numpy()
P_te = np.column_stack([tp[m] for m in MODEL_NAMES])
for e in ENS:
    tp[e] = ens_apply(e, P_te, FINAL_ENS.get(e))
tp.update(naive_preds(te))
yc = tp[CHAMP]
mse_roll3 = np.mean((y - tp["naive_roll3"]) ** 2)
best_naive_cv = cv_df[cv_df["key"].isin(NAIVE)].iloc[0]["key"]
rows = []
for k in MODEL_NAMES + ENS + NAIVE:
    mm = metrics(y, tp[k]); cvr = cv_df.set_index("key").loc[k]
    rows.append({"key": k, "Model": LABEL[k], **mm, "Skill_vs_Roll3": 1 - np.mean((y - tp[k]) ** 2) / mse_roll3,
                 f"Skill_vs_{best_naive_cv}": 1 - np.mean((y - tp[k]) ** 2) / np.mean((y - tp[best_naive_cv]) ** 2),
                 "CV_R2": cvr["R2"], "CV_RMSE": cvr["RMSE"], "Champion": k == CHAMP})
test_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
save(test_df.round(4), "v21_test_results.csv")
log("TEST:\n" + test_df[["Model", "R2", "RMSE", "MAE", "Skill_vs_Roll3", "CV_R2"]].round(4).to_string(index=False))

# breakdowns (champion and the 3-year moving average side by side)
def by(cols):
    out = []
    for g, idx in te.groupby(cols).groups.items():
        pos = te.index.get_indexer(idx)
        if len(pos) < 5:
            continue
        mc, mr = metrics(y[pos], yc[pos]), metrics(y[pos], tp["naive_roll3"][pos])
        key = dict(zip(cols, g if isinstance(g, tuple) else (g,)))
        out.append({**key, "N": len(pos), "R2": mc["R2"], "RMSE": mc["RMSE"], "MAE": mc["MAE"], "MAPE_pct": mc["MAPE_pct"],
                    "rRMSE_pct": mc["rRMSE_pct"], "Pearson_r": mc["Pearson_r"], "R2_roll3": mr["R2"], "RMSE_roll3": mr["RMSE"],
                    "Skill_vs_Roll3": 1 - mc["RMSE"] ** 2 / mr["RMSE"] ** 2})
    return pd.DataFrame(out).round(4)
for cols, name in [(["Crop"], "v21_per_crop.csv"), (["State"], "v21_per_state.csv"), (["Year"], "v21_per_year.csv"),
                   (["Crop", "State"], "v21_per_crop_state.csv"), (["Crop", "Season"], "v21_per_crop_season.csv")]:
    save(by(cols), name)
pc = pd.read_csv(os.path.join(RESULTS_V2, "v21_per_crop.csv"))
macro_r2 = float(pc["R2"].mean())

# errors
err = te[["State", "District", "Crop", "Season", "Year"]].copy(); err["Actual"] = y; err["Predicted"] = yc; err["Error"] = yc - y
save(err.round(4), "v21_test_predictions.csv")
err["Abs"] = err["Error"].abs()
save(err.groupby(["State", "District", "Crop", "Season"]).agg(N=("Error", "size"), MAE=("Abs", "mean"), Bias=("Error", "mean"),
     MeanYield=("Actual", "mean")).reset_index().sort_values("MAE", ascending=False).head(20).round(3), "v21_error_worst_units.csv")

# ------------------------------------------------------------ 3. cluster bootstrap + significance
log("3. district-cluster bootstrap and paired tests")
cl = (te["State"] + "|" + te["District"]).to_numpy(); ucl = np.unique(cl); cidx = {c: np.where(cl == c)[0] for c in ucl}
rng = np.random.default_rng(SEED); B = 50 if SMOKE else 1000; boots = []; dmeans = {k: [] for k in MODEL_NAMES + ENS + NAIVE if k != CHAMP}
e2 = {k: (y - tp[k]) ** 2 for k in tp}
for _ in range(B):
    idx = np.concatenate([cidx[c] for c in rng.choice(ucl, len(ucl), replace=True)])
    boots.append(metrics(y[idx], yc[idx]))
    for k in dmeans:
        dmeans[k].append(np.mean(e2[CHAMP][idx] - e2[k][idx]))
bs = pd.DataFrame(boots)
boot = {k: {"point": metrics(y, yc)[k], "lo": float(bs[k].quantile(0.025)), "hi": float(bs[k].quantile(0.975))} for k in ["R2", "RMSE", "MAE", "MAPE_pct"]}
tests = []
for k, d in dmeans.items():
    d = np.array(d); p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    tests.append({"comparison": f"{LABEL[CHAMP]} vs {LABEL[k]}", "mean_sq_error_diff": float(np.mean(e2[CHAMP] - e2[k])), "p_value": p})
tests = pd.DataFrame(tests).sort_values("p_value").reset_index(drop=True)
m_ = len(tests); tests["p_holm"] = [min(1.0, max((m_ - j) * tests.loc[: j, "p_value"].max() for j in range(i + 1))) for i in range(m_)]
tests["significant_5pct"] = tests["p_holm"] < 0.05
save(tests.round(4), "v21_significance_tests.csv")

# ------------------------------------------------------------ 4. conformal intervals (scaled, Mondrian by crop)
log("4. conformal intervals")
def conformal_q(res_scaled, groups, level):
    q = {}
    for g in np.unique(groups):
        r = np.sort(res_scaled[groups == g]); n = len(r)
        q[g] = float(r[min(n - 1, int(np.ceil((n + 1) * level)) - 1)])
    allr = np.sort(res_scaled); q["__all__"] = float(allr[min(len(allr) - 1, int(np.ceil((len(allr) + 1) * level)) - 1)])
    return q
sc_oof = np.abs(oof_y - champ_oof) / oof_meta["Yield_ScaleSD"].to_numpy()
conf = {}
for lvl in (0.9, 0.95):
    q = conformal_q(sc_oof, oof_meta["Crop"].to_numpy(), lvl)
    half = te["Crop"].map(q).fillna(q["__all__"]).to_numpy() * te["Yield_ScaleSD"].to_numpy()
    cov = (y >= yc - half) & (y <= yc + half)
    conf[str(lvl)] = {"q_by_crop": q, "test_coverage": float(cov.mean()), "mean_width": float(2 * half.mean()),
                      "coverage_by_year": {int(k): float(v) for k, v in pd.Series(cov).groupby(te["Year"].to_numpy()).mean().items()},
                      "coverage_by_crop": {k: float(v) for k, v in pd.Series(cov).groupby(te["Crop"].to_numpy()).mean().items()},
                      "coverage_by_state": {k: float(v) for k, v in pd.Series(cov).groupby(te["State"].to_numpy()).mean().items()}}
log("coverage:", {k: round(v["test_coverage"], 3) for k, v in conf.items()})

# ------------------------------------------------------------ 5. rolling origin (retrain every year) + fixed origin
log("5. rolling-origin 2016-2019 (retrain each year) and fixed-origin (history frozen at 2015)")
ro_rows, ro_res = [], []
for v in CV_VAL_YEARS:
    k = (oof_meta["Year"] == v).to_numpy()
    ro_rows.append({"Year": v, "Role": "CV", "N": int(k.sum()), "R2": metrics(oof_y[k], champ_oof[k])["R2"],
                    "RMSE": metrics(oof_y[k], champ_oof[k])["RMSE"], "R2_roll3": metrics(oof_y[k], oof_naive["naive_roll3"][k])["R2"]})
for Y in range(2016, 2020):
    fm = (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < Y)
    p, tey, _ = fit_predict(df, fm, df[df["Year"] == Y], CHAMP_MEMBERS, seeds={m: SEEDS[m][:3] for m in CHAMP_MEMBERS})
    pc_ = champ_from(p); yy = tey[TARGET].to_numpy()
    ro_res.append(pd.DataFrame({"Crop": tey["Crop"].to_numpy(), "score": np.abs(yy - pc_) / tey["Yield_ScaleSD"].to_numpy()}))
    ro_rows.append({"Year": Y, "Role": "test (retrained)", "N": len(yy), "R2": metrics(yy, pc_)["R2"], "RMSE": metrics(yy, pc_)["RMSE"],
                    "R2_roll3": metrics(yy, naive_preds(tey)["naive_roll3"])["R2"]})
ro = pd.DataFrame(ro_rows).round(4); save(ro, "v21_rolling_origin.csv"); log("\n" + ro.to_string(index=False))
frz = df[tem].drop(columns=[c for c in HISTORY + ["Yield_HistSD"]]).merge(history_as_of(df, 2016), on="_unit", how="left")
frz["Yield_HistCount"] = frz["Yield_HistCount"].fillna(0)
_, frz_te, _ = fit_predict(df, trm, frz, [], seeds={})
mp = {m: np.maximum(np.mean([md.predict(frz_te[FEATURES].to_numpy(np.float32)) for md in fitted[m]], 0) + baseline(frz_te, lin=fitted["__lin__"]), 0) for m in MODEL_NAMES}
fixed_origin = metrics(frz_te[TARGET], champ_from(mp))
log("fixed-origin (history frozen at 2015):", {k: round(v, 4) for k, v in fixed_origin.items()})

# ------------------------------------------------------------ 6. leave-one-year-out with masked history (XGBoost)
log("6. leave-one-year-out (held-out year hidden from every history feature)")
loyo = []
for Y in ((2005, 2017) if SMOKE else range(2002, 2020)):
    dY = load_base(mask_years=(Y,))
    trY = (dY["Year"] >= TRAIN_YEARS[0]) & (dY["Year"] <= 2019) & (dY["Year"] != Y)
    p, tY, _ = fit_predict(dY, trY, dY[dY["Year"] == Y], ["xgboost"], seeds=QUICK, pool=dY[dY["Year"] != Y])
    loyo.append({"Held_out_year": Y, "N": len(tY), **metrics(tY[TARGET], p["xgboost"]),
                 "R2_roll3": metrics(tY[TARGET], naive_preds(tY)["naive_roll3"])["R2"]})
    log(f"   LOYO {Y}: R2={loyo[-1]['R2']:.3f}")
loyo = pd.DataFrame(loyo).round(4); save(loyo, "v21_loyo.csv")

# ------------------------------------------------------------ 7. data-source ablation (XGBoost)
log("7. data-source ablation")
sel_climate = [f for f in FEATURES if f in CLIMATE_LIKE]; sel_ndvi = [f for f in FEATURES if f in NDVI_LIKE and f not in NDVI_ENG]
GROUPS = {"Climate": [f for f in sel_climate if f not in IRRIG_ENG], "Soil+Irrigation": SOIL + IRRIG, "NDVI": sel_ndvi}
combos = [("Base only", []), ("Climate", ["Climate"]), ("Soil+Irrigation", ["Soil+Irrigation"]), ("NDVI", ["NDVI"]),
          ("Climate + Soil+Irrigation", ["Climate", "Soil+Irrigation"]), ("Climate + NDVI", ["Climate", "NDVI"]),
          ("Soil+Irrigation + NDVI", ["Soil+Irrigation", "NDVI"]), ("All three", ["Climate", "Soil+Irrigation", "NDVI"])]
abl = []
for arm in ["without yield history", "with yield history"]:
    for name, gs in combos:
        chosen = set(BASE + ["Crop_te", "Season_te"]) | set(sum([GROUPS[g] for g in gs], []))
        if "Climate" in gs and "NDVI" in gs: chosen |= set(NDVI_ENG)
        if "Climate" in gs and "Soil+Irrigation" in gs: chosen |= set(IRRIG_ENG)
        if arm == "with yield history": chosen |= set(HISTORY + ["State_te", "District_te"])
        feats = [f for f in FEATURES if f in chosen]
        p, _, _ = fit_predict(df, trm, df[tem], ["xgboost"], feats=feats, target="anom" if arm == "with yield history" else "raw", seeds=QUICK)
        abl.append({"Yield history": arm, "Data sources": name, "N_features": len(feats), **metrics(y, p["xgboost"])})
abl = pd.DataFrame(abl).round(4); save(abl, "v21_ablation.csv"); log("\n" + abl[["Yield history", "Data sources", "N_features", "R2", "RMSE"]].to_string(index=False))

# ------------------------------------------------------------ 8. forecast timing (early-season prediction)
log("8. forecast timing")
pre = ["Year", "Area_Lag1", "Irrig_Lag1"] + SOIL + HISTORY + TE_COLS
no_ndvi = [f for f in FEATURES if f not in NDVI_LIKE]
for extra in ["KDD30_S", "KDD34_S"] + MONTH_T + MONTH_R + ["Rain_Pre"]:
    if extra not in no_ndvi:
        no_ndvi.append(extra)
scen = [("Pre-season (before sowing)", pre), ("At sowing (+pre-season rain)", pre + ["Rain_Pre"]),
        ("1 month after sowing", pre + ["Rain_Pre", "Rain_M1", "Tmax_M1"]),
        ("2 months after sowing", pre + ["Rain_Pre", "Rain_M1", "Tmax_M1", "Rain_M2", "Tmax_M2"]),
        ("3 months after sowing", pre + ["Rain_Pre", "Rain_M1", "Tmax_M1", "Rain_M2", "Tmax_M2", "Rain_M3", "Tmax_M3"]),
        ("End of season, no satellite NDVI", no_ndvi), ("End of season, all features", FEATURES)]
tim = []
for name, feats in scen:
    p, _, _ = fit_predict(df, trm, df[tem], ["xgboost"], feats=feats, seeds=QUICK)
    tim.append({"Scenario": name, "N_features": len(feats), **metrics(y, p["xgboost"]), "Skill_vs_Roll3": 1 - np.mean((y - p["xgboost"]) ** 2) / mse_roll3})
tim = pd.DataFrame(tim).round(4); save(tim, "v21_forecast_timing.csv"); log("\n" + tim[["Scenario", "R2", "RMSE", "Skill_vs_Roll3"]].to_string(index=False))

# ------------------------------------------------------------ 9. spatial generalisation
log("9. spatial tests")
cold = [f for f in FEATURES if f not in HISTORY + ["District_te", "State_te"]]
def spatial(held_mask_fn, label):
    held = held_mask_fn(df); pool = df[(df["Year"] <= TRAIN_YEARS[1]) & ~held]   # held-out units never enter encodings
    p1, t1, _ = fit_predict(df, trm & ~held, df[tem & held], ["xgboost"], seeds=QUICK, pool=pool)
    p2, t2, _ = fit_predict(df, trm & ~held, df[tem & held], ["xgboost"], feats=cold, target="raw", seeds=QUICK, pool=pool)
    tr_cs = df[trm & ~held_mask_fn(df)].groupby(["Crop", "Season"])[TARGET].mean()
    naive_cs = t2[["Crop", "Season"]].apply(tuple, axis=1).map(tr_cs).fillna(df[trm][TARGET].mean()).to_numpy()
    return {"Test": label, "N": len(t1), "R2_own_records": metrics(t1[TARGET], p1["xgboost"])["R2"], "RMSE_own_records": metrics(t1[TARGET], p1["xgboost"])["RMSE"],
            "R2_cold_start": metrics(t2[TARGET], p2["xgboost"])["R2"], "RMSE_cold_start": metrics(t2[TARGET], p2["xgboost"])["RMSE"],
            "R2_naive_crop_season_mean": metrics(t2[TARGET], naive_cs)["R2"]}
sp = [spatial(lambda d, s=s: d["State"] == s, f"Held-out state: {s}") for s in sorted(df["State"].unique())]
from sklearn.model_selection import GroupKFold
dist = df["State"] + "|" + df["District"]
ud = []
for k, (_, b) in enumerate(GroupKFold(n_splits=5).split(df, groups=dist)):
    held = set(dist.iloc[b])
    ud.append(spatial(lambda d, h=held: (d["State"] + "|" + d["District"]).isin(h), f"Held-out districts fold {k+1}"))
sp = pd.DataFrame(sp + ud).round(4); save(sp, "v21_spatial.csv"); log("\n" + sp.to_string(index=False))

# ------------------------------------------------------------ 10. SHAP (XGBoost, seed 42)
log("10. SHAP")
import shap
Xte = te[FEATURES].astype(np.float32)
sv = shap.TreeExplainer(fitted["xgboost"][0]).shap_values(Xte.to_numpy())
imp = pd.DataFrame({"Feature": FEATURES, "Mean_abs_SHAP": np.abs(sv).mean(0)}).sort_values("Mean_abs_SHAP", ascending=False)
save(imp.round(5), "v21_shap_global.csv")
def family(f):
    if f in HISTORY: return "Yield history"
    if f in TE_COLS: return "Location/crop encodings"
    if f in NDVI_LIKE: return "Satellite NDVI"
    if f.endswith("_reg"): return "Regional weather shock"
    if f in CLIMATE_LIKE or f in IRRIG_ENG: return "Climate/weather"
    if f in SOIL + IRRIG: return "Soil & irrigation"
    return "Year/area"
fam = imp.assign(Family=imp["Feature"].map(family)).groupby("Family")["Mean_abs_SHAP"].sum().sort_values(ascending=False).reset_index()
save(fam.round(5), "v21_shap_families.csv")
save(pd.DataFrame({c: np.abs(sv[(te["Crop"] == c).to_numpy()]).mean(0) for c in sorted(te["Crop"].unique())}, index=FEATURES).round(5).reset_index().rename(columns={"index": "Feature"}), "v21_shap_by_crop.csv")
save(pd.DataFrame({s: np.abs(sv[(te["State"] == s).to_numpy()]).mean(0) for s in sorted(te["State"].unique())}, index=FEATURES).round(5).reset_index().rename(columns={"index": "Feature"}), "v21_shap_by_state.csv")
plt.figure(); shap.summary_plot(sv, Xte, max_display=20, show=False)
plt.title("SHAP: drivers of yield deviation from each district's own baseline (XGBoost)", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_shap_beeswarm.png"), dpi=180, bbox_inches="tight"); plt.close()
for c in sorted(te["Crop"].unique()):
    k = (te["Crop"] == c).to_numpy()
    plt.figure(); shap.summary_plot(sv[k], Xte[k], max_display=15, show=False); plt.title(f"SHAP - {c}", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, f"v21_shap_{c.replace('(', '').replace(')', '')}.png"), dpi=150, bbox_inches="tight"); plt.close()

# ------------------------------------------------------------ 11. figures
log("11. figures")
fig, ax = plt.subplots(1, 2, figsize=(14, 6)); cm = metrics(y, yc)
ax[0].scatter(y, yc, s=6, alpha=0.35, color="#2a6f97"); mx = max(y.max(), yc.max()); ax[0].plot([0, mx], [0, mx], "k--", lw=1)
ax[0].set_xlabel("Actual yield (t/ha)"); ax[0].set_ylabel("Predicted yield (t/ha)"); ax[0].set_title(f"{LABEL[CHAMP]}\nTest 2016-2019: R²={cm['R2']:.3f}, RMSE={cm['RMSE']:.3f}")
ax[1].hist(yc - y, bins=80, color="#61a5c2"); ax[1].set_xlabel("Prediction error (t/ha)"); ax[1].set_title("Residuals")
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_actual_vs_predicted.png"), dpi=180); plt.close()
lb = test_df.sort_values("R2")
plt.figure(figsize=(10, 7)); plt.barh(lb["Model"], lb["R2"], color=["#d62828" if k == CHAMP else ("#adb5bd" if k in NAIVE else "#2a6f97") for k in lb["key"]])
for i, v in enumerate(lb["R2"]): plt.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
plt.xlim(max(0, lb["R2"].min() - 0.05), lb["R2"].max() + 0.03); plt.xlabel("Test R² (2016-2019)"); plt.title("Model comparison (red = champion chosen on CV; grey = naive baselines)")
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_model_comparison.png"), dpi=180); plt.close()
plt.figure(figsize=(9, 5)); plt.plot(range(len(tim)), tim["R2"], "o-", color="#2a6f97")
plt.xticks(range(len(tim)), tim["Scenario"], rotation=25, ha="right", fontsize=8); plt.ylabel("Test R²"); plt.title("How early can yield be forecast? (XGBoost, test 2016-2019)")
plt.axhline(metrics(y, tp["naive_roll3"])["R2"], color="grey", ls=":", label="3-year moving average"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(VIS_V2, "v21_forecast_timing.png"), dpi=180); plt.close()
fig, ax = plt.subplots(figsize=(11, 6))
for arm, col, dx in [("without yield history", "#a9d6e5", -0.2), ("with yield history", "#2a6f97", 0.2)]:
    s = abl[abl["Yield history"] == arm]; ax.bar(np.arange(len(s)) + dx, s["R2"], width=0.4, color=col, label=arm)
ax.set_xticks(range(len(combos))); ax.set_xticklabels([c[0] for c in combos], rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Test R²"); ax.legend(); ax.set_title("Data-source ablation (XGBoost, test 2016-2019)"); plt.tight_layout()
plt.savefig(os.path.join(VIS_V2, "v21_ablation.png"), dpi=180); plt.close()

# ------------------------------------------------------------ 12. bundles
log("12. saving bundles")
def make_bundle(models, pool, conf_q):
    maps, gmean = fit_te_maps(pool)
    return {"champion": CHAMP, "label": LABEL[CHAMP], "members": CHAMP_MEMBERS, "models": {m: models[m] for m in CHAMP_MEMBERS},
            "ensemble": ({"kind": "mean", "members": BOOSTERS} if CHAMP == "voting" else
                         {"kind": "weights", "members": MODEL_NAMES, "weights": FINAL_ENS["weighted"]["weights"].tolist()} if CHAMP == "weighted" else
                         {"kind": "stack", "members": MODEL_NAMES, "coef": FINAL_ENS["stacking"]["coef"].tolist(), "intercept": FINAL_ENS["stacking"]["intercept"]} if CHAMP == "stacking" else None),
            "xgboost": models["xgboost"], "lin_base": models.get("__lin__"), "features": FEATURES, "cfg": CFG, "tag": TAG, "te_maps": maps, "te_gmean": gmean,
            "conformal_q_scaled": conf_q, "conformal_note": "interval = prediction +/- q[crop] * Yield_ScaleSD"}
joblib.dump(make_bundle(fitted, pool_for(df, trm), conf["0.9"]["q_by_crop"]), os.path.join(MODELS_V2, "v21_champion_train2001_2015.joblib"), compress=3)
allm = year_mask(df, 2001, 2019)
_, _, fit_all = fit_predict(df, allm, df[df["Year"] == 2019].head(5), sorted(set(CHAMP_MEMBERS) | {"xgboost"}), pool=df[df["Year"] <= 2019])
ro_sc = pd.concat(ro_res); q_dep = conformal_q(ro_sc["score"].to_numpy(), ro_sc["Crop"].to_numpy(), 0.9)
joblib.dump(make_bundle(fit_all, df[df["Year"] <= 2019], q_dep), os.path.join(MODELS_V2, "v21_champion_train2001_2019.joblib"), compress=3)

old = pd.read_csv(os.path.join(WORK_DIR, "results", "phase_e_results_original.csv")).iloc[0]
ds = json.load(open(os.path.join(RESULTS_V2, "design_study.json")))["test_diagnostic_lag_bug"]
proto = pd.DataFrame([
    {"Protocol": "Original Phase E (same-year lag leak, district-block CV)", "Test_R2": float(old["R2"]), "Test_RMSE": float(old["RMSE"]), "CV_R2": 0.8317},
    {"Protocol": "Same XGBoost, buggy lags reproduced", "Test_R2": ds["buggy_same_year_lags"]["R2"], "Test_RMSE": ds["buggy_same_year_lags"]["RMSE"], "CV_R2": None},
    {"Protocol": "Same XGBoost, corrected season lags", "Test_R2": ds["fixed_season_lags"]["R2"], "Test_RMSE": ds["fixed_season_lags"]["RMSE"], "CV_R2": None},
    {"Protocol": f"v2.1 champion ({LABEL[CHAMP]}), one-year-ahead hindcast", "Test_R2": cm["R2"], "Test_RMSE": cm["RMSE"], "CV_R2": float(cv_df.set_index('key').loc[CHAMP, 'R2'])},
    {"Protocol": "v2.1 champion, fixed origin (history frozen at 2015)", "Test_R2": fixed_origin["R2"], "Test_RMSE": fixed_origin["RMSE"], "CV_R2": None}]).round(4)
save(proto, "v21_protocol_sensitivity.csv")
summary = {"tag": TAG, "cfg": CFG, "n_features": len(FEATURES), "champion": CHAMP, "champion_label": LABEL[CHAMP],
           "cv": cv_df.set_index("key").loc[CHAMP, ["R2", "RMSE", "MAE"]].to_dict(), "test": cm, "macro_R2_per_crop": macro_r2,
           "skill_vs_roll3": float(1 - np.mean((y - yc) ** 2) / mse_roll3), "best_naive_cv": best_naive_cv,
           "cluster_bootstrap_95": boot, "conformal": conf, "fixed_origin": fixed_origin, "ensemble_weights": {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()} for k, v in FINAL_ENS.items()},
           "trials": {m: BEST[m]["n_trials"] for m in MODEL_NAMES}, "warnings": WARN, "runtime_s": time.time() - T0,
           "old_phase_e_test_R2": float(old["R2"]), "beats_old_score": bool(cm["R2"] >= float(old["R2"]))}
json.dump(summary, open(os.path.join(RESULTS_V2, "v21_summary.json"), "w"), indent=2, default=float)
log("DONE champion", CHAMP, {k: round(v, 4) for k, v in cm.items()}, "| old Phase E:", float(old["R2"]))
