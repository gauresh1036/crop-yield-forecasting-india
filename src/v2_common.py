"""
Phase G (v2.1) - corrected, leakage-safe feature pipeline shared by all v2 scripts.

Fixes relative to scripts/phase_e_train.py
1. Yield lags per production unit (State, District, Crop, Season) at exactly t-1 / t-2. The old
   lags were grouped by (District, Crop): ~30% were the SAME year's other-season yield.
2. Target encodings are PAST-ONLY: a training row in year t is encoded from rows with Year < t;
   validation/test rows from all training years. (v2.0 used leave-one-year-out, which still let
   the row's own year shift the encoding - audit finding.) Recomputed inside every CV fold.
3. Rolling-origin CV by YEAR (train on years < v, validate on v), not district blocks.
4. Irrigation interactions use a 0-1 fraction; irrigation gaps filled from past years only
   (flag Irrig_Imputed). Season-specific temperature, VPD and GDD rebuilt from daily ERA5 for all
   states (Karnataka/Maharashtra previously carried annual values in every season).
5. Anomaly-target baseline for units without history = past-only State-Crop-Season mean.

History features use only yields from years strictly before the row's year (one-year-ahead
forecasting). Climate deviation features use only the unit's earlier years.
"""
import os, json, hashlib
from pathlib import Path
ROOT = Path(os.environ.get("CROP_YIELD_ROOT", Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

WORK_DIR = str(ROOT)
DATA_PATH = os.path.join(WORK_DIR, "data", "processed", "Merged_Dataset_6States_6Crops.csv")
CLIM_PATH = os.path.join(WORK_DIR, "data", "processed", "v2_climate_features.csv")
V2_DIR = os.path.join(WORK_DIR, "configs")          # tuned settings + Optuna DB (DB is git-ignored)
RESULTS_V2 = os.path.join(WORK_DIR, "results")
VIS_V2 = os.path.join(WORK_DIR, "figures")
MODELS_V2 = os.path.join(WORK_DIR, "models")
for _d in (V2_DIR, RESULTS_V2, VIS_V2, MODELS_V2):
    os.makedirs(_d, exist_ok=True)
DESIGN_PATH = os.path.join(V2_DIR, "design_selected.json")

TARGET = "Yield (per Unit Area)"
SEED = 42
TRAIN_YEARS = (2001, 2015)
TEST_YEARS = (2016, 2019)
CV_VAL_YEARS = [2011, 2012, 2013, 2014, 2015]
UNIT = ["State", "District", "Crop", "Season"]
CLIM_UNIT = ["State", "District", "Season"]
CAT_COLS = ["State", "District", "Crop", "Season"]
CROP_BASE = {"Wheat": 5, "Cotton(lint)": 15}  # GDD base temperature (others 10 C), as add_gdd_feature.py

# ---------------- feature groups ----------------
CLIMATE = ["Mean Temperature - tas (C)", "Maximum Temperature - tasmax (C)", "Minimum Temperature - tasmin (C)",
           "Rainfall (mm)", "VPD", "GDD", "SPI-3", "Dry_Days_Count", "Heat_Stress_Days_35", "Extreme_Heat_Days_40"]
CLIMATE_ENG = ["Rainfall_Sq", "VPD_x_DryDays", "Temp_Range"]
NDVI = ["NDVI", "NDVI_peak", "NDVI_min", "NDVI_range"]
NDVI_ENG = ["GDD_x_NDVI_peak"]
SOIL = ["Soil pH"]
IRRIG = ["Irrigation_Coverage", "Irrig_Imputed"]
IRRIG_ENG = ["SPI3_x_IrrigFrac", "HeatStress_x_RainfedFrac"]
HISTORY = ["Yield_Lag1", "Yield_Lag2", "Yield_HistMean", "Yield_Roll3", "Yield_TrendPred", "Yield_HistCount"]
BASE = ["Year", "Area", "Area_Log"]
TE_COLS = [c + "_te" for c in CAT_COLS]
CORE = BASE + SOIL + IRRIG + CLIMATE + NDVI + CLIMATE_ENG + NDVI_ENG + IRRIG_ENG + HISTORY + TE_COLS

DEV_VARS = ["Rainfall (mm)", "Maximum Temperature - tasmax (C)", "Minimum Temperature - tasmin (C)", "VPD", "GDD",
            "SPI-3", "Dry_Days_Count", "Heat_Stress_Days_35", "KDD30_S", "NDVI", "NDVI_peak", "NDVI_min"]
REG_VARS = ["Rainfall (mm)", "Maximum Temperature - tasmax (C)", "VPD", "SPI-3", "Dry_Days_Count", "Heat_Stress_Days_35",
            "KDD30_S", "NDVI_peak", "NDVI_min"]
MONTH_T = [f"Tmax_M{k}" for k in range(1, 6)]
MONTH_R = [f"Rain_M{k}" for k in range(1, 6)]
BLOCKS = {
    "KDD": ["KDD30_S", "KDD34_S"],
    "MONTHLY": MONTH_T + MONTH_R + ["Rain_Pre"],
    "DEV": [v + "_dev" for v in DEV_VARS],
    "REG": [v + "_reg" for v in REG_VARS],
    "HIST2": ["Gap_Years", "Lag1_minus_Hist", "Roll3_minus_Hist", "StateAnom_Lag1"],
    "NEM": ["Rain_NEM"],
}
CLIMATE_LIKE = set(CLIMATE + CLIMATE_ENG + BLOCKS["KDD"] + BLOCKS["MONTHLY"]) | {v + "_dev" for v in DEV_VARS if v not in NDVI} | {v + "_reg" for v in REG_VARS if v not in NDVI}
NDVI_LIKE = set(NDVI + NDVI_ENG) | {v + "_dev" for v in NDVI} | {v + "_reg" for v in NDVI}

DEFAULT_CFG = {"blocks": [], "recency_h": None, "dup_w": 1.0, "lin_base": False, "no_year": False}


def load_cfg():
    if os.environ.get("V2_CFG"):            # smoke tests only
        return {**DEFAULT_CFG, **json.loads(os.environ["V2_CFG"])}
    return json.load(open(DESIGN_PATH)) if os.path.exists(DESIGN_PATH) else dict(DEFAULT_CFG)


def features_for(cfg):
    feats = list(CORE)
    for b in ["KDD", "MONTHLY", "DEV", "REG", "HIST2", "NEM"]:
        if b in cfg.get("blocks", []):
            feats += BLOCKS[b]
    if cfg.get("no_year"):
        feats = [f for f in feats if f != "Year"]
    return feats


PIPELINE_VERSION = "8e7a2607"   # v2.1 pipeline version used for all published results


def cfg_hash(cfg):
    """Pipeline version tag. Tuning studies and tuned settings are tied to it, so trials from an
    older pipeline are never mixed in. Bump it whenever features or CV design change."""
    return PIPELINE_VERSION


def _expanding_unit_stats(df, value, group, mask_years=()):
    """Past-only stats of `value` within `group` units: mean, sd, count, lag1/lag2, roll3, trend."""
    res = {k: np.full(len(df), np.nan) for k in ("mean", "sd", "count", "lag1", "lag2", "roll3", "trend", "last")}
    pos = np.arange(len(df))
    for _, idx in df.groupby(group, sort=False).indices.items():
        g = df.iloc[idx]
        yrs = g["Year"].to_numpy(); vals = g[value].to_numpy(float)
        ok = ~np.isin(yrs, list(mask_years)) & ~np.isnan(vals)
        d = {y: v for y, v, o in zip(yrs, vals, ok) if o}
        for j, yr in zip(pos[idx], yrs):
            past = ok & (yrs < yr)
            py, pv = yrs[past], vals[past]
            n = len(pv)
            res["count"][j] = n
            res["lag1"][j] = d.get(yr - 1, np.nan); res["lag2"][j] = d.get(yr - 2, np.nan)
            if n:
                res["mean"][j] = pv.mean(); res["last"][j] = py.max()
                last3 = pv[py >= yr - 3]
                res["roll3"][j] = last3.mean() if len(last3) else np.nan
            if n >= 2:
                res["sd"][j] = pv.std(ddof=1)
            if n >= 4:
                b, a = np.polyfit(py, pv, 1)
                res["trend"][j] = float(np.clip(a + b * yr, 0.0, 2.0 * pv.max()))
    return res


def _past_group_mean(df, keys, value="__y"):
    """Mean of value over rows with the same keys and Year < row year (past-only)."""
    g = df.groupby(keys + ["Year"])[value].agg(["sum", "count"]).reset_index()
    g = g.sort_values(keys + ["Year"])
    g[["cs", "cc"]] = g.groupby(keys)[["sum", "count"]].cumsum()
    g["ps"] = g.groupby(keys)["cs"].shift(1); g["pc"] = g.groupby(keys)["cc"].shift(1)
    g["pmean"] = g["ps"] / g["pc"]
    return df[keys + ["Year"]].merge(g[keys + ["Year", "pmean"]], on=keys + ["Year"], how="left")["pmean"].to_numpy()


def load_base(mask_years=()):
    """Raw data + corrected climate + engineered features + past-only history/deviation features.
    mask_years: yields of these years are hidden from all history features (for leave-one-year-out)."""
    df = pd.read_csv(DATA_PATH)
    clim = pd.read_csv(CLIM_PATH)
    df = df.merge(clim, on=["State", "District", "Season", "Year"], how="left")
    # corrected, season-specific temperature / VPD / GDD (fallback to original where ERA5 daily is missing)
    for new, old in [("Tmean_S", "Mean Temperature - tas (C)"), ("Tmax_S", "Maximum Temperature - tasmax (C)"),
                     ("Tmin_S", "Minimum Temperature - tasmin (C)"), ("VPD_S", "VPD")]:
        df[old] = df[new].fillna(df[old])
    df["SPI-3"] = df["SPI3_v2"].fillna(df["SPI-3"])   # gamma fitted on training years only
    base = df["Crop"].map(CROP_BASE).fillna(10).astype(int)
    gdd_new = np.select([base == 5, base == 15], [df["GDD_b5"], df["GDD_b15"]], df["GDD_b10"])
    df["GDD"] = pd.Series(gdd_new, index=df.index).fillna(df["GDD"])
    df["Irrigation_Coverage"] = df["Irrigation_v2"].fillna(df["Irrigation_Coverage"])
    df["Irrig_Imputed"] = df["Irrig_Imputed"].fillna(1).astype(int)

    df = df.sort_values(UNIT + ["Year"]).reset_index(drop=True)
    irr = df["Irrigation_Coverage"].clip(0, 100) / 100.0
    df["Area_Log"] = np.log1p(df["Area"])
    df["Rainfall_Sq"] = df["Rainfall (mm)"] ** 2
    df["VPD_x_DryDays"] = df["VPD"] * df["Dry_Days_Count"]
    df["Temp_Range"] = df["Maximum Temperature - tasmax (C)"] - df["Minimum Temperature - tasmin (C)"]
    df["GDD_x_NDVI_peak"] = df["GDD"] * df["NDVI_peak"]
    df["SPI3_x_IrrigFrac"] = df["SPI-3"] * irr
    df["HeatStress_x_RainfedFrac"] = df["Heat_Stress_Days_35"] * (1.0 - irr)
    df["_unit"] = df[UNIT].astype(str).agg("|".join, axis=1)

    # past-only yield history (yields of mask_years hidden)
    h = _expanding_unit_stats(df, TARGET, "_unit", mask_years)
    df["Yield_Lag1"], df["Yield_Lag2"] = h["lag1"], h["lag2"]
    df["Yield_HistMean"], df["Yield_Roll3"], df["Yield_TrendPred"] = h["mean"], h["roll3"], h["trend"]
    df["Yield_HistCount"], df["Yield_HistSD"] = h["count"], h["sd"]
    df["Gap_Years"] = df["Year"] - h["last"]
    df["Lag1_minus_Hist"] = df["Yield_Lag1"] - df["Yield_HistMean"]; df["Roll3_minus_Hist"] = df["Yield_Roll3"] - df["Yield_HistMean"]
    # past-only fallback baseline for units with no history: State-Crop-Season, then Crop-Season, then all
    df["__y"] = np.where(df["Year"].isin(list(mask_years)), np.nan, df[TARGET])
    f1 = _past_group_mean(df, ["State", "Crop", "Season"]); f2 = _past_group_mean(df, ["Crop", "Season"])
    f3 = _past_group_mean(df.assign(_all=1), ["_all"])
    df["Yield_BaseFill"] = pd.Series(f1).fillna(pd.Series(f2)).fillna(pd.Series(f3)).to_numpy()
    sd_fill = df.groupby(["Crop", "Season"])["Yield_HistSD"].transform("median")
    df["Yield_ScaleSD"] = df["Yield_HistSD"].fillna(sd_fill).fillna(df["Yield_HistSD"].median()).clip(lower=0.05)
    # last year's state-level departure from normal (past-only regional context)
    anom = (df["__y"] - df["Yield_HistMean"]).rename("_a")
    sa = pd.concat([df[["State", "Crop", "Season", "Year"]], anom], axis=1).groupby(["State", "Crop", "Season", "Year"])["_a"].mean().to_dict()
    df["StateAnom_Lag1"] = [sa.get((s_, c_, se_, y_ - 1), np.nan) for s_, c_, se_, y_ in zip(df["State"], df["Crop"], df["Season"], df["Year"])]
    df = df.drop(columns="__y")

    # previous-year area and irrigation (for pre-season forecasts)
    a = df.set_index(["_unit", "Year"])["Area"].to_dict()
    df["Area_Lag1"] = [a.get((u, y - 1), np.nan) for u, y in zip(df["_unit"], df["Year"])]
    ir = df.drop_duplicates(["State", "District", "Year"]).set_index(["State", "District", "Year"])["Irrigation_Coverage"].to_dict()
    df["Irrig_Lag1"] = [ir.get((s, d, y - 1), np.nan) for s, d, y in zip(df["State"], df["District"], df["Year"])]

    # climate deviation from the climate-unit's own past-only mean, and regional (State x Season x Year) shocks
    cu = df.drop_duplicates(CLIM_UNIT + ["Year"])[CLIM_UNIT + ["Year"] + DEV_VARS].sort_values(CLIM_UNIT + ["Year"]).reset_index(drop=True)
    cu["_cu"] = cu[CLIM_UNIT].astype(str).agg("|".join, axis=1)
    for v in DEV_VARS:
        cu[v + "_dev"] = cu[v] - _expanding_unit_stats(cu, v, "_cu")["mean"]
    for v in REG_VARS:
        cu[v + "_reg"] = cu.groupby(["State", "Season", "Year"])[v + "_dev"].transform("mean")
    keep = CLIM_UNIT + ["Year"] + [v + "_dev" for v in DEV_VARS] + [v + "_reg" for v in REG_VARS]
    df = df.merge(cu[keep], on=CLIM_UNIT + ["Year"], how="left")

    # copied state-average yields (same value in >= 3 districts of a State-Crop-Season-Year): label-noise flag
    cnt = df.groupby(["State", "Crop", "Season", "Year", TARGET])[TARGET].transform("size")
    df["Yield_Dup3"] = (cnt >= 3).astype(int)
    return df.sort_values(UNIT + ["Year"]).reset_index(drop=True)


# ---------------- target encoding (past-only) ----------------
def _te_matrix(pool, col, smoothing):
    years = np.arange(int(pool["Year"].min()), int(pool["Year"].max()) + 2)
    s = pool.pivot_table(index=col, columns="Year", values=TARGET, aggfunc="sum").reindex(columns=years, fill_value=0).fillna(0)
    c = pool.pivot_table(index=col, columns="Year", values=TARGET, aggfunc="count").reindex(columns=years, fill_value=0).fillna(0)
    ps, pc = s.cumsum(1).shift(1, axis=1).fillna(0), c.cumsum(1).shift(1, axis=1).fillna(0)
    gs, gc = ps.sum(0), pc.sum(0)
    g = (gs / gc.replace(0, np.nan)).ffill().fillna(pool[TARGET].mean())
    te = (ps + smoothing * g) / (pc + smoothing)
    return te, g


def add_target_encodings(train_df, other_dfs, pool=None, smoothing=10.0):
    """Past-only encodings for training rows (Year < t); full-pool encodings for other frames."""
    pool = train_df if pool is None else pool
    tr = train_df.copy(); others = [o.copy() for o in other_dfs]
    gmean = float(pool[TARGET].mean())
    for col in CAT_COLS:
        te, g = _te_matrix(pool, col, smoothing)
        yrs = tr["Year"].to_numpy()
        vals = np.array([te.at[c, y] if (c in te.index and y in te.columns) else g.get(y, gmean) for c, y in zip(tr[col], yrs)], float)
        tr[col + "_te"] = vals
        agg = pool.groupby(col)[TARGET].agg(["sum", "count"])
        full = (agg["sum"] + smoothing * gmean) / (agg["count"] + smoothing)
        for o in others:
            o[col + "_te"] = o[col].map(full).fillna(gmean).astype(float)
    return tr, others


def fit_te_maps(pool, smoothing=10.0):
    gmean = float(pool[TARGET].mean()); maps = {}
    for col in CAT_COLS:
        agg = pool.groupby(col)[TARGET].agg(["sum", "count"])
        maps[col] = ((agg["sum"] + smoothing * gmean) / (agg["count"] + smoothing)).to_dict()
    return maps, gmean


def apply_te(frame, maps, gmean):
    f = frame.copy()
    for col in CAT_COLS:
        f[col + "_te"] = f[col].map(maps[col]).fillna(gmean).astype(float)
    return f


LIN_COLS = ["Yield_HistMean", "Yield_Roll3", "Yield_TrendPred", "Yield_Lag1", "Yield_Lag2"]


def _simple_base(frame, gmean=None):
    b = frame["Yield_HistMean"].fillna(frame["Yield_BaseFill"])
    return b.fillna(b.mean() if gmean is None else gmean)


def _lin_X(frame, gmean=None):
    b = _simple_base(frame, gmean)
    return np.column_stack([frame[c].fillna(b).to_numpy(float) for c in LIN_COLS] + [np.log1p(frame["Yield_HistCount"].fillna(0).to_numpy(float))])


def fit_lin(frame):
    """Two-stage hybrid: per-crop ridge regression of yield on past-only history signals (fitted on training rows)."""
    from sklearn.linear_model import Ridge
    X, y = _lin_X(frame), frame[TARGET].to_numpy(float)
    out = {"__all__": Ridge(alpha=1.0).fit(X, y)}
    for c in frame["Crop"].unique():
        m = (frame["Crop"] == c).to_numpy()
        if m.sum() >= 50:
            out[c] = Ridge(alpha=1.0).fit(X[m], y[m])
    return {k: (v.coef_.tolist(), float(v.intercept_)) for k, v in out.items()}


def baseline(frame, gmean=None, lin=None):
    """Anomaly baseline: simple past-only mean, or the fitted linear history stage if `lin` is given."""
    if not lin:
        return _simple_base(frame, gmean).to_numpy()
    X = _lin_X(frame, gmean); crops = frame["Crop"].to_numpy(); out = np.empty(len(frame))
    for c in np.unique(crops):
        coef, icpt = lin.get(c, lin["__all__"]); m = crops == c
        out[m] = X[m] @ np.array(coef) + icpt
    return np.maximum(out, 0.0)


def sample_weights(frame, cfg):
    w = np.ones(len(frame))
    h = cfg.get("recency_h")
    if h:
        w *= 0.5 ** ((frame["Year"].max() - frame["Year"].to_numpy()) / float(h))
    dw = cfg.get("dup_w", 1.0)
    if dw < 1.0:
        w *= np.where(frame["Yield_Dup3"].to_numpy() == 1, dw, 1.0)
    return w / w.mean()


def pool_for(df, train_mask):
    """Encoding pool: all rows up to the last training year (includes 2000 for past-only encodings)."""
    return df[df["Year"] <= df.loc[train_mask, "Year"].max()]


def year_mask(df, lo, hi):
    return (df["Year"] >= lo) & (df["Year"] <= hi)


def metrics(y, p):
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    y = np.asarray(y, float); p = np.asarray(p, float)
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    return {"R2": float(r2_score(y, p)), "RMSE": rmse, "MAE": float(mean_absolute_error(y, p)),
            "MAPE_pct": float(np.mean(np.abs((y - p) / np.maximum(np.abs(y), 1e-4))) * 100),
            "rRMSE_pct": float(rmse / y.mean() * 100), "NRMSE_pct": float(rmse / (y.max() - y.min()) * 100),
            "Pearson_r": float(np.corrcoef(y, p)[0, 1])}


# ---------------- prediction helpers (bundles) ----------------
def engineer(f):
    """Recompute engineered columns after climate inputs change (used by projections/dashboard)."""
    f = f.copy(); irr = f["Irrigation_Coverage"].clip(0, 100) / 100
    f["Area_Log"] = np.log1p(f["Area"]); f["Rainfall_Sq"] = f["Rainfall (mm)"] ** 2
    f["VPD_x_DryDays"] = f["VPD"] * f["Dry_Days_Count"]
    f["Temp_Range"] = f["Maximum Temperature - tasmax (C)"] - f["Minimum Temperature - tasmin (C)"]
    f["GDD_x_NDVI_peak"] = f["GDD"] * f["NDVI_peak"]
    f["SPI3_x_IrrigFrac"] = f["SPI-3"] * irr; f["HeatStress_x_RainfedFrac"] = f["Heat_Stress_Days_35"] * (1 - irr)
    return f


def predict_members(bundle, frame):
    f = apply_te(frame, bundle["te_maps"], bundle["te_gmean"])
    b = baseline(f, bundle["te_gmean"], bundle.get("lin_base"))
    X = f[bundle["features"]].to_numpy(np.float32)
    out = {}
    for m, mdls in bundle["models"].items():
        mdls = mdls if isinstance(mdls, list) else [mdls]
        out[m] = np.maximum(np.mean([md.predict(X) for md in mdls], 0) + b, 0)
    return out, X, b


def combine(bundle, member_preds):
    e = bundle.get("ensemble")
    if not e:
        return member_preds[bundle["champion"]]
    P = np.column_stack([member_preds[m] for m in e["members"]])
    if e["kind"] == "mean":
        return P.mean(1)
    if e["kind"] == "weights":
        return P @ np.array(e["weights"])
    return np.maximum(P @ np.array(e["coef"]) + e["intercept"], 0)


def predict_bundle(bundle, frame):
    mp, _, _ = predict_members(bundle, frame)
    return combine(bundle, mp)


def history_as_of(df, year):
    """Past-only history features per unit for a (possibly future) forecast year."""
    rows = []
    for u, g in df[df["Year"] < year].groupby("_unit", sort=False):
        yrs, ys = g["Year"].to_numpy(), g[TARGET].to_numpy(float)
        d = dict(zip(yrs, ys)); trend = np.nan
        if len(ys) >= 4:
            b, a = np.polyfit(yrs, ys, 1); trend = float(np.clip(a + b * year, 0.0, 2.0 * ys.max()))
        last3 = ys[yrs >= year - 3]
        rows.append({"_unit": u, "Yield_Lag1": d.get(year - 1, np.nan), "Yield_Lag2": d.get(year - 2, np.nan),
                     "Yield_HistMean": ys.mean(), "Yield_Roll3": last3.mean() if len(last3) else np.nan,
                     "Yield_TrendPred": trend, "Yield_HistCount": len(ys), "Yield_HistSD": ys.std(ddof=1) if len(ys) > 1 else np.nan})
    return pd.DataFrame(rows)
