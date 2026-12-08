"""
Phase G (v2.1) - IPCC AR6-based climate scenario projections, 2025-2040 (climate-only effect).

* Unit profiles = mean 2015-2019 conditions; history features fixed at 2020 (yields to 2019), Year = 2020,
  so technology stays at today's level and the model never extrapolates in time.
* Climate shifted linearly from the baseline mid-point (2017) to the documented 2040 totals:
  SSP2-4.5 +1.1 C, rain +5%, dry days +15%; SSP5-8.5 +1.9 C, rain +9%, dry days +33%.
  Daily Tmax/Tmin get +1.15x / +0.85x the mean warming; heat days, killing degree days, GDD, VPD and
  monthly Tmax are RE-COUNTED from daily ERA5 2015-2019 with the shift applied (so units with no hot
  days at baseline can gain some). SPI-3 follows the rainfall change through the within-unit
  SPI ~ ln(rainfall) slope estimated from the data. NDVI is held at baseline (headline); a separate
  sensitivity applies the documented NDVI decline (-3% / -7.5% by 2040).
* Climate effect per unit = prediction(scenario) - prediction(baseline climate), added to the
  observed 2015-2019 mean yield. Crop/state % = change in average yield (ratio of means).
"""
import sys, os, json
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(__file__))
from v2_common import *
import v2_climate_build as cb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if os.environ.get("V2_SMOKE") == "1":
    _sd = os.environ["V2_SMOKE_DIR"]
    RESULTS_V2, VIS_V2, MODELS_V2 = (os.path.join(_sd, x) for x in ("results", "vis", "models"))
bundle = joblib.load(os.path.join(MODELS_V2, "v21_champion_train2001_2019.joblib"))
xgb_bundle = {**bundle, "models": {"xgboost": bundle["xgboost"]}, "ensemble": None, "champion": "xgboost"}
FEATS = bundle["features"]
df = load_base()
SCEN = {"SSP2-4.5 (Moderate)": dict(temp=1.1, rain=0.05, dry=0.15, ndvi=-0.03),
        "SSP5-8.5 (High Emissions)": dict(temp=1.9, rain=0.09, dry=0.33, ndvi=-0.075)}
YEARS = list(range(2025, 2041))

# ---- unit profiles (2015-2019 means) + history as of 2020
num = sorted(set([f for f in FEATS if f not in TE_COLS + HISTORY] + DEV_VARS + [v + "_dev" for v in DEV_VARS] + [v + "_reg" for v in REG_VARS]
                 + ["Irrigation_Coverage", "Area", "NDVI_peak", "NDVI_min", "NDVI", "Yield_ScaleSD"] + BLOCKS["KDD"] + BLOCKS["MONTHLY"]) & set(df.columns))
recent = df[df["Year"] >= 2015]
base = recent.groupby("_unit").agg(**{c: (c, "first") for c in ["State", "District", "Crop", "Season"]},
                                   Baseline_Yield=(TARGET, "mean"), **{c: (c, "median" if c == "Area" else "mean") for c in num}).reset_index()
base = base.merge(history_as_of(df, 2020), on="_unit", how="left")
base["Year"] = 2020; base["Yield_BaseFill"] = np.nan; base["Irrig_Imputed"] = base.get("Irrig_Imputed", 0)
print("units:", len(base))

# ---- SPI-3 response to rainfall: within-unit slope of SPI-3 on ln(rainfall)
cu = df.drop_duplicates(CLIM_UNIT + ["Year"])[CLIM_UNIT + ["Year", "SPI-3", "Rainfall (mm)"]].dropna()
cu = cu[cu["Rainfall (mm)"] > 1]; cu["lr"] = np.log(cu["Rainfall (mm)"])
dm = cu.groupby(CLIM_UNIT)[["SPI-3", "lr"]].transform(lambda s: s - s.mean())
BETA = float((dm["SPI-3"] * dm["lr"]).sum() / (dm["lr"] ** 2).sum())
print(f"SPI-3 per unit ln(rainfall): {BETA:.3f}")

# ---- daily re-count of temperature features under a shift
daily = cb.load_daily(); daily = daily[daily["Year"] >= 2015]; mains = cb._main_districts()
TEMP_COLS = ["Tmax_S", "Tmin_S", "Tmean_S", "VPD_S", "GDD_b5", "GDD_b10", "GDD_b15", "KDD30_S", "KDD34_S", "Hot35_S", "Hot40_S"] + MONTH_T
def temp_profile(dT):
    t = cb.build_daily(1.15 * dT, 0.85 * dT, daily=daily, mains=mains, years=range(2015, 2020))
    return t.groupby(["State", "District", "Season"])[TEMP_COLS].mean()
T0 = temp_profile(0.0)
_cache = {}
def temp_delta(dT):
    k = round(dT, 4)
    if k not in _cache:
        d = (temp_profile(dT) - T0).reset_index()
        fill = d.groupby(["State", "Season"])[TEMP_COLS].transform("mean")
        d[TEMP_COLS] = d[TEMP_COLS].fillna(fill)
        _cache[k] = d
    return _cache[k]

MAP = {"Maximum Temperature - tasmax (C)": "Tmax_S", "Minimum Temperature - tasmin (C)": "Tmin_S", "Mean Temperature - tas (C)": "Tmean_S",
       "VPD": "VPD_S", "Heat_Stress_Days_35": "Hot35_S", "Extreme_Heat_Days_40": "Hot40_S", "KDD30_S": "KDD30_S", "KDD34_S": "KDD34_S",
       **{m: m for m in MONTH_T}}


def scenario_frame(frac, s, ndvi_decline=False):
    f = base.copy(); dT = s["temp"] * frac
    if dT:
        d = f[["State", "District", "Season"]].merge(temp_delta(dT), on=["State", "District", "Season"], how="left")
        uniform = {"Maximum Temperature - tasmax (C)": 1.15 * dT, "Minimum Temperature - tasmin (C)": 0.85 * dT, "Mean Temperature - tas (C)": dT}
        for col, src in MAP.items():
            if col in f:   # units without daily ERA5 (Vijayapura) get the uniform shift for temperatures, 0 for counts
                f[col] = f[col].to_numpy() + d[src].fillna(uniform.get(col, 0.0)).to_numpy()
        gsrc = np.select([f["Crop"] == "Wheat", f["Crop"] == "Cotton(lint)"], [d["GDD_b5"], d["GDD_b15"]], d["GDD_b10"])
        f["GDD"] = f["GDD"] + np.nan_to_num(gsrc)
    rf = 1 + s["rain"] * frac
    for c in ["Rainfall (mm)", "Rain_Pre"] + MONTH_R:
        if c in f:
            f[c] = f[c] * rf
    f["SPI-3"] = f["SPI-3"] + BETA * np.log(rf)
    f["Dry_Days_Count"] = f["Dry_Days_Count"] * (1 + s["dry"] * frac)
    if ndvi_decline:
        for c, lo, hi in [("NDVI", 0.05, 0.95), ("NDVI_peak", 0.1, 0.98), ("NDVI_min", 0.01, 0.6)]:
            f[c] = np.clip(f[c] * (1 + s["ndvi"] * frac), lo, hi)
        f["NDVI_range"] = np.maximum(0.01, f["NDVI_peak"] - f["NDVI_min"])
    # deviation and regional-shock features move with their underlying variable
    for v in DEV_VARS:
        if v + "_dev" in f:
            f[v + "_dev"] = base[v + "_dev"] + (f[v] - base[v])
    for v in REG_VARS:
        if v + "_reg" in f:
            delta = (f[v] - base[v]).groupby([f["State"], f["Season"]]).transform("mean")
            f[v + "_reg"] = base[v + "_reg"] + delta
    return engineer(f)


p0 = {"Champion": predict_bundle(bundle, scenario_frame(0.0, SCEN["SSP2-4.5 (Moderate)"])),
      "XGBoost": predict_bundle(xgb_bundle, scenario_frame(0.0, SCEN["SSP2-4.5 (Moderate)"]))}
by = base["Baseline_Yield"].to_numpy(); recs = []
for sname, s in SCEN.items():
    for yr in YEARS:
        frac = (yr - 2017) / (2040 - 2017)
        f = scenario_frame(frac, s); fn = scenario_frame(frac, s, ndvi_decline=True)
        dc = predict_bundle(bundle, f) - p0["Champion"]; dx = predict_bundle(xgb_bundle, f) - p0["XGBoost"]
        dn = predict_bundle(bundle, fn) - p0["Champion"]
        recs.append(pd.DataFrame({"Scenario": sname, "Year": yr, "State": base["State"], "District": base["District"], "Crop": base["Crop"],
                                  "Season": base["Season"], "Baseline_Yield": by.round(4),
                                  "Champion_Projected_Yield": np.maximum(by + dc, 0).round(4), "Champion_Climate_Effect": dc.round(4),
                                  "XGBoost_Projected_Yield": np.maximum(by + dx, 0).round(4), "XGBoost_Climate_Effect": dx.round(4),
                                  "Champion_With_NDVI_Decline": np.maximum(by + dn, 0).round(4),
                                  "Irrigation_Coverage": base["Irrigation_Coverage"].round(2)}))
    print("done", sname, flush=True)
proj = pd.concat(recs, ignore_index=True); proj.to_csv(os.path.join(RESULTS_V2, "v21_cmip6_projections.csv"), index=False)


def summarise(keys):
    g = proj.groupby(keys)[["Baseline_Yield", "Champion_Projected_Yield", "XGBoost_Projected_Yield", "Champion_With_NDVI_Decline"]].mean().reset_index()
    for m, col in [("Champion", "Champion_Projected_Yield"), ("XGBoost", "XGBoost_Projected_Yield"), ("Champion_NDVIdecline", "Champion_With_NDVI_Decline")]:
        g[f"{m}_Yield_Delta"] = g[col] - g["Baseline_Yield"]; g[f"{m}_Pct_Change"] = g[f"{m}_Yield_Delta"] / g["Baseline_Yield"] * 100
    return g.round(4)


summ = summarise(["Scenario", "Crop", "Year"]); summ.to_csv(os.path.join(RESULTS_V2, "v21_cmip6_summary.csv"), index=False)
st = summarise(["Scenario", "State", "Year"]); st[st["Year"] == 2040].to_csv(os.path.join(RESULTS_V2, "v21_cmip6_state_2040.csv"), index=False)
p40 = proj[proj["Year"] == 2040].copy()
p40["Irrigation band"] = pd.cut(p40["Irrigation_Coverage"], [0, 30, 60, 101], labels=["under 30%", "30-60%", "over 60%"])
ib = p40.groupby(["Scenario", "Irrigation band"], observed=True)[["Baseline_Yield", "Champion_Projected_Yield"]].sum().reset_index()
ib["Champion_Pct_Change"] = (ib["Champion_Projected_Yield"] / ib["Baseline_Yield"] - 1) * 100
ib.round(3).to_csv(os.path.join(RESULTS_V2, "v21_cmip6_irrigation_2040.csv"), index=False)
json.dump({"spi_beta": BETA, "units": len(base), "champion": bundle["champion"]}, open(os.path.join(RESULTS_V2, "v21_cmip6_meta.json"), "w"), indent=2)
print(summ[summ["Year"] == 2040][["Scenario", "Crop", "Baseline_Yield", "Champion_Pct_Change", "XGBoost_Pct_Change", "Champion_NDVIdecline_Pct_Change"]].to_string(index=False))
print(st[st["Year"] == 2040][["Scenario", "State", "Champion_Pct_Change", "XGBoost_Pct_Change"]].to_string(index=False))
print(ib.round(2).to_string(index=False))

crops = sorted(summ["Crop"].unique()); cols = {"SSP2-4.5 (Moderate)": "#1f77b4", "SSP5-8.5 (High Emissions)": "#d62728"}
fig, axes = plt.subplots(2, 3, figsize=(17, 10), sharex=True); axes = axes.flatten()
for i, c in enumerate(crops):
    ax = axes[i]; s_ = summ[summ["Crop"] == c]; b0 = s_["Baseline_Yield"].iloc[0]
    ax.axhline(b0, color="#2c3e50", ls=":", lw=1.4, label=f"2015-2019 mean ({b0:.2f} t/ha)")
    for sc, col in cols.items():
        ss = s_[s_["Scenario"] == sc]
        ax.plot(ss["Year"], ss["Champion_Projected_Yield"], color=col, lw=2.3, label=f"{sc} [champion]")
        ax.plot(ss["Year"], ss["XGBoost_Projected_Yield"], color=col, lw=1.6, ls="--", alpha=0.8, label=f"{sc} [XGBoost]")
    ax.set_title(c, fontweight="bold"); ax.set_ylabel("Yield (t/ha)"); ax.grid(alpha=0.25)
    if i == 0: ax.legend(fontsize=8)
plt.suptitle("Climate-only effect on average crop yield, 2025-2040 (history and technology held at 2020 levels; NDVI at baseline)", fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_cmip6_projections_by_crop.png"), dpi=180); plt.close()
s40 = st[st["Year"] == 2040]; states = sorted(s40["State"].unique()); x = np.arange(len(states)); w = 0.2
fig, ax = plt.subplots(figsize=(12, 6))
for k, (sc, m, col, hatch) in enumerate([("SSP2-4.5 (Moderate)", "Champion", "#3498db", None), ("SSP2-4.5 (Moderate)", "XGBoost", "#85c1e9", "//"),
                                         ("SSP5-8.5 (High Emissions)", "Champion", "#e74c3c", None), ("SSP5-8.5 (High Emissions)", "XGBoost", "#f1948a", "//")]):
    v = s40[s40["Scenario"] == sc].set_index("State").loc[states, f"{m}_Pct_Change"]
    ax.bar(x + (k - 1.5) * w, v, w, color=col, hatch=hatch, label=f"{sc.split(' ')[0]} [{m}]")
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(states); ax.set_ylabel("Change in average yield by 2040 (%)")
ax.set_title("Climate-only yield change by state in 2040"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(VIS_V2, "v21_cmip6_state_impact.png"), dpi=180); plt.close()
print("saved projections")
