"""
Phase G (v2.1) - rebuild season-specific climate features from raw ERA5 files.

Why: in the merged dataset, Karnataka and Maharashtra temperatures are ANNUAL values repeated
across Kharif/Rabi/Summer (inherited from the Phase A workbook), so their GDD and VPD are not
season-specific. Monthly rainfall and daily temperature for all 6 states (2000-2020) exist in
datasets/raw_sources but were never used.

Outputs datasets/v2_climate_features.csv keyed by (State, District, Season, Year) with:
  Tmax_S, Tmin_S, Tmean_S       season means of daily ERA5 max/min/mean temperature
  VPD_S                         es(Tmax_S) - es(Tmin_S)  (same formula as merge_pipeline.py)
  GDD_b5/b10/b15                sum over days of max(0, Tmean_daily - base)  (crop base chosen later)
  KDD30_S, KDD34_S              killing degree days: sum of max(0, Tmax_daily - 30/34)
  Hot35_S, Hot40_S              days with Tmax >= 35 / 40 C
  Tmax_M1..M5                   monthly mean Tmax over the first 5 crop-calendar months
  Rain_M1..M5, Rain_Pre         monthly ERA5 rainfall for the same months; 2 months before sowing
Season windows follow the original feature scripts: Kharif Jun-Nov(Y), Rabi Nov(Y)-Mar(Y+1),
Summer Mar-May(Y), Whole Year Jan-Dec(Y). Monthly profiles start at the season's first month.
Also exposes build_daily(dTmax, dTmin) and build_rain(factor) for the climate projections.
"""
import os, re, glob, difflib
from pathlib import Path
import numpy as np, pandas as pd

WORK = str(Path(os.environ.get("CROP_YIELD_ROOT", Path(__file__).resolve().parents[1])))
RAW = os.path.join(WORK, "data", "raw")   # raw ERA5 / irrigation files (not shipped; see data/README.md)
OUT = os.path.join(WORK, "data", "processed", "v2_climate_features.csv")
MAIN = os.path.join(WORK, "data", "processed", "Merged_Dataset_6States_6Crops.csv")

SEASON_MONTHS = {  # (year offset, month) pairs
    "Kharif": [(0, m) for m in (6, 7, 8, 9, 10, 11)],
    "Rabi": [(0, 11), (0, 12), (1, 1), (1, 2), (1, 3)],
    "Summer": [(0, 3), (0, 4), (0, 5)],
    "Whole Year": [(0, m) for m in range(1, 13)],
}
PROFILE = {  # first 5 crop-calendar months (Whole Year uses the monsoon months)
    "Kharif": [(0, 6), (0, 7), (0, 8), (0, 9), (0, 10)],
    "Rabi": [(0, 11), (0, 12), (1, 1), (1, 2), (1, 3)],
    "Summer": [(0, 3), (0, 4), (0, 5)],
    "Whole Year": [(0, 6), (0, 7), (0, 8), (0, 9), (0, 10)],
}
PRE = {"Kharif": [(0, 4), (0, 5)], "Rabi": [(0, 9), (0, 10)], "Summer": [(0, 1), (0, 2)], "Whole Year": [(0, 4), (0, 5)]}
ALIAS = {  # main-dataset name -> raw-file name (upper, letters only)
    "KALABURAGI": "GULBARGA", "BENGALURUURBAN": "BANGALORE", "BENGALURURURAL": "BANGALORERURAL", "VIJAYAPURA": "BIJAPUR",
    "BALLARI": "BELLARY", "MYSURU": "MYSORE", "BELAGAVI": "BELGAUM", "SHIVAMOGGA": "SHIMOGA", "TUMAKURU": "TUMKUR",
    "CHIKKAMAGALURU": "CHIKMAGALUR", "CHAMARAJANAGARA": "CHAMRAJNAGAR", "CHIKKABALLAPURA": "CHIKBALLAPURA",
    "BAGALKOTE": "BAGALKOT", "DHARASHIV": "OSMANABAD", "CHHATRAPATISAMBHAJINAGAR": "AURANGABAD", "BEED": "BID",
    "MUMBAISUBURBAN": "MUMBAI", "GONDIA": "GONDIYA", "AHMEDNAGAR": "AHMADNAGAR", "GADCHIROLI": "GARHCHIROLI",
    "BULDHANA": "BULDANA", "RAIGAD": "RAIGARH",
}
ALIAS2 = {"HOSHANGABAD": "NARMADAPURAM", "AHMEDNAGAR": "AHILYANAGAR", "MUKTSAR": "SRIMUKTSARSAHIB"}  # second-choice aliases
norm = lambda s: re.sub(r"[^A-Z]", "", str(s).upper())


def name_map(main_names, raw_names):
    """main district -> raw district (exact normalised, alias, then fuzzy >= 0.8)."""
    raw = {norm(r): r for r in raw_names}
    out = {}
    for m in main_names:
        k = norm(m)
        cands = [k, ALIAS.get(k, ""), ALIAS2.get(k, "")]
        hit = next((raw[c] for c in cands if c in raw), None)
        if hit is None:
            close = difflib.get_close_matches(ALIAS.get(k, k), list(raw), n=1, cutoff=0.8)
            hit = raw[close[0]] if close else None
        out[m] = hit
    return out


def _main_districts():
    d = pd.read_csv(MAIN, usecols=["State", "District"]).drop_duplicates()
    return {s: sorted(g["District"]) for s, g in d.groupby("State")}


def load_daily():
    frames = []
    for f in glob.glob(os.path.join(RAW, "Temperature_Daily_Dataset_2000_2020_6_States", "ERA5_*_Daily_Crop_Season_Temp_2000_2020.csv")):
        if "Maharashtra_Karnataka" in f:
            continue
        frames.append(pd.read_csv(f, usecols=["Year", "Month", "State", "District", "min temp", "max temp", "mean temp"]))
    d = pd.concat(frames, ignore_index=True).rename(columns={"min temp": "tmin", "max temp": "tmax", "mean temp": "tmean"})
    d = d.drop_duplicates(["Year", "Month", "State", "District", "tmin", "tmax"])
    return d


def load_rain():
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(RAW, "RAINFALL", "Rainfall_final", "Monthly", "ERA5_*_Monthly.csv"))]
    return pd.concat(frames, ignore_index=True)


def _attach_main(df, mains):
    parts = []
    for st, g in df.groupby("State"):
        mp = name_map(mains.get(st, []), g["District"].unique())
        inv = {}
        for m, r in mp.items():
            if r is not None:
                inv.setdefault(r, []).append(m)
        for r, ms in inv.items():
            sub = g[g["District"] == r]
            for m in ms:
                parts.append(sub.assign(DistrictMain=m))
        miss = [m for m, r in mp.items() if r is None]
        if miss:
            print(f"  [{st}] no raw match for: {miss}")
    return pd.concat(parts, ignore_index=True)


def _season_rows(monthly, value_cols, windows, years):
    """monthly: DataFrame indexed by (State, DistrictMain, Year, Month). Returns per (unit, season, Year) list of month frames."""
    out = []
    for season, win in windows.items():
        for k, (off, mo) in enumerate(win):
            sub = monthly[monthly["Month"] == mo].copy()
            sub["SeasonYear"] = sub["Year"] - off
            sub = sub[sub["SeasonYear"].isin(years)]
            sub["Season"] = season; sub["k"] = k + 1
            out.append(sub)
    return pd.concat(out, ignore_index=True)


def build_daily(dTmax=0.0, dTmin=0.0, daily=None, mains=None, years=range(2000, 2020)):
    daily = load_daily() if daily is None else daily
    mains = _main_districts() if mains is None else mains
    d = daily.copy()
    d["tmax"] = d["tmax"] + dTmax; d["tmin"] = d["tmin"] + dTmin
    d["tmean"] = d["tmean"] + (dTmax + dTmin) / 2.0
    for b in (5, 10, 15):
        d[f"g{b}"] = np.maximum(0.0, d["tmean"] - b)
    d["kdd30"] = np.maximum(0.0, d["tmax"] - 30); d["kdd34"] = np.maximum(0.0, d["tmax"] - 34)
    d["h35"] = (d["tmax"] >= 35).astype(float); d["h40"] = (d["tmax"] >= 40).astype(float)
    m = d.groupby(["State", "District", "Year", "Month"]).agg(
        tmax=("tmax", "mean"), tmin=("tmin", "mean"), tmean=("tmean", "mean"), n=("tmax", "size"),
        g5=("g5", "sum"), g10=("g10", "sum"), g15=("g15", "sum"), kdd30=("kdd30", "sum"), kdd34=("kdd34", "sum"),
        h35=("h35", "sum"), h40=("h40", "sum")).reset_index()
    m = _attach_main(m, mains)
    s = _season_rows(m, None, SEASON_MONTHS, list(years))
    agg = s.groupby(["State", "DistrictMain", "Season", "SeasonYear"]).apply(lambda g: pd.Series({
        "Tmax_S": np.average(g["tmax"], weights=g["n"]), "Tmin_S": np.average(g["tmin"], weights=g["n"]),
        "Tmean_S": np.average(g["tmean"], weights=g["n"]), "GDD_b5": g["g5"].sum(), "GDD_b10": g["g10"].sum(),
        "GDD_b15": g["g15"].sum(), "KDD30_S": g["kdd30"].sum(), "KDD34_S": g["kdd34"].sum(),
        "Hot35_S": g["h35"].sum(), "Hot40_S": g["h40"].sum(), "n_months": g["Month"].nunique()}), include_groups=False).reset_index()
    es = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    agg["VPD_S"] = es(agg["Tmax_S"]) - es(agg["Tmin_S"])
    full = {k: len(v) for k, v in SEASON_MONTHS.items()}
    agg = agg[agg["n_months"] == agg["Season"].map(full)].drop(columns="n_months")
    p = _season_rows(m, None, PROFILE, list(years))
    prof = p.pivot_table(index=["State", "DistrictMain", "Season", "SeasonYear"], columns="k", values="tmax").add_prefix("Tmax_M").reset_index()
    out = agg.merge(prof, on=["State", "DistrictMain", "Season", "SeasonYear"], how="left")
    return out.rename(columns={"DistrictMain": "District", "SeasonYear": "Year"})


def build_rain(factor=1.0, rain=None, mains=None, years=range(2000, 2020)):
    rain = load_rain() if rain is None else rain
    mains = _main_districts() if mains is None else mains
    r = rain.copy(); r["Rainfall_mm"] = r["Rainfall_mm"] * factor
    r = _attach_main(r, mains)
    p = _season_rows(r, None, PROFILE, list(years))
    prof = p.pivot_table(index=["State", "DistrictMain", "Season", "SeasonYear"], columns="k", values="Rainfall_mm").add_prefix("Rain_M").reset_index()
    q = _season_rows(r, None, PRE, list(years))
    pre = q.groupby(["State", "DistrictMain", "Season", "SeasonYear"])["Rainfall_mm"].sum().rename("Rain_Pre").reset_index()
    out = prof.merge(pre, on=["State", "DistrictMain", "Season", "SeasonYear"], how="outer")
    return out.rename(columns={"DistrictMain": "District", "SeasonYear": "Year"})


def build_nem_spi(rain=None, mains=None, fit_until=2015):
    """Rain_NEM: Sep-Dec rainfall of season year Y (north-east monsoon), defined for Rabi rows only.
    SPI3_v2: 3-month SPI at the original reference month (Kharif Sep, Rabi Feb(Y+1), Summer May,
    Whole Year Sep) with the gamma distribution fitted on season years <= fit_until only (past-only
    standardisation; the original SPI-3 was fitted on 2000-2020)."""
    from scipy import stats
    rain = load_rain() if rain is None else rain
    mains = _main_districts() if mains is None else mains
    r = _attach_main(rain, mains)
    r = r.groupby(["State", "DistrictMain", "Year", "Month"])["Rainfall_mm"].mean().reset_index().sort_values(["State", "DistrictMain", "Year", "Month"])
    r["t"] = r["Year"] * 12 + r["Month"]
    r["R3"] = r.groupby(["State", "DistrictMain"])["Rainfall_mm"].transform(lambda s: s.rolling(3).sum())
    ref = {"Kharif": (0, 9), "Rabi": (1, 2), "Summer": (0, 5), "Whole Year": (0, 9)}
    rows = []
    for season, (off, mo) in ref.items():
        sub = r[r["Month"] == mo].copy(); sub["Season"] = season; sub["SeasonYear"] = sub["Year"] - off
        for (st, dm), g in sub.groupby(["State", "DistrictMain"]):
            fit = g[g["SeasonYear"] <= fit_until]["R3"].dropna().to_numpy()
            nz = fit[fit > 0]; q0 = 1 - len(nz) / max(len(fit), 1)
            a, _, scale = stats.gamma.fit(nz, floc=0) if len(nz) >= 5 else (np.nan, 0, np.nan)
            for _, row in g.iterrows():
                x = row["R3"]
                if np.isnan(a) or np.isnan(x):
                    spi = np.nan
                else:
                    h = q0 + (1 - q0) * stats.gamma.cdf(x, a, scale=scale) if x > 0 else max(q0, 1e-3)
                    spi = float(stats.norm.ppf(np.clip(h, 1e-4, 1 - 1e-4)))
                rows.append({"State": st, "District": dm, "Season": season, "Year": int(row["SeasonYear"]), "SPI3_v2": spi})
    spi = pd.DataFrame(rows)
    nem = r[r["Month"].isin([9, 10, 11, 12])].groupby(["State", "DistrictMain", "Year"])["Rainfall_mm"].sum().rename("Rain_NEM").reset_index()
    nem = nem.rename(columns={"DistrictMain": "District"}).assign(Season="Rabi")
    return spi.merge(nem, on=["State", "District", "Season", "Year"], how="left")


def build_irrigation():
    """Irrigation % per (State, District, Year) with past-only gap filling and an imputation flag."""
    ir = pd.read_csv(os.path.join(RAW, "B8_Irrigation_Coverage_2000_2020_RealWorld.csv"))
    ir["Year"] = ir["Year"].astype(str).str[:4].astype(int)
    mains = _main_districts()
    ir = _attach_main(ir.rename(columns={"Irrigation_Percentage": "irr"}), mains)
    obs = ir.groupby(["State", "DistrictMain", "Year"])["irr"].mean()
    rows = []
    for (st, dm), g in obs.groupby(level=[0, 1]):
        s = g.droplevel([0, 1]).reindex(range(2000, 2020))
        filled = s.ffill()                       # past-only: last observation carried forward
        lead = filled.isna()
        filled = filled.fillna(s.dropna().iloc[0]) if s.notna().any() else filled  # leading gap: first later value
        for y in range(2000, 2020):
            rows.append({"State": st, "District": dm, "Year": y, "Irrigation_v2": float(filled[y]) if pd.notna(filled[y]) else np.nan,
                         "Irrig_Imputed": int(pd.isna(s[y])), "Irrig_LeadFill": int(lead[y])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mains = _main_districts()
    print("daily temperature ..."); dly = build_daily(mains=mains)
    print("monthly rain ..."); rn = build_rain(mains=mains)
    print("irrigation ..."); ir = build_irrigation()
    print("NEM rain and past-only SPI-3 ..."); ns = build_nem_spi(mains=mains)
    out = dly.merge(rn, on=["State", "District", "Season", "Year"], how="outer").merge(ns, on=["State", "District", "Season", "Year"], how="outer")
    main = pd.read_csv(MAIN, usecols=["State", "District", "Season", "Year"]).drop_duplicates()
    out = main.merge(out, on=["State", "District", "Season", "Year"], how="left").merge(ir, on=["State", "District", "Year"], how="left")
    out.to_csv(OUT, index=False)
    print("saved", OUT, out.shape)
    print("missing share per column:\n", out.isna().mean().round(3).to_string())
