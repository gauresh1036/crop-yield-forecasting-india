"""
Pre-compute the dashboard's temperature-response table from daily ERA5 data.

For each (State, District, Season) and each warming step dT in {-2,...,+5} degC, daily Tmax/Tmin are
shifted by 1.15*dT / 0.85*dT (as in the scenario analysis) and season features are RE-COUNTED for
2015-2019 (heat days >35/>40 C, killing degree days, GDD, VPD, monthly Tmax). The table stores the
change versus dT = 0, so the dashboard can apply a warming slider instantly and consistently with
src/v2_projections.py. Needs the raw daily ERA5 files (data/raw/, not shipped).
Output: data/processed/dashboard_temperature_response.csv
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import v2_climate_build as cb

TEMP_COLS = ["Tmax_S", "Tmin_S", "Tmean_S", "VPD_S", "GDD_b5", "GDD_b10", "GDD_b15", "KDD30_S", "KDD34_S",
             "Hot35_S", "Hot40_S"] + [f"Tmax_M{k}" for k in range(1, 6)]
STEPS = [-2, -1, 1, 2, 3, 4, 5]

if __name__ == "__main__":
    daily = cb.load_daily(); daily = daily[daily["Year"] >= 2015]; mains = cb._main_districts()
    prof = lambda dT: cb.build_daily(1.15 * dT, 0.85 * dT, daily=daily, mains=mains, years=range(2015, 2020)).groupby(
        ["State", "District", "Season"])[TEMP_COLS].mean()
    base = prof(0.0); rows = []
    for dT in STEPS:
        d = (prof(float(dT)) - base).reset_index(); d.insert(3, "dT", dT); rows.append(d); print("dT", dT, flush=True)
    zero = base.reset_index().copy(); zero[TEMP_COLS] = 0.0; zero.insert(3, "dT", 0)
    out = pd.concat([zero] + rows, ignore_index=True).round(4)
    path = os.path.join(cb.WORK, "data", "processed", "dashboard_temperature_response.csv")
    out.to_csv(path, index=False); print("saved", path, out.shape)
