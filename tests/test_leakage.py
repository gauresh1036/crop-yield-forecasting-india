"""
Leakage tests: the guarantees the paper's honest evaluation depends on.

The original pipeline grouped yield lags by (District, Crop) only, so ~30% of "last year's yield"
values were the SAME year's yield from another season. These tests make sure that can never return.
"""
import numpy as np
import pandas as pd

from v2_common import (TARGET, UNIT, CV_VAL_YEARS, TRAIN_YEARS, add_target_encodings, pool_for, year_mask)


def test_lag1_is_exactly_previous_year_same_unit(df):
    prev = df[UNIT + ["Year", TARGET]].copy()
    prev["Year"] = prev["Year"] + 1
    m = df[UNIT + ["Year", "Yield_Lag1"]].merge(prev, on=UNIT + ["Year"], how="left")
    has = m["Yield_Lag1"].notna()
    assert has.sum() > 15000
    assert np.allclose(m.loc[has, "Yield_Lag1"], m.loc[has, TARGET])
    # a lag exists only when the same unit really has a yield in t-1
    assert m.loc[~has, TARGET].isna().all()


def test_lag2_is_exactly_two_years_back(df):
    prev = df[UNIT + ["Year", TARGET]].copy()
    prev["Year"] = prev["Year"] + 2
    m = df[UNIT + ["Year", "Yield_Lag2"]].merge(prev, on=UNIT + ["Year"], how="left")
    has = m["Yield_Lag2"].notna()
    assert np.allclose(m.loc[has, "Yield_Lag2"], m.loc[has, TARGET])


def test_original_same_year_lag_bug_is_gone(df):
    """Rebuild the ORIGINAL lag (grouped by District+Crop only) and show it took same-year values."""
    old = df.sort_values(["District", "Crop", "Year"]).copy()
    old["prev_year_of_old_lag"] = old.groupby(["District", "Crop"])["Year"].shift(1)
    same_year = (old["prev_year_of_old_lag"] == old["Year"]).mean()
    assert same_year > 0.25                         # the old method used same-year values for ~30% of rows
    # the corrected lag never does: every lag value is the same unit's yield exactly one year earlier
    prev = df[UNIT + ["Year", TARGET]].assign(Year=lambda x: x["Year"] + 1)
    chk = df[UNIT + ["Year", "Yield_Lag1"]].merge(prev, on=UNIT + ["Year"], how="left")
    has = chk["Yield_Lag1"].notna()
    assert np.allclose(chk.loc[has, "Yield_Lag1"], chk.loc[has, TARGET])


def test_history_mean_uses_only_earlier_years(df):
    sample = df[df["Yield_HistCount"] >= 3].sample(300, random_state=0)
    for _, r in sample.iterrows():
        past = df[(df["_unit"] == r["_unit"]) & (df["Year"] < r["Year"])][TARGET]
        assert len(past) == r["Yield_HistCount"]
        assert np.isclose(past.mean(), r["Yield_HistMean"])


def test_baseline_fill_is_past_only(df):
    """Units without history fall back to a past-only State-Crop-Season mean, never a future one."""
    row = df[(df["Yield_HistCount"] == 0) & (df["Year"] >= 2005)].iloc[0]
    past = df[(df["State"] == row["State"]) & (df["Crop"] == row["Crop"]) & (df["Season"] == row["Season"]) & (df["Year"] < row["Year"])][TARGET]
    if len(past):
        assert np.isclose(past.mean(), row["Yield_BaseFill"])


def test_target_encoding_never_sees_its_own_or_future_years(df):
    trm = year_mask(df, 2001, 2010)
    tr, (va,) = add_target_encodings(df[trm], [df[df["Year"] == 2011]], pool=pool_for(df, trm))
    # perturb every 2010 yield: encodings of training rows up to 2010 must not move
    shocked = df.copy()
    shocked.loc[shocked["Year"] == 2010, TARGET] += 100.0
    tr2, _ = add_target_encodings(shocked[trm], [shocked[shocked["Year"] == 2011]], pool=pool_for(shocked, trm))
    for col in ["State_te", "District_te", "Crop_te", "Season_te"]:
        assert np.allclose(tr[col].to_numpy(), tr2[col].to_numpy()), col


def test_encoding_pool_stops_at_last_training_year(df):
    for v in CV_VAL_YEARS:
        trm = (df["Year"] >= TRAIN_YEARS[0]) & (df["Year"] < v)
        assert pool_for(df, trm)["Year"].max() == v - 1


def test_climate_is_season_specific(df):
    """Karnataka/Maharashtra used to carry annual temperatures repeated in every season."""
    ka = df[df["State"] == "Karnataka"].drop_duplicates(["District", "Season", "Year"])
    n_seasonal_values = ka.groupby(["District", "Year"])["Maximum Temperature - tasmax (C)"].nunique()
    assert n_seasonal_values.mean() > 2.0
