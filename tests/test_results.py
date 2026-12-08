"""Published numbers must be reproducible from the saved predictions and result tables."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error


def test_champion_test_score_reproduces(results_dir):
    p = pd.read_csv(results_dir / "v21_test_predictions.csv")
    s = json.loads((results_dir / "v21_summary.json").read_text())
    assert len(p) == 4660
    assert set(p["Year"].unique()) == {2016, 2017, 2018, 2019}
    assert np.isclose(r2_score(p["Actual"], p["Predicted"]), s["test"]["R2"], atol=1e-4)
    assert np.isclose(np.sqrt(mean_squared_error(p["Actual"], p["Predicted"])), s["test"]["RMSE"], atol=1e-4)


def test_deep_learning_score_reproduces(results_dir):
    g = pd.read_csv(results_dir / "v21_dl_gru_test_predictions.csv")
    t = pd.read_csv(results_dir / "v21_deep_learning.csv")
    row = t[t["Model"].str.contains("GRU")].iloc[0]
    assert np.isclose(r2_score(g["Actual"], g["Predicted"]), row["Test_R2_all"], atol=1e-3)


def test_tamil_nadu_2016_stress_test(results_dir):
    p = pd.read_csv(results_dir / "v21_test_predictions.csv")
    tn = (p["State"] == "Tamil Nadu") & (p["Year"] == 2016)
    assert tn.sum() == 160
    assert np.isclose(r2_score(p.loc[~tn, "Actual"], p.loc[~tn, "Predicted"]), 0.7805, atol=1e-3)


def test_champion_was_chosen_on_cross_validation_not_test(results_dir):
    cv = pd.read_csv(results_dir / "v21_cv_results.csv")
    models = cv[~cv["key"].str.startswith("naive")]
    s = json.loads((results_dir / "v21_summary.json").read_text())
    assert models.sort_values("RMSE").iloc[0]["key"] == s["champion"]


def test_every_learner_beats_persistence(results_dir):
    t = pd.read_csv(results_dir / "v21_test_results.csv")
    persistence = t.loc[t["key"] == "naive_lag1", "R2"].iloc[0]
    learners = t[~t["key"].str.startswith("naive")]
    assert (learners["R2"] > persistence).all()


def test_inflation_analysis_ordering(results_dir):
    inf = pd.read_csv(results_dir / "v21_inflation_analysis.csv")
    assert inf["R2"].iloc[0] > inf["R2"].iloc[-1]     # leaky random split > honest out-of-time test
