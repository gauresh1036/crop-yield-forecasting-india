"""The shipped model bundle loads and gives sensible predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2_common import features_for, predict_bundle, predict_members

ROOT = Path(__file__).resolve().parents[1]


def test_bundle_contents(bundle):
    assert bundle["champion"] == "random_forest"
    assert bundle["tag"] == "8e7a2607"
    assert "xgboost" in bundle and len(bundle["xgboost"]) >= 1
    cfg = json.loads((ROOT / "configs" / "design_selected.json").read_text())
    assert bundle["features"] == features_for(cfg)
    assert bundle["lin_base"] is not None                     # two-stage design


def test_predictions_are_finite_and_plausible(bundle):
    prof = pd.read_csv(ROOT / "data" / "processed" / "dashboard_unit_profiles.csv").head(200)
    p = predict_bundle(bundle, prof)
    assert np.isfinite(p).all()
    assert (p >= 0).all() and (p < 15).all()
    # predictions track each unit's own yield level
    assert np.corrcoef(p, prof["Baseline_Yield"])[0, 1] > 0.8


def test_members_average_to_champion(bundle):
    prof = pd.read_csv(ROOT / "data" / "processed" / "dashboard_unit_profiles.csv").head(20)
    members, X, b = predict_members(bundle, prof)
    assert X.shape == (20, len(bundle["features"]))
    assert np.allclose(members["random_forest"], predict_bundle(bundle, prof))
