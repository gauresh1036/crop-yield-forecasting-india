"""Shared fixtures. The feature table is built once per test session (about 30-40 s)."""
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def df():
    from v2_common import load_base
    return load_base()


@pytest.fixture(scope="session")
def bundle():
    return joblib.load(ROOT / "models" / "v21_champion_train2001_2019.joblib")


@pytest.fixture(scope="session")
def results_dir():
    return ROOT / "results"
