"""End-to-end tests of the dashboard API."""
import pytest
from fastapi.testclient import TestClient

UNIT = dict(state="Punjab", district="LUDHIANA", crop="Wheat", season="Rabi")


@pytest.fixture(scope="module")
def client():
    from dashboard.app import app
    with TestClient(app) as c:
        yield c


def test_metadata(client):
    m = client.get("/api/metadata").json()
    assert m["units"] == 1414
    assert len(m["states"]) == 6


def test_unit(client):
    u = client.get("/api/unit", params=UNIT).json()
    assert 3 < u["baseline_yield"] < 7
    assert len(u["history"]) >= 10


def test_no_change_means_no_climate_effect(client):
    p = client.post("/api/predict", json=UNIT).json()
    assert p["champion"]["effect"] == 0.0 and p["xgboost"]["effect"] == 0.0
    lo, hi = p["interval90"]
    assert lo <= p["champion"]["scenario"] <= hi


def test_warming_changes_the_prediction(client):
    p = client.post("/api/predict", json={**UNIT, "temp_anomaly": 2.0, "rain_pct": -20, "dry_days_pct": 30}).json()
    assert p["xgboost"]["effect"] != 0.0
    assert len(p["drivers"]) > 0 and len(p["notes"]) > 0


def test_unknown_unit_is_404(client):
    assert client.get("/api/unit", params={**UNIT, "district": "NOWHERE"}).status_code == 404


def test_input_validation(client):
    assert client.post("/api/predict", json={**UNIT, "temp_anomaly": 50}).status_code == 422


def test_leaderboard_and_scenarios(client):
    lb = client.get("/api/leaderboard").json()
    assert len(lb) >= 17 and lb[0]["r2"] >= lb[-1]["r2"]
    sc = client.get("/api/scenarios", params={"crop": "Maize"}).json()
    assert len(sc) == 32


def test_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "AgriVision" in r.text
