"""Net-profit engine must work without the forecaster (mentor requirement)."""
import pytest
from app.config import settings
from app.main import STATE

BODY = {"crop": "tomato", "market": "Dhaka", "quantity_kg": 500, "grade": "B", "temperature_c": 30}


@pytest.fixture()
def hdr(client):
    client.post("/auth/register", json={"name": "T", "phone": "01955555555", "password": "pass12345",
                                         "role": "farmer", "location": "Gazipur"})
    tok = client.post("/auth/login", json={"phone": "01955555555", "password": "pass12345"}).json()["token"]
    return {"Authorization": f"Bearer {tok}", "Accept-Language": "en"}


def test_no_real_data_but_farmer_price(client, hdr, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DATA", False)
    r = client.post("/decision/net-profit", json={**BODY, "current_price": 50}, headers=hdr)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["forecast"] is None and d["forecast_status"]["status"] == "unavailable"
    assert d["price_source"] == "farmer_input"
    assert d["recommended"] == "sell_now"
    assert all(o["kind"] != "wait" for o in d["options"])


def test_no_data_no_price_gives_clear_422(client, hdr, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DATA", False)
    r = client.post("/decision/net-profit", json=BODY, headers=hdr)
    assert r.status_code == 422


def test_forecaster_crash_does_not_break_engine(client, hdr, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model broken")
    monkeypatch.setattr(STATE["forecaster"], "forecast", boom)
    r = client.post("/decision/net-profit", json={**BODY, "current_price": 55}, headers=hdr)
    assert r.status_code == 200
    assert r.json()["forecast_status"]["reason"] == "model broken"


def test_normal_path_unchanged(client, hdr):
    r = client.post("/decision/net-profit", json=BODY, headers=hdr)
    assert r.status_code == 200
    d = r.json()
    assert d["forecast_status"]["status"] == "ok" and d["price_source"] == "market_data"
    assert any(o["kind"] == "wait" for o in d["options"])
