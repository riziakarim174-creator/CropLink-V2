from datetime import datetime, timezone
from app.engine import dealprice as dp

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)


def order(i, price=50, kg=100, grade="B", **kw):
    o = {"id": f"o{i}", "status": "completed", "payment": {"status": "released", "updated_at": "2026-12-01T10:00:00+00:00"},
         "buyer_id": f"b{i % 4}", "agreed_price": price, "total_kg": kg,
         "allocations": [{"farmer_id": f"f{i % 4}", "allocated_kg": kg, "grade": grade}], "dispute_status": None}
    o.update(kw)
    return o


def test_ok_with_enough_verified_deals():
    r = dp.compute([order(i, 50 + i) for i in range(6)], 30, NOW)
    assert r["status"] == "ok" and r["n_deals"] == 6 and 50 <= r["reference_price"] <= 56


def test_insufficient_deals_no_price():
    r = dp.compute([order(i) for i in range(3)], 30, NOW)
    assert r["status"] == "insufficient_verified_deals" and r["reference_price"] is None


def test_excludes_unverified():
    bad = [order(10, demo=True), order(11, dispute_status="open_for_review"), order(12, status="confirmed"),
           order(13, payment={"status": "funded", "updated_at": "2026-12-01T10:00:00+00:00"}),
           order(14, payment={"status": "released", "updated_at": "2025-01-01T00:00:00+00:00"})]  # too old
    assert dp.compute(bad, 30, NOW)["n_deals"] == 0


def test_outlier_trimmed_and_grade_normalised():
    deals = [order(i, 50) for i in range(6)] + [order(7, 500)]
    r = dp.compute(deals, 30, NOW)
    assert r["status"] == "ok" and r["n_deals"] == 6 and r["reference_price"] == 50
    a = dp.compute([order(i, 54, grade="A") for i in range(6)], 30, NOW)  # A factor 1.08 -> B-equivalent 50
    assert a["reference_price"] == 50


def test_endpoint_returns_insufficient_without_deals(client):
    client.post("/auth/register", json={"name": "T", "phone": "01944444444", "password": "pass12345",
                                         "role": "farmer", "location": "Gazipur"})
    tok = client.post("/auth/login", json={"phone": "01944444444", "password": "pass12345"}).json()["token"]
    r = client.get("/prices/deal?crop=tomato", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200 and r.json()["status"] == "insufficient_verified_deals"
