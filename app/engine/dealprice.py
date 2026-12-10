"""Deal price: reference price built ONLY from verified transactions (not from forecasts/DAM).
Verified = completed + payment released + not demo + no dispute. Prices are normalised to grade B."""
from datetime import datetime, timedelta, timezone

from .constants import GRADE_FACTOR

MIN_DEALS, MIN_PARTIES, OUTLIER = 5, 3, 0.4   # >=5 deals, >=3 distinct farmers and buyers, trim +-40% from median


def _ts(o):
    raw = (o.get("payment") or {}).get("updated_at") or o.get("created_at") or ""
    try:
        d = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def is_verified(o):
    return (o.get("status") == "completed" and (o.get("payment") or {}).get("status") == "released"
            and not o.get("demo") and not o.get("dispute_status"))


def _wmedian(pairs):  # [(price, weight)] -> weighted median
    pairs = sorted(pairs)
    half, acc = sum(w for _, w in pairs) / 2, 0.0
    for p, w in pairs:
        acc += w
        if acc >= half:
            return p


def compute(orders, days=30, now=None):
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=days)
    rows = []
    for o in orders:
        t = _ts(o)
        if not is_verified(o) or not t or t < since:
            continue
        al = o.get("allocations") or []
        kg = float(o.get("total_kg") or sum(a.get("allocated_kg", 0) for a in al) or 0)
        if kg <= 0 or float(o.get("agreed_price") or 0) <= 0:
            continue
        gf = sum(GRADE_FACTOR.get(str(a.get("grade") or "B").upper(), 1.0) * a.get("allocated_kg", 0) for a in al) / max(
            1e-9, sum(a.get("allocated_kg", 0) for a in al)) if al else 1.0
        rows.append({"p": float(o["agreed_price"]) / gf, "kg": kg, "buyer": o.get("buyer_id"),
                     "farmers": {a.get("farmer_id") for a in al}})
    out = {"window_days": days, "min_deals_required": MIN_DEALS, "status": "insufficient_verified_deals",
           "reference_price": None, "price_range": None, "n_deals": len(rows), "n_farmers": 0, "n_buyers": 0,
           "total_kg": round(sum(r["kg"] for r in rows)), "basis": "grade_B_equivalent_bdt_per_kg"}
    if len(rows) >= MIN_DEALS:
        med = _wmedian([(r["p"], r["kg"]) for r in rows])
        rows = [r for r in rows if abs(r["p"] - med) <= OUTLIER * med]   # drop outliers
        out["n_deals"], out["total_kg"] = len(rows), round(sum(r["kg"] for r in rows))
    out["n_farmers"] = len({f for r in rows for f in r["farmers"]})
    out["n_buyers"] = len({r["buyer"] for r in rows})
    if out["n_deals"] >= MIN_DEALS and out["n_farmers"] >= MIN_PARTIES and out["n_buyers"] >= MIN_PARTIES:
        ps = [r["p"] for r in rows]
        out.update(status="ok", reference_price=round(_wmedian([(r["p"], r["kg"]) for r in rows]), 2),
                   price_range=[round(min(ps), 2), round(max(ps), 2)])
    return out
