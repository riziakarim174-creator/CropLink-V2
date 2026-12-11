import io
import os
import pytest
from PIL import Image, ImageDraw
from app.config import settings
from app.ml.grader import Grader

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(settings.MODELS_DIR, "crop_grader.joblib")), reason="crop grader not trained")


def jpeg(color, bg=(255, 255, 255)):
    im = Image.new("RGB", (300, 300), bg)
    ImageDraw.Draw(im).ellipse([60, 60, 240, 240], fill=color)
    b = io.BytesIO(); im.save(b, "JPEG"); return b.getvalue()


def test_supported_crops_use_crop_model():
    g = Grader()
    assert g.crop_grader is not None
    for crop in ("tomato", "potato", "brinjal"):
        r = g.grade_bytes(jpeg((200, 40, 30)), crop)
        assert r["grade"] in ("A", "B", "C") and abs(sum(r["probabilities"].values()) - 1) < 0.02
        assert r["model_data_source"] == "web_photos_small" and "needs_manual_review" in r


def test_unsupported_crop_falls_back_to_generic_model():
    r = Grader().grade_bytes(jpeg((220, 220, 220)), "onion")
    assert r["model_data_source"] != "web_photos_small"


def test_health_reports_crop_grader(client):
    j = client.get("/health").json()
    assert "crop_grader" in j and j["crop_grader"]["loaded"] is True and j["crop_grader"]["error"] is None


def test_blank_and_unrelated_photos_are_flagged():
    g = Grader()
    for crop in ("tomato", "potato", "brinjal"):
        r = g.grade_bytes(jpeg((120, 120, 120), bg=(120, 120, 120)), crop)
        assert r["grade"] == "C" and r["needs_manual_review"] and r["image_issues"]


def test_crop_mismatch_and_unknown_flags():
    import glob
    from app.ml.grader import Grader as G
    g = G()
    f = sorted(glob.glob("data/images/potato/A/*.jpg"))
    if not f:
        pytest.skip("training photos not present")
    ok = [g.grade_bytes(open(x, "rb").read(), "tomato") for x in f[:15]]
    assert sum(r["crop_status"] == "crop_mismatch" and r["crop"] == "potato" for r in ok) >= 8   # detected as potato
    r = g.grade_bytes(jpeg((120, 120, 120), bg=(120, 120, 120)), "tomato")
    assert r["crop_status"] == "unknown_object" and r["grade"] == "C"
