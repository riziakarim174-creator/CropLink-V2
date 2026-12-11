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
