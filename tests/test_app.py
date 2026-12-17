"""Basic tests for ScamShield. Run from the project root with:  pytest

Needs models/scamshield.joblib (create it with: python src/train_model.py).
"""
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "scamshield.joblib"
APP_PATH = str(ROOT / "app.py")

SCAM = "WINNER!! You have won a free prize. Call 09061701461 now to claim. Txt STOP to opt out"
CHAT = "ok see you at 5 then, bye"


@pytest.fixture(scope="module")
def bundle():
    assert MODEL_PATH.exists(), "Run `python src/train_model.py` first"
    return joblib.load(MODEL_PATH)


def score(bundle, text):
    return float(bundle["clf"].predict_proba(bundle["vec"].transform([text]))[0, 1])


# ---- model tests ----

def test_model_file_loads(bundle):
    assert "vec" in bundle and "clf" in bundle


def test_score_is_a_probability(bundle):
    for text in [SCAM, CHAT, "a", "123456", "Rs 2,500 debited from A/c XX1234"]:
        assert 0.0 <= score(bundle, text) <= 1.0


def test_obvious_scam_scores_higher_than_chat(bundle):
    assert score(bundle, SCAM) > score(bundle, CHAT)


def test_obvious_scam_is_flagged_at_default_threshold(bundle):
    assert score(bundle, SCAM) >= 0.5


# ---- app tests (Streamlit AppTest, no browser needed) ----

def test_app_starts_without_error():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception


def test_empty_message_shows_error_not_crash():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("paste a message" in e.value.lower() for e in at.error)


def test_too_long_message_is_rejected():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.text_area[0].set_value("a" * 2500).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("too long" in e.value.lower() for e in at.error)


def test_example_message_returns_a_risk_score():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.selectbox[0].select("KYC scam").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) == 1
    assert at.metric[0].value.endswith("%")


def test_model_card_page_loads():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio[0].set_value("Model card and limitations").run()
    assert not at.exception