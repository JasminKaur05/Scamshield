"""Tests for the text clean-up step and its use in the app. Run with: pytest"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest
from streamlit.testing.v1 import AppTest

from normalize import CONFUSABLES, normalize_text, obfuscation_signs

ORDINARY = [
    "ok see you at 5 then, bye",
    "Rs 2,500.00 debited from A/c XX1234 on 15-Dec. Avl bal Rs 10,200.",
    "123456 is your OTP for login. Do not share it with anyone.",
    "Your 1st EMI of Rs 4,300 is due on 20-Dec.",
    "Bhai kal 5 baje milte hain, late mat hona",
    "\u092d\u093e\u0908 \u0915\u0932 \u092e\u093f\u0932\u0924\u0947 \u0939\u0948\u0902",
    "I am going to the store",
]
SCAM = "Dear customer, your KYC expires today. Update now at kyc-update-bank.example or your account will be blocked."


@pytest.mark.parametrize("text", ORDINARY)
def test_ordinary_text_is_unchanged(text):
    assert normalize_text(text) == text
    assert obfuscation_signs(text) == []


def test_normalize_is_idempotent():
    messy = "Dеаr сustоmеr, K Y C exp1res t\u200b0day"
    once = normalize_text(messy)
    assert normalize_text(once) == once


def test_lookalike_letters_are_mapped_back():
    disguised = "".join(chr(ord(c)) if c not in "aeocpxiy" else {
        "a": "\u0430", "e": "\u0435", "o": "\u043e", "c": "\u0441", "p": "\u0440",
        "x": "\u0445", "i": "\u0456", "y": "\u0443"}[c] for c in SCAM)
    assert disguised != SCAM
    assert normalize_text(disguised) == SCAM
    assert "look-alike letters from another alphabet" in obfuscation_signs(disguised)


def test_spaced_out_letters_are_rejoined():
    assert normalize_text("your K Y C expires") == "your KYC expires"
    assert normalize_text("U P I collect request") == "UPI collect request"
    assert normalize_text("k y c-u p d a t e-b a n k.example") == "kyc-update-bank.example"


def test_zero_width_characters_are_removed():
    assert normalize_text("K\u200bY\u200bC update") == "KYC update"


def test_digit_swaps_inside_words_are_reversed():
    assert normalize_text("cust0mer exp1res t0day") == "customer expires today"


def test_confusable_table_has_no_latin_keys():
    assert all(not k.isascii() for k in CONFUSABLES)


def test_app_flags_disguised_text():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.text_area[0].set_value("Your K Y C expires t0day, update now").run()
    at.button[0].click().run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "Disguised text" in shown