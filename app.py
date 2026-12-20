import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

from normalize import normalize_text, obfuscation_signs

st.set_page_config(page_title="ScamShield", page_icon="🛡️", layout="centered")

MAX_CHARS = 2000

FLAGS = {
    "Contains a link or web address": r"https?://|www\.|\b[\w-]+\.(?:com|in|net|org|example|xyz|top|link)\b",
    "Asks you to share an OTP, PIN or password": r"(?<!not )(?<!never )\b(?:share|send|enter|reply with|tell)\b.{0,25}\b(?:otp|pin|password|cvv)\b",
    "Mentions KYC, Aadhaar or PAN": r"\b(?:kyc|aadhaar|aadhar|pan)\b",
    "Offers a refund, prize or reward": r"\b(?:refund|lottery|prize|winner|won|jeeti|jeete|inaam|reward|cashback)\b",
    "Uses urgency or threats": r"\b(?:urgent|immediately|tonight|blocked|suspended|disconnected|expires?|turant|warna|band ho)\b",
    "Pushes you to WhatsApp, Telegram or call a number": r"\b(?:whatsapp|telegram)\b|\bcall\b.{0,20}\d{5}",
    "Asks for a fee or payment": r"\b(?:fee|processing|registration)\b",
}

CATEGORIES = [
    ("KYC / account blocking", r"\b(?:kyc|aadhaar|aadhar|pan)\b|account.{0,20}(?:block|suspend|band)"),
    ("Refund", r"\brefund\b"),
    ("Lottery / prize", r"\b(?:lottery|prize|winner|won|lucky|jeeti|jeete|inaam)\b"),
    ("Job / work from home", r"\b(?:earn|job|hiring|salary|kamao|work from home)\b"),
    ("UPI / payment request", r"\b(?:upi|collect request|qr|cashback)\b"),
    ("Utility / SIM threat", r"\b(?:electricity|bijli|sim|gas|water bill|challan)\b"),
    ("Loan / investment", r"\b(?:loan|invest|returns|crypto|double)\b"),
]

EXAMPLES = {
    "(write your own)": "",
    "Genuine OTP": "482910 is your OTP for login. Do not share it with anyone. - XYZ Bank",
    "Genuine bank alert (model wrongly flags this)": "Rs 2,500.00 debited from A/c XX1234 on 15-Dec. Avl bal Rs 10,200. Not you? Call 1800-XXX-XXXX",
    "KYC scam": "Dear customer, your KYC expires today. Update now at kyc-update-bank.example or your account will be blocked.",
    "Hinglish refund scam": "Aapka refund Rs 4,999 pending hai. Claim karne ke liye link par click karein: refund-gov.example",
    "Classic UK-style spam": "WINNER!! You have won a free prize. Call 09061701461 now to claim. Txt STOP to opt out",
}

TIPS = {
    "KYC / account blocking": "Banks do not block accounts over SMS links. Do not click. Visit your branch or use the official app.",
    "Refund": "Real refunds go to your original payment method. You never need to enter card details or a UPI PIN to receive money.",
    "Lottery / prize": "You cannot win a lottery you did not enter. Never pay a fee to claim a prize.",
    "Job / work from home": "Genuine employers do not charge registration or training fees.",
    "UPI / payment request": "A UPI PIN is only needed to SEND money, never to receive it. Decline unexpected collect requests.",
    "Utility / SIM threat": "Check your bill on the provider's official app. Do not call numbers from the message.",
    "Loan / investment": "Guaranteed returns and instant no-document loans are red flags. Check the lender on the RBI list.",
}


@st.cache_resource
def load_model():
    bundle = joblib.load(Path(__file__).parent / "models" / "scamshield.joblib")
    return bundle["vec"], bundle["clf"]


def top_words(text, vec, clf, k=6):
    X = vec.transform([text])
    coef = np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
    contrib = X.multiply(coef).tocoo()
    names = vec.get_feature_names_out()
    pairs = sorted(zip(contrib.col, contrib.data), key=lambda t: -t[1])
    return [names[i] for i, v in pairs if v > 0][:k]


def check_page():
    vec, clf = load_model()
    st.title("🛡️ ScamShield")
    st.caption("A second opinion on SMS, UPI and WhatsApp messages. Research demo, not a guarantee.")
    st.warning(
        "Trained on 2000s UK/Singapore SMS spam. On Indian-style test messages it catches only about "
        "a quarter to a third of scams (21 of 70 in one test set, 6 of 24 in another). "
        "A LOW score does NOT mean a message is safe. See the **Model card** page."
    )

    choice = st.selectbox("Try an example", list(EXAMPLES))
    text = st.text_area("Paste a message", value=EXAMPLES[choice], height=150, key=f"msg_{choice}")
    threshold = st.slider("Alert threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Lower it to catch more scams, at the cost of more false alarms.")

    if not st.button("Check message", type="primary"):
        return

    text = text.strip()
    if not text:
        st.error("Please paste a message first.")
        return
    if len(text) > MAX_CHARS:
        st.error(f"Message is too long ({len(text)} characters). Please keep it under {MAX_CHARS}.")
        return

    clean = normalize_text(text)
    disguises = obfuscation_signs(text)
    score = float(clf.predict_proba(vec.transform([clean]))[0, 1])
    st.metric("Model risk score", f"{score:.0%}")
    st.progress(min(max(score, 0.0), 1.0))
    if score >= threshold:
        st.error("The model flags this as likely SCAM.")
    else:
        st.info("The model does not flag this message. That is not proof it is safe.")

    if disguises:
        st.caption("Before scoring, the app cleaned disguised characters in the message.")

    words = top_words(clean, vec, clf)
    if words:
        st.markdown("**Words and phrases pushing the score up:** " + ", ".join(f"`{w}`" for w in words))

    hits = [name for name, pat in FLAGS.items() if re.search(pat, clean, re.IGNORECASE | re.DOTALL)]
    if disguises:
        hits.append("Disguised text: " + ", ".join(disguises))
    st.markdown("**Warning signs found (simple rules, independent of the model):**")
    if hits:
        for h in hits:
            st.write("• " + h)
    else:
        st.write("None found.")
    st.caption("Genuine bank and delivery messages can also trigger these rules.")

    category = next((n for n, p in CATEGORIES if re.search(p, clean, re.IGNORECASE)), None)
    if category and (score >= threshold or len(hits) >= 2):
        st.markdown(f"**Possible scam type:** {category}")
        st.success("Safe action: " + TIPS[category])
    else:
        st.markdown("**Safe action:** if a message asks you to click, pay or share a code, "
                    "contact the sender through their official app or number, not the message.")


def model_card_page():
    st.title("Model card and limitations")
    st.markdown("""
**Model:** TF-IDF (words and word pairs) with a calibrated Linear SVM, trained on the UCI SMS Spam Collection
after removing 403 duplicate messages (5,169 unique; 80/20 stratified split, zero train/test text overlap).

**Results (held-out test sets)**

| Model | SMS test F1 | SMS test PR-AUC | India-style F1 | India-style PR-AUC |
|---|---|---|---|---|
| Keyword rule | 0.672 | n/a | 0.611 | n/a |
| Naive Bayes | 0.830 | 0.959 | 0.158 | 0.778 |
| Logistic Regression | 0.909 | 0.960 | 0.508 | 0.654 |
| Linear SVM | 0.934 | 0.970 | 0.408 | 0.690 |
| **This app (calibrated Linear SVM)** | 0.927 | 0.970 | 0.424 | 0.689 |

The India-style set is 120 synthetic messages (70 scam, 50 genuine) drafted with AI help, 58% scam, so random
guessing scores 0.583 PR-AUC. A second set of 46 messages written by hand (24 scam, 22 genuine, 52% scam) gives
F1 0.353 and PR-AUC 0.597 for this app (random guessing: 0.522).

**What the tool cannot do**
- It misses most Indian-style scams: the app caught 21 of 70 (30%) in the AI-drafted set and 6 of 24 (25%) in the hand-written set. For the plain SVM, KYC scams were caught 3 of 12 times and loan or investment scams 0 of 6.
- It wrongly flagged 8 of 50 genuine India-style messages in the AI-drafted set, and 8 of 42 genuine bank/OTP messages across both sets (19%; 95% interval about 10% to 33%).
- Hinglish scams were caught less often than English ones (18% vs 36% for the plain SVM in the AI-drafted set).
- It reads text only. It does not check links, sender IDs or phone numbers.
- Disguised text: without clean-up, look-alike letters from other alphabets made the model miss every scam it otherwise caught, and digit swaps halved its recall. Before scoring, the app now removes invisible characters, maps look-alike letters back to Latin, rejoins spaced-out letters and reverses simple digit swaps. This was tested on hand-built attacks only, so a determined attacker may still get through.
- The test messages are small and synthetic, so real scams may be harder or easier, and the uncertainty is large.

**When it is likely to be wrong**
- Scams using KYC, refund, UPI, job or loan wording, or Hinglish.
- Genuine bank alerts with amounts, "call" or "net banking".
- Very short messages.

**Training-data quirks:** `uk` and `150p` act as spam words, and `gt`/`lt` (HTML leftovers) act as genuine-message words.

Do not rely on this tool for financial decisions. When in doubt, call your bank on its official number.
""")


page = st.sidebar.radio("Page", ["Check a message", "Model card and limitations"])
if page == "Check a message":
    check_page()
else:
    model_card_page()