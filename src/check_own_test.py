"""Checks evaluation/own_test.csv before you score it. Run from the project root:

    python src/check_own_test.py

It only checks format and safety. It never changes your file.
"""
import re
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
path = ROOT / "evaluation" / "own_test.csv"
GENUINE = {"otp", "bank_alert", "delivery", "chat", "appointment", "telecom", "utility", "travel"}
SCAM = {"kyc", "refund", "lottery", "job", "upi", "utility", "loan", "impersonation"}
problems, warnings = [], []

try:
    df = pd.read_csv(path, encoding="utf-8")
except Exception as e:
    sys.exit(f"Could not read {path.name} as UTF-8 CSV: {e}")

if list(df.columns) != ["text", "label", "category", "language"]:
    sys.exit(f"Columns must be exactly text,label,category,language. Found: {list(df.columns)}")

df["text"] = df["text"].astype(str).str.strip()
print(f"Rows: {len(df)}")
print(df["label"].value_counts().to_string(), "\n")

bad = df[~df["label"].isin(["spam", "ham"])]
if len(bad):
    problems.append(f"{len(bad)} rows have a label other than spam/ham (rows {list(bad.index + 2)[:8]})")
if df["text"].eq("").any() or df["text"].eq("nan").any():
    problems.append("some rows have empty text")
dup = df[df["text"].duplicated(keep=False)]
if len(dup):
    problems.append(f"{len(dup)} rows are duplicates of each other")

for _, r in df.iterrows():
    if r["label"] == "spam" and r["category"] in GENUINE - SCAM:
        warnings.append(f"spam row with genuine-type category '{r['category']}': {r['text'][:50]}")
    if r["label"] == "ham" and r["category"] in SCAM - GENUINE:
        warnings.append(f"genuine row with scam-type category '{r['category']}': {r['text'][:50]}")

india = pd.read_csv(ROOT / "evaluation" / "india_test.csv", encoding="utf-8")
overlap = set(df["text"].str.lower()) & set(india["text"].str.lower())
if overlap:
    problems.append(f"{len(overlap)} messages are identical to messages in india_test.csv")

pii = {
    "possible real mobile number (10 digits)": r"(?<!\d)(?:\+?91[- ]?)?[6-9]\d{9}(?!\d)",
    "possible Aadhaar/card number (12+ digits)": r"(?<!\d)\d{12,}(?!\d)",
    "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
}
for name, pat in pii.items():
    hits = df[df["text"].str.contains(pat, regex=True)]
    if len(hits):
        problems.append(f"{len(hits)} rows contain a {name}: use X's instead (e.g. 98XXXXXXXX). Rows {list(hits.index + 2)[:8]}")
real_links = df[df["text"].str.contains(r"https?://|www\.", case=False, regex=True)]
if len(real_links):
    warnings.append(f"{len(real_links)} rows contain real-looking links; use fake domains like name.example")

print("Language mix:", df["language"].value_counts().to_dict())
non_en = (df["language"] != "en").sum()
if len(df) < 40:
    warnings.append("fewer than 40 messages (aim for 40 to 50)")
if non_en < 12:
    warnings.append(f"only {non_en} non-English messages; aim for at least 12")
if (df["label"] == "spam").sum() < 15 or (df["label"] == "ham").sum() < 15:
    warnings.append("fewer than 15 messages in one class")

print()
for p in problems:
    print("PROBLEM:", p)
for w in warnings:
    print("warning:", w)
if not problems and not warnings:
    print("All checks passed. You can run: python src/evaluate_extras.py")
elif not problems:
    print("\nNo blocking problems. Review the warnings, then run: python src/evaluate_extras.py")
else:
    print("\nFix the PROBLEM lines above, then run this check again.")