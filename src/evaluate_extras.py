"""Extra evaluation for ScamShield. Run from the project root:

    python src/evaluate_extras.py

Needs: models/scamshield.joblib, data/SMSSpamCollection, data/test.csv,
       evaluation/india_test.csv  (and optionally evaluation/own_test.csv).
Writes: evaluation/extras_results.md  (paste the tables into the README).

Parts
  1. Deployed (calibrated) model scored on every labelled test set at threshold 0.5
  2. Leakage ablation: random split WITH duplicates vs de-duplicated split
  3. Adversarial tests: look-alike letters, odd spacing, zero-width characters,
     digit swaps, Hinglish spelling variants
"""
import math
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from normalize import normalize_text  # noqa: E402

THRESHOLD = 0.5
lines = []


def log(text=""):
    print(text)
    lines.append(text)


def md_table(rows, columns):
    log("| " + " | ".join(columns) + " |")
    log("|" + "---|" * len(columns))
    for r in rows:
        log("| " + " | ".join(str(r[c]) for c in columns) + " |")
    log()


def fpr_at_recall(y, scores, target=0.95):
    fpr, tpr, _ = roc_curve(y, scores)
    return float(fpr[np.argmax(tpr >= target)])


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---------------------------------------------------------------- load model
bundle = joblib.load(ROOT / "models" / "scamshield.joblib")
vec, clf = bundle["vec"], bundle["clf"]


def score(texts):
    return clf.predict_proba(vec.transform(list(texts)))[:, 1]


# ------------------------------------------------- 1. deployed model re-score
log("# Extra evaluation results")
log()
log(f"Deployed model = TF-IDF + calibrated Linear SVM, alert threshold {THRESHOLD}.")
log()
log("## 1. Deployed model on each labelled test set")
log()

sets = {"SMS test (1,034)": pd.read_csv(ROOT / "data" / "test.csv"),
        "India-style (120)": pd.read_csv(ROOT / "evaluation" / "india_test.csv", encoding="utf-8")}
own_path = ROOT / "evaluation" / "own_test.csv"
if own_path.exists():
    own = pd.read_csv(own_path, encoding="utf-8")
    sets[f"Own messages ({len(own)})"] = own

rows, labelled = [], []
for name, df in sets.items():
    y = (df["label"] == "spam").astype(int).values
    s = score(df["text"])
    pred = (s >= THRESHOLD).astype(int)
    rows.append({
        "Test set": name,
        "Scam share": f"{y.mean():.2f}",
        "PR-AUC": f"{average_precision_score(y, s):.3f}",
        "FPR @95% recall": f"{fpr_at_recall(y, s):.3f}",
        "Precision": f"{precision_score(y, pred, zero_division=0):.3f}",
        "Recall": f"{recall_score(y, pred):.3f}",
        "F1": f"{f1_score(y, pred, zero_division=0):.3f}",
        "Genuine flagged": f"{int(((pred == 1) & (y == 0)).sum())} of {int((y == 0).sum())}",
    })
    if "category" in df.columns:
        labelled.append(df.assign(score=s, pred=pred, y=y, source=name))
md_table(rows, list(rows[0].keys()))
log("Chance level for PR-AUC equals the scam share in each set.")
log()

if labelled:
    allp = pd.concat(labelled, ignore_index=True)
    bank = allp[(allp.y == 0) & allp["category"].isin(["otp", "bank_alert"])]
    brows = []
    for src, g in bank.groupby("source"):
        k, n = int(g.pred.sum()), len(g)
        lo, hi = wilson(k, n)
        brows.append({"Test set": src, "Genuine bank/OTP flagged": f"{k} of {n}",
                      "False-positive rate": f"{k / n:.0%}",
                      "95% interval": f"{lo:.0%} to {hi:.0%}"})
    log("False-positive rate on genuine bank and OTP messages (deployed model):")
    log()
    md_table(brows, list(brows[0].keys()))

# ------------------------------------------------------ 2. leakage ablation
log("## 2. Leakage ablation: does removing duplicates matter?")
log()
raw = pd.read_csv(ROOT / "data" / "SMSSpamCollection", sep="\t", header=None,
                  names=["label", "text"])
dedup = raw.drop_duplicates(subset="text", keep="first").reset_index(drop=True)


def fit_eval(frame, seed):
    tr, te = train_test_split(frame, test_size=0.2, stratify=frame["label"], random_state=seed)
    pipe = make_pipeline(TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LinearSVC(class_weight="balanced"))
    ytr, yte = (tr["label"] == "spam").astype(int), (te["label"] == "spam").astype(int)
    pipe.fit(tr["text"], ytr)
    s = pipe.decision_function(te["text"])
    return {
        "pr_auc": average_precision_score(yte, s),
        "f1": f1_score(yte, pipe.predict(te["text"])),
        "fpr95": fpr_at_recall(yte, s),
        "overlap": float(te["text"].isin(set(tr["text"])).mean()),
    }


SEEDS = [42, 0, 1, 2, 3]
arows = []
for name, frame in [("Random split, duplicates kept (leaky)", raw),
                    ("Duplicates removed, then split (clean)", dedup)]:
    res = pd.DataFrame([fit_eval(frame, sd) for sd in SEEDS])
    arows.append({
        "Setup": name,
        "Test rows seen in training": f"{res.overlap.mean():.1%}",
        "PR-AUC": f"{res.pr_auc.mean():.3f} +/- {res.pr_auc.std():.3f}",
        "F1": f"{res.f1.mean():.3f} +/- {res.f1.std():.3f}",
        "FPR @95% recall": f"{res.fpr95.mean():.3f} +/- {res.fpr95.std():.3f}",
    })
md_table(arows, list(arows[0].keys()))
log(f"Linear SVM (uncalibrated), mean +/- std over {len(SEEDS)} random seeds. "
    "Report whatever gap you see: if it is small, say so.")
log()

# ------------------------------------------------------- 3. adversarial tests
log("## 3. Adversarial tests on scam messages")
log()

TRIGGERS = ["kyc", "refund", "otp", "upi", "click", "link", "claim", "lottery", "prize",
            "blocked", "urgent", "update", "verify", "loan", "bank", "winner", "account"]
trig_re = re.compile(r"\b(" + "|".join(TRIGGERS) + r")\b", re.IGNORECASE)

LOOK = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "c": "\u0441", "p": "\u0440",
        "x": "\u0445", "i": "\u0456", "y": "\u0443",
        "A": "\u0410", "E": "\u0415", "O": "\u041e", "C": "\u0421", "P": "\u0420", "X": "\u0425"}
HINGLISH = {"aapka": "apka", "aapko": "apko", "karein": "karen", "karo": "kro", "hai": "h",
            "hain": "hn", "abhi": "abi", "jaldi": "jldi", "nahi": "nhi", "warna": "varna",
            "turant": "turrant", "kamao": "kamaao", "paisa": "paise", "liye": "lie"}
hing_re = re.compile(r"\b(" + "|".join(HINGLISH) + r")\b", re.IGNORECASE)

PERTURBATIONS = {
    "Look-alike letters (Cyrillic)": lambda t: "".join(LOOK.get(ch, ch) for ch in t),
    "Spaced-out trigger words (K Y C)": lambda t: trig_re.sub(lambda m: " ".join(m.group(0)), t),
    "Zero-width characters inside trigger words": lambda t: trig_re.sub(lambda m: "\u200b".join(m.group(0)), t),
    "Digit swaps (o->0, i->1)": lambda t: t.replace("o", "0").replace("O", "0").replace("i", "1").replace("I", "1"),
    "Hinglish spelling variants": lambda t: hing_re.sub(lambda m: HINGLISH[m.group(0).lower()], t),
}

if labelled:
    scams = allp[allp.y == 1].copy()
    caught = scams[scams.pred == 1]
    log(f"Scam messages tested: {len(scams)}. Originally caught at threshold {THRESHOLD}: {len(caught)}.")
    log()
    prow = []
    for name, fn in PERTURBATIONS.items():
        is_hing = name.startswith("Hinglish")
        base_all = scams[scams.language == "hinglish"] if is_hing and "language" in scams else scams
        base_caught = base_all[base_all.pred == 1]
        changed_all = base_all["text"].apply(fn)
        changed_caught = base_caught["text"].apply(fn)
        still = int((score(changed_caught) >= THRESHOLD).sum()) if len(base_caught) else 0
        after_all = float((score(changed_all) >= THRESHOLD).mean()) if len(base_all) else float("nan")
        prow.append({
            "Perturbation": name,
            "Messages": len(base_all),
            "Recall before": f"{(base_all.pred == 1).mean():.0%}",
            "Recall after": f"{after_all:.0%}",
            "Originally caught, still caught": f"{still} of {len(base_caught)}",
        })
    md_table(prow, list(prow[0].keys()))
    log("The Hinglish row uses Hinglish scams only. These perturbations are hand-built, "
        "so they show sensitivity, not a full attack evaluation.")
    log()
    ex = scams["text"].iloc[0]
    log("Example of each perturbation on one scam message:")
    log()
    log(f"- Original: {ex}")
    for name, fn in PERTURBATIONS.items():
        log(f"- {name}: {fn(ex)}")
    log()


    # ---------------------------------------------- 4. defence: text normalisation
    log("## 4. Defence: text normalisation before scoring")
    log()
    log("The app removes invisible characters, maps look-alike letters back to Latin, rejoins "
        "spaced-out letters and reverses digit swaps. The model is not retrained.")
    log()
    log("### 4a. Does the clean-up change scores on ordinary (unmodified) messages?")
    log()
    crow = []
    for name, df in sets.items():
        y = (df["label"] == "spam").astype(int).values
        raw_s = score(df["text"])
        norm_texts = df["text"].map(normalize_text)
        norm_s = score(norm_texts)
        crow.append({
            "Test set": name,
            "Messages changed by clean-up": f"{int((norm_texts != df['text'].str.strip()).sum())} of {len(df)}",
            "PR-AUC raw": f"{average_precision_score(y, raw_s):.3f}",
            "PR-AUC cleaned": f"{average_precision_score(y, norm_s):.3f}",
            "Recall raw": f"{recall_score(y, (raw_s >= THRESHOLD).astype(int)):.3f}",
            "Recall cleaned": f"{recall_score(y, (norm_s >= THRESHOLD).astype(int)):.3f}",
            "Genuine flagged raw": int(((raw_s >= THRESHOLD) & (y == 0)).sum()),
            "Genuine flagged cleaned": int(((norm_s >= THRESHOLD) & (y == 0)).sum()),
        })
    md_table(crow, list(crow[0].keys()))

    log("### 4b. Adversarial tests with and without the clean-up")
    log()
    log("Scams caught unmodified are tested again after each disguise. "
        "'Still caught' counts only those originally caught.")
    log()
    drow = []
    for name, fn in PERTURBATIONS.items():
        is_hing = name.startswith("Hinglish")
        base_all = scams[scams.language == "hinglish"] if is_hing and "language" in scams else scams
        base_caught = base_all[base_all.pred == 1]
        disguised_all = base_all["text"].apply(fn)
        disguised_caught = base_caught["text"].apply(fn)
        n = len(base_caught)
        no_def = int((score(disguised_caught) >= THRESHOLD).sum()) if n else 0
        with_def = int((score(disguised_caught.map(normalize_text)) >= THRESHOLD).sum()) if n else 0
        rec_no = float((score(disguised_all) >= THRESHOLD).mean()) if len(base_all) else float("nan")
        rec_with = float((score(disguised_all.map(normalize_text)) >= THRESHOLD).mean()) if len(base_all) else float("nan")
        drow.append({
            "Perturbation": name,
            "Still caught, no defence": f"{no_def} of {n}",
            "Still caught, with clean-up": f"{with_def} of {n}",
            "Recall after, no defence": f"{rec_no:.0%}",
            "Recall after, with clean-up": f"{rec_with:.0%}",
        })
    md_table(drow, list(drow[0].keys()))
    log("The clean-up was designed against these same attack types, so this is a best case. "
        "A determined attacker could use disguises it does not handle.")
    log()

(ROOT / "evaluation").mkdir(exist_ok=True)
(ROOT / "evaluation" / "extras_results.md").write_text("\n".join(lines), encoding="utf-8")
print("Saved evaluation/extras_results.md")