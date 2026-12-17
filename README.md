# 🛡️ ScamShield

A small research demo that gives a second opinion on SMS / WhatsApp-style messages: a scam-risk score, the words that pushed the score up, simple warning signs, a possible scam type and a safe-action tip.

**Live app:** <PASTE YOUR STREAMLIT LINK HERE>
(Free Streamlit apps sleep when nobody visits. If you see a "wake up" button, click it and wait about 30 seconds.)

> ⚠️ **Honest headline:** trained on old UK/Singapore SMS spam, the model scores well on that data (F1 0.93) but **catches only 20 of 70 (29%) of my Indian-style test scams**. A low score does not mean a message is safe. Details below.

---

## 1. Problem and approach

Scam messages in India (fake KYC, refund, UPI, lottery, job offers) often mix English and Hinglish. I wanted to know how far a classic text classifier trained on a public SMS dataset gets, and to measure honestly where it fails.

- **Data:** UCI SMS Spam Collection (5,572 messages, `ham` / `spam`).
- **Models compared:** keyword rule (no learning), Naive Bayes, Logistic Regression, Linear SVM. The last three use TF-IDF on words and word pairs.
- **Final app model:** TF-IDF + Linear SVM with probability calibration (`CalibratedClassifierCV`), so the app can show a risk score.
- **Main metric:** PR-AUC, because the data is imbalanced (accuracy would be 87% for "everything is genuine"). Also reported: false-positive rate at 95% recall, precision, recall, F1.
- **Second test set:** 120 synthetic Indian-style messages (70 scam, 50 genuine) in `evaluation/india_test.csv`, never used for training or tuning.

## 2. The trap: duplicate leakage, and then distribution shift

**Duplicates.** The raw file contains 403 exact duplicate messages. If a message lands in both train and test, the model just memorises it and the score is inflated. I removed duplicates **before** splitting (5,572 → 5,169), found 0 messages with conflicting labels, used a stratified 80/20 split with `random_state=42`, and checked that train/test text overlap is **0**.

**Distribution shift.** A clean split is not enough. The test set still looks like the training set (old UK-style spam). On messages that look like real Indian scams the models fall apart (section 3).

## 3. Results

### SMS test set (1,034 messages, 12.7% spam)

| Model | PR-AUC | FPR @ 95% recall | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Keyword rule | n/a | n/a | 0.716 | 0.634 | 0.672 |
| Naive Bayes | 0.959 | 0.053 | 1.000 | 0.710 | 0.830 |
| Logistic Regression | 0.960 | 0.052 | 0.902 | 0.916 | 0.909 |
| Linear SVM | 0.970 | 0.033 | 0.952 | 0.916 | 0.934 |

Linear SVM at the default threshold: 120 of 131 spam caught, 11 missed, 6 genuine messages wrongly flagged. The test set is small (131 spam), so the 0.960 vs 0.970 gap is probably within noise.

### India-style test set (120 synthetic messages, 58% scam)

Random guessing scores a PR-AUC of **0.583** on this set (versus 0.127 on the SMS set), so the PR-AUC values are not comparable across the two tables.

| Model | PR-AUC | FPR @ 95% recall | Precision | Recall | F1 | Genuine bank/OTP flagged (of 30) |
|---|---|---|---|---|---|---|
| Keyword rule | n/a | n/a | 0.868 | 0.471 | 0.611 | 3 |
| Naive Bayes | 0.778 | 0.84 | 1.000 | 0.086 | 0.158 | 0 |
| Logistic Regression | 0.654 | 0.82 | 0.625 | 0.429 | 0.508 | 14 |
| Linear SVM | 0.690 | 0.84 | 0.714 | 0.286 | 0.408 | 5 |

What the shift looks like (Linear SVM, scams caught): KYC 3 of 12, refund 2 of 10, job 2 of 10, UPI 2 of 10, loan/investment 0 of 6, lottery 5 of 8. English scams 36% caught, Hinglish 18%. It also flags 8 of 50 genuine messages (16%, versus 0.7% on the SMS test set). To catch 95% of Indian scams, every model would have to flag more than 80% of genuine messages.

The most important finding: **on Indian-style messages no learned model beats the simple keyword rule on F1.**

## 4. What failed (and what I learned)

- **The model learned scam vocabulary, not scam intent.** Top spam words are `call`, `txt`, `reply`, `free`, `claim`, `150p`, `uk`. It has never seen `KYC`, `UPI` or `₹`.
- **The keyword rule beat the learned models on Indian messages.** Caveat: its list includes `kyc`, `refund` and `click`, which I wrote before building the India set but using prior knowledge of Indian scams. It is not a fair claim that rules beat learning in general, and the rule still misses 53% of scams.
- **Naive Bayes ranks best but its threshold broke.** PR-AUC 0.778, yet it catches only 6 of 70 scams at the default cut-off, because it learned that only about 12.6% of messages are spam. PR-AUC measures ranking; precision/recall depend on a threshold that does not transfer between datasets. I did not re-pick the threshold on the India set.
- **SMS mistakes.** Missed spam was very short (`ringtoneking 84484`), news-style, or avoided the usual words. False alarms were chat containing `text` / `call` / `your`, and a genuine bank security notice ("never share your password"), a warning sign for real Indian bank alerts.
- **Data quirks.** `gt` and `lt` act as "genuine" words only because the raw text contains HTML-encoded `&gt;` / `&lt;`.
- **Synthetic test links use `.example` domains**, which are tokenised differently from real `.com` / `.in` links. This may have changed the scores slightly.
- **Process problems:** several commits and scripts were empty because the editor had not saved the file; a push failed because two GitHub accounts were logged in on one laptop; PowerShell does not accept the Linux `mkdir a b c` form. I now check file sizes and the commit summary (insertions > 0) before moving on.

## 5. Limitations

- Text only: no link reputation, sender ID or phone-number checks.
- Look-alike characters (e.g. Cyrillic letters), odd spacing and Hinglish spelling variants were **not** tested.
- The India-style set is small (70 scams, 50 genuine) and synthetic, so percentages are approximate and real scams may be easier or harder.
- The India-set numbers above were measured on the plain Linear SVM from the notebook. The deployed model is the calibrated version of it and was not separately re-scored on the India set.
- Not tested on real user messages. Do not use this for financial decisions.

## 6. Not done (future work)

- URL / phishing-link model (planned: pre-click features only, Tranco list for benign domains)
- Adversarial tests (look-alike characters, spacing)
- A fix experiment: retrain on SMS + a separate batch of India-style training messages, then score on the untouched 120-message test set
- Self-contained split script (the split is currently created in the notebook)

## 7. How to run

```bash
pip install -r requirements-dev.txt
python src/download_data.py          # fetches the UCI SMS dataset into data/
# open notebooks/01_cleaning_and_eda.ipynb and Run All
#   -> cleans, splits, and writes data/train.csv and data/test.csv
python src/train_model.py            # trains the calibrated SVM -> models/scamshield.joblib
streamlit run app.py                 # local app at http://localhost:8501
pytest                               # runs tests/test_app.py
```

The data files are not committed (`data/` is git-ignored); `models/scamshield.joblib` is committed so the deployed app does not train at startup.

## 8. Repository layout

```
app.py                       Streamlit app (check page + model card page)
src/download_data.py         downloads the dataset
src/train_model.py           trains and saves the final model
notebooks/01_cleaning_and_eda.ipynb   cleaning, EDA, 4-model comparison, error analysis, India-style evaluation
evaluation/india_test.csv    120 synthetic Indian-style test messages
models/scamshield.joblib     saved model
tests/test_app.py            model and app tests
```

## 9. AI-use disclosure

I used Claude (Anthropic) as a step-by-step guide and coding assistant.

**What Claude did:** proposed the project choice and plan; wrote the starter code for the download script, notebook cells (cleaning, EDA, models, error analysis, India evaluation), `train_model.py`, `app.py` and `tests/test_app.py`; drafted the first version of the 120 India-style test messages (including the `.example` links and the fake numbers); drafted the wording of this README and the in-app model card.

**What I did:** ran every command and notebook cell myself on my own machine, debugged setup problems (virtual environment, installs, GitHub login, unsaved files), checked outputs against what was expected, deployed the app and tested it on my phone. <EDIT THIS: say exactly what you changed, e.g. "I rewrote N of the 120 test messages in my own Hinglish/Punjabi/Marathi, changed X in the app, and read all the missed spam and false alarms myself.">

**What I did not verify:** the 120 test messages are AI-drafted, so the India-style scores may not reflect real-world scam traffic.

## 10. Data sources

- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- India-style test messages: synthetic, no real numbers, names, accounts or links.