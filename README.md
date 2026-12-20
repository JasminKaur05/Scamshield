# 🛡️ ScamShield

A small research demo that gives a second opinion on SMS / WhatsApp-style messages: a scam-risk score, the words that pushed the score up, simple warning signs, a possible scam type and a safe-action tip.

**Live app:** https://scamshield-jasmin.streamlit.app/
(Free Streamlit apps sleep when nobody visits. If you see a "wake up" button, click it and wait about 30 seconds.)

> ⚠️ **Honest headline:** trained on old UK/Singapore SMS spam, the model scores well on that data (F1 0.93) but **catches only about a quarter to a third of Indian-style scams**: 21 of 70 (30%) in an AI-drafted test set and 6 of 24 (25%) in messages I wrote myself. Look-alike (Cyrillic) letters defeated it completely until I added a text clean-up step. A low score does not mean a message is safe. Details below.

---

## 1. Problem and approach

Scam messages in India (fake KYC, refund, UPI, lottery, job offers) often mix English and Hinglish. I wanted to know how far a classic text classifier trained on a public SMS dataset gets, and to measure honestly where it fails.

- **Data:** UCI SMS Spam Collection (5,572 messages, `ham` / `spam`).
- **Models compared:** keyword rule (no learning), Naive Bayes, Logistic Regression, Linear SVM. The last three use TF-IDF on words and word pairs.
- **Final app model:** TF-IDF + Linear SVM with probability calibration (`CalibratedClassifierCV`), so the app can show a risk score.
- **Text clean-up before scoring:** `normalize.py` removes invisible characters, maps look-alike letters back to Latin, rejoins spaced-out letters and reverses digit swaps inside words. The model is not retrained.
- **Main metric:** PR-AUC, because the data is imbalanced (accuracy would be 87% for "everything is genuine"). Also reported: false-positive rate at 95% recall, precision, recall, F1.
- **Test sets:** (1) the SMS test split; (2) 120 synthetic Indian-style messages drafted with AI help (`evaluation/india_test.csv`); (3) 46 messages I wrote myself (`evaluation/own_test.csv`). Sets 2 and 3 were never used for training or tuning.

## 2. The trap: duplicate leakage, and then distribution shift

**Duplicates.** The raw file contains 403 exact duplicate messages. I removed them **before** splitting (5,572 → 5,169), found 0 messages with conflicting labels, used a stratified 80/20 split with `random_state=42`, and checked that train/test text overlap is **0**.

I also measured whether this mattered (Linear SVM, mean ± std over 5 random seeds):

| Setup | Test rows also seen in training | PR-AUC | F1 |
|---|---|---|---|
| Random split, duplicates kept | 11.2% | 0.978 ± 0.007 | 0.948 ± 0.017 |
| Duplicates removed, then split | 0.0% | 0.975 ± 0.008 | 0.951 ± 0.014 |

Duplicate leakage is real but small here: the difference is within noise, because the duplicated messages are mostly short genuine ones the model already gets right.

**Distribution shift is the trap that actually destroys the numbers.** The SMS test set looks like the training set (old UK-style spam). On messages that look like real Indian scams, PR-AUC falls from 0.970 to 0.689 (AI-drafted set) and 0.597 (my own set), close to the chance level (section 3).

## 3. Results

### SMS test set (1,034 messages, 12.7% spam)

| Model | PR-AUC | FPR @ 95% recall | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Keyword rule | n/a | n/a | 0.716 | 0.634 | 0.672 |
| Naive Bayes | 0.959 | 0.053 | 1.000 | 0.710 | 0.830 |
| Logistic Regression | 0.960 | 0.052 | 0.902 | 0.916 | 0.909 |
| Linear SVM | 0.970 | 0.033 | 0.952 | 0.916 | 0.934 |
| **Deployed: calibrated Linear SVM (threshold 0.5)** | 0.970 | 0.039 | 0.938 | 0.916 | 0.927 |

Linear SVM at the default threshold: 120 of 131 spam caught, 11 missed, 6 genuine messages wrongly flagged. The test set is small (131 spam), so the 0.960 vs 0.970 gap is probably within noise.

### India-style test set (120 synthetic messages drafted with AI help, 58% scam)

Random guessing scores a PR-AUC equal to the scam share: **0.583** here and 0.127 on the SMS set, so PR-AUC values are not comparable across tables.

| Model | PR-AUC | FPR @ 95% recall | Precision | Recall | F1 | Genuine bank/OTP flagged (of 30) |
|---|---|---|---|---|---|---|
| Keyword rule | n/a | n/a | 0.868 | 0.471 | 0.611 | 3 |
| Naive Bayes | 0.778 | 0.84 | 1.000 | 0.086 | 0.158 | 0 |
| Logistic Regression | 0.654 | 0.82 | 0.625 | 0.429 | 0.508 | 14 |
| Linear SVM | 0.690 | 0.84 | 0.714 | 0.286 | 0.408 | 5 |
| **Deployed: calibrated Linear SVM (threshold 0.5)** | 0.689 | 0.84 | 0.724 | 0.300 | 0.424 | 5 |

The deployed model catches 21 of 70 scams (30%) and wrongly flags 8 of 50 genuine messages (16%, versus 0.9% on the SMS test set).

Where it fails (plain Linear SVM, scams caught): KYC 3 of 12, refund 2 of 10, job 2 of 10, UPI 2 of 10, loan/investment 0 of 6, lottery 5 of 8. English scams 36% caught, Hinglish 18%. To catch 95% of Indian scams, every model would have to flag more than 80% of genuine messages.

The most important finding: **on these Indian-style messages no learned model beats the simple keyword rule on F1.**

### My own messages (46 messages I wrote myself, 52% scam)

I wrote these after seeing the results above, in my own words and typing style, so that the conclusion does not depend on AI-drafted test messages. 24 scams and 22 genuine; 31 English, 13 Hinglish, 1 Punjabi, 1 Marathi (Roman script). All details are fake. Scored once, no tuning.

| Model | PR-AUC (chance 0.522) | FPR @ 95% recall | Precision | Recall | F1 | Genuine flagged |
|---|---|---|---|---|---|---|
| Deployed: calibrated Linear SVM (threshold 0.5) | 0.597 | 0.682 | 0.600 | 0.250 | 0.353 | 4 of 22 |

It catches 6 of 24 scams (25%), almost the same as on the AI-drafted set, so the weakness is not an artefact of how those messages were written. Only the deployed model was scored on this set.

### False-positive rate on genuine bank and OTP messages (deployed model)

| Test set | Flagged | False-positive rate | 95% interval |
|---|---|---|---|
| AI-drafted India-style set | 5 of 30 | 17% | 7% to 34% |
| My own messages | 3 of 12 | 25% | 9% to 53% |
| Both combined | 8 of 42 | 19% | about 10% to 33% |

The intervals are wide because the samples are small.

### 3b. Adversarial tests and a text clean-up defence (deployed model, threshold 0.5)

Each disguise is applied to the scam messages of both Indian-style sets (94 scams; 27 are caught unmodified, 29% recall). "Still caught" uses only those 27. The defence (`normalize.py`) cleans the text before scoring; the model is not retrained.

| Disguise | Still caught, no defence | Still caught, with clean-up | Recall after, no defence | Recall after, with clean-up |
|---|---|---|---|---|
| Look-alike letters (Cyrillic) | 0 of 27 | 27 of 27 | 0% | 29% |
| Spaced-out trigger words (K Y C) | 21 of 27 | 26 of 27 | 23% | 28% |
| Zero-width characters inside trigger words | 21 of 27 | 27 of 27 | 23% | 29% |
| Digit swaps (o→0, i→1) | 10 of 27 | 22 of 27 | 12% | 27% |
| Hinglish spelling variants (37 Hinglish scams) | 5 of 6 | 5 of 6 | 16% | 16% |

Look-alike letters defeated the raw model completely, because the changed words become unseen tokens. The clean-up restores recall to about the undisguised level (29%), but it does **not** make the model catch more scams: the weakness in section 3 is unchanged.

On ordinary messages the clean-up changed 57 of 1,034 SMS test messages and none in the two Indian-style sets, with identical PR-AUC, recall and false alarms before and after.

Caveats: the clean-up was designed against these same attack types, so this is a best case and a determined attacker could use disguises it does not handle. Digit swaps are not fully reversed (5 of 27 still missed, probably swaps at the start of a word). The Hinglish row is **inconclusive**: only 6 Hinglish scams were caught to begin with, and the clean-up does not address spelling variants. Full output: `evaluation/extras_results.md`.

## 4. What failed (and what I learned)

- **The model learned scam vocabulary, not scam intent.** Top spam words are `call`, `txt`, `reply`, `free`, `claim`, `150p`, `uk`. It has never seen `KYC`, `UPI` or `₹`.
- **The keyword rule beat the learned models on Indian messages.** Caveat: its list includes `kyc`, `refund` and `click`, which I wrote before building the India set but using prior knowledge of Indian scams. It is not a fair claim that rules beat learning in general, and the rule still misses 53% of scams.
- **Duplicate removal mattered much less than I expected** (PR-AUC 0.978 vs 0.975). I assumed it was the main trap; distribution shift turned out to be far bigger.
- **Look-alike letters completely defeated a plain TF-IDF model**, and digit swaps halved its recall. A simple text clean-up fixed most of this, but it only restores the original 29% recall, and I tested it on the same attacks I designed it against.
- **My AI-drafted test set could have been unfairly hard or easy**, so I wrote a second set myself. The result was nearly the same (25% vs 30% recall), which is why I trust the conclusion.
- **Naive Bayes ranks best but its threshold broke.** PR-AUC 0.778, yet it catches only 6 of 70 scams at the default cut-off, because it learned that only about 12.6% of messages are spam. PR-AUC measures ranking; precision/recall depend on a threshold that does not transfer between datasets. I did not re-pick the threshold on the India set.
- **SMS mistakes.** Missed spam was very short (`ringtoneking 84484`), news-style, or avoided the usual words. False alarms were chat containing `text` / `call` / `your`, and a genuine bank security notice ("never share your password"), a warning sign for real Indian bank alerts.
- **Data quirks.** `gt` and `lt` act as "genuine" words only because the raw text contains HTML-encoded `&gt;` / `&lt;`.
- **Synthetic test links use `.example` domains** in the AI-drafted set, which are tokenised differently from real `.com` / `.in` links. This may have changed the scores slightly.
- **Process problems:** several commits and scripts were empty because the editor had not saved the file; a push failed because two GitHub accounts were logged in on one laptop; PowerShell does not accept the Linux `mkdir a b c` form. I now check file sizes and the commit summary (insertions > 0) before moving on.

## 5. Limitations

- Text only: no link reputation, sender ID or phone-number checks, and no URL model.
- The Indian-style test sets are small (94 scams, 72 genuine in total) and synthetic, so percentages are approximate and real scams may be easier or harder. Confidence intervals are wide.
- The adversarial tests are a small hand-built set, and the clean-up defence was designed against the same attacks it was tested on. Hinglish robustness could not be judged. Punjabi and Marathi are represented by one message each.
- Not tested on real user messages. Do not use this for financial decisions.

## 6. Not done (future work)

- URL / phishing-link model (planned: pre-click features only, Tranco list for benign domains)
- A fix experiment: retrain on SMS + a separate batch of India-style training messages, then score on the untouched test sets
- Self-contained split script (the split is currently created in the notebook)

## 7. How to run

```bash
pip install -r requirements-dev.txt
python src/download_data.py          # fetches the UCI SMS dataset into data/
# open notebooks/01_cleaning_and_eda.ipynb and Run All
#   -> cleans, splits, and writes data/train.csv and data/test.csv
python src/train_model.py            # trains the calibrated SVM -> models/scamshield.joblib
python src/check_own_test.py         # checks the format of my own test messages
python src/evaluate_extras.py        # re-scores deployed model, leakage ablation, adversarial tests
streamlit run app.py                 # local app at http://localhost:8501
pytest                               # runs tests/test_app.py
```

The data files are not committed (`data/` is git-ignored); `models/scamshield.joblib` is committed so the deployed app does not train at startup.

## 8. Repository layout

```
app.py                       Streamlit app (check page + model card page)
src/download_data.py         downloads the dataset
src/train_model.py           trains and saves the final model
src/evaluate_extras.py       deployed-model re-score, leakage ablation, adversarial tests, clean-up defence
normalize.py                 text clean-up applied before scoring
src/check_own_test.py        format and safety check for my own test messages
notebooks/01_cleaning_and_eda.ipynb   cleaning, EDA, 4-model comparison, error analysis, India-style evaluation
evaluation/india_test.csv    120 synthetic Indian-style test messages (AI-drafted)
evaluation/own_test.csv      46 test messages I wrote myself
evaluation/extras_results.md output of src/evaluate_extras.py
models/scamshield.joblib     saved model
tests/test_app.py            model and app tests
tests/test_normalize.py      tests for the text clean-up
```

## 9. AI-use disclosure

I used Claude (Anthropic) as a step-by-step guide and coding assistant.

**What Claude did:** proposed the project choice and plan; wrote the starter code for the download script, notebook cells (cleaning, EDA, models, error analysis, India evaluation), `train_model.py`, `evaluate_extras.py`, `check_own_test.py`, `normalize.py`, `app.py`, `tests/test_app.py` and `tests/test_normalize.py`; drafted the first version of the 120 India-style test messages in `india_test.csv` (including the `.example` links and the fake numbers); drafted the wording of this README and the in-app model card.

**What I did:** ran every command and notebook cell myself on my own machine, debugged setup problems (virtual environment, installs, GitHub login, unsaved files), checked outputs against what was expected, deployed the app and tested it on my phone. I wrote the 46 messages in `own_test.csv` myself, in my own words (Claude only gave the list of categories to cover and the format, and wrote the checker script). I did not edit the AI-drafted 120 messages or the app text, so their wording and the results on that set reflect the AI's drafts.

**What I did not verify:** the 120 AI-drafted messages may not reflect real-world scam traffic, and my 46 messages are a small sample.

## 10. Data sources

- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- India-style test messages: synthetic, no real numbers, names, accounts or links.