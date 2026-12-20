# Extra evaluation results

Deployed model = TF-IDF + calibrated Linear SVM, alert threshold 0.5.

## 1. Deployed model on each labelled test set

| Test set | Scam share | PR-AUC | FPR @95% recall | Precision | Recall | F1 | Genuine flagged |
|---|---|---|---|---|---|---|---|
| SMS test (1,034) | 0.13 | 0.970 | 0.039 | 0.938 | 0.916 | 0.927 | 8 of 903 |
| India-style (120) | 0.58 | 0.689 | 0.840 | 0.724 | 0.300 | 0.424 | 8 of 50 |
| Own messages (46) | 0.52 | 0.597 | 0.682 | 0.600 | 0.250 | 0.353 | 4 of 22 |

Chance level for PR-AUC equals the scam share in each set.

False-positive rate on genuine bank and OTP messages (deployed model):

| Test set | Genuine bank/OTP flagged | False-positive rate | 95% interval |
|---|---|---|---|
| India-style (120) | 5 of 30 | 17% | 7% to 34% |
| Own messages (46) | 3 of 12 | 25% | 9% to 53% |

## 2. Leakage ablation: does removing duplicates matter?

| Setup | Test rows seen in training | PR-AUC | F1 | FPR @95% recall |
|---|---|---|---|---|
| Random split, duplicates kept (leaky) | 11.2% | 0.978 +/- 0.007 | 0.948 +/- 0.017 | 0.014 +/- 0.011 |
| Duplicates removed, then split (clean) | 0.0% | 0.975 +/- 0.008 | 0.951 +/- 0.014 | 0.016 +/- 0.014 |

Linear SVM (uncalibrated), mean +/- std over 5 random seeds. Report whatever gap you see: if it is small, say so.

## 3. Adversarial tests on scam messages

Scam messages tested: 94. Originally caught at threshold 0.5: 27.

| Perturbation | Messages | Recall before | Recall after | Originally caught, still caught |
|---|---|---|---|---|
| Look-alike letters (Cyrillic) | 94 | 29% | 0% | 0 of 27 |
| Spaced-out trigger words (K Y C) | 94 | 29% | 23% | 21 of 27 |
| Zero-width characters inside trigger words | 94 | 29% | 23% | 21 of 27 |
| Digit swaps (o->0, i->1) | 94 | 29% | 12% | 10 of 27 |
| Hinglish spelling variants | 37 | 16% | 16% | 5 of 6 |

The Hinglish row uses Hinglish scams only. These perturbations are hand-built, so they show sensitivity, not a full attack evaluation.

Example of each perturbation on one scam message:

- Original: Dear customer, your KYC expires today. Update now at kyc-update-bank.example or your account will be blocked.
- Look-alike letters (Cyrillic): Dеаr сustоmеr, уоur KYС ехріrеs tоdау. Uрdаtе nоw аt kус-uрdаtе-bаnk.ехаmрlе оr уоur ассоunt wіll bе blосkеd.
- Spaced-out trigger words (K Y C): Dear customer, your K Y C expires today. U p d a t e now at k y c-u p d a t e-b a n k.example or your a c c o u n t will be b l o c k e d.
- Zero-width characters inside trigger words: Dear customer, your K​Y​C expires today. U​p​d​a​t​e now at k​y​c-u​p​d​a​t​e-b​a​n​k.example or your a​c​c​o​u​n​t will be b​l​o​c​k​e​d.
- Digit swaps (o->0, i->1): Dear cust0mer, y0ur KYC exp1res t0day. Update n0w at kyc-update-bank.example 0r y0ur acc0unt w1ll be bl0cked.
- Hinglish spelling variants: Dear customer, your KYC expires today. Update now at kyc-update-bank.example or your account will be blocked.

## 4. Defence: text normalisation before scoring

The app removes invisible characters, maps look-alike letters back to Latin, rejoins spaced-out letters and reverses digit swaps. The model is not retrained.

### 4a. Does the clean-up change scores on ordinary (unmodified) messages?

| Test set | Messages changed by clean-up | PR-AUC raw | PR-AUC cleaned | Recall raw | Recall cleaned | Genuine flagged raw | Genuine flagged cleaned |
|---|---|---|---|---|---|---|---|
| SMS test (1,034) | 57 of 1034 | 0.970 | 0.970 | 0.916 | 0.916 | 8 | 8 |
| India-style (120) | 0 of 120 | 0.689 | 0.689 | 0.300 | 0.300 | 8 | 8 |
| Own messages (46) | 0 of 46 | 0.597 | 0.597 | 0.250 | 0.250 | 4 | 4 |

### 4b. Adversarial tests with and without the clean-up

Scams caught unmodified are tested again after each disguise. 'Still caught' counts only those originally caught.

| Perturbation | Still caught, no defence | Still caught, with clean-up | Recall after, no defence | Recall after, with clean-up |
|---|---|---|---|---|
| Look-alike letters (Cyrillic) | 0 of 27 | 27 of 27 | 0% | 29% |
| Spaced-out trigger words (K Y C) | 21 of 27 | 26 of 27 | 23% | 28% |
| Zero-width characters inside trigger words | 21 of 27 | 27 of 27 | 23% | 29% |
| Digit swaps (o->0, i->1) | 10 of 27 | 22 of 27 | 12% | 27% |
| Hinglish spelling variants | 5 of 6 | 5 of 6 | 16% | 16% |

The clean-up was designed against these same attack types, so this is a best case. A determined attacker could use disguises it does not handle.
