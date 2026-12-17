from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y_train = (train["label"] == "spam").astype(int)
y_test = (test["label"] == "spam").astype(int)

vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_train = vec.fit_transform(train["text"])

clf = CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=5, method="sigmoid")
clf.fit(X_train, y_train)

scores = clf.predict_proba(vec.transform(test["text"]))[:, 1]
print("Test PR-AUC:", round(average_precision_score(y_test, scores), 3))

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"vec": vec, "clf": clf}, ROOT / "models" / "scamshield.joblib")
print("Saved models/scamshield.joblib")