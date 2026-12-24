"""Stricter test: train on the first part of each recording and test on the last 20%.

Neighbouring video frames are nearly identical, so a random split puts look-alike frames
in both training and test data and overstates accuracy. This split avoids that.
Run from the project root: python -m AI_Class.ml.evaluate_by_time
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

LABELS = ["Normal", "Suspicious", "Cheating"]


def load() -> pd.DataFrame:
    parts = []
    for path in sorted((Path(__file__).parent / "dataset").glob("temporal_dataset_*.csv")):
        part = pd.read_csv(path)
        part["position"] = np.arange(len(part)) / max(len(part), 1)
        parts.append(part)
    data = pd.concat(parts, ignore_index=True).dropna()
    features = [c for c in data.columns if c not in ("label", "position")]
    return data.drop_duplicates(features + ["label"])


def main() -> None:
    data = load()
    features = [c for c in data.columns if c not in ("label", "position")]
    # The 2% gap keeps neighbouring frames out of the training data.
    train, test = data[data["position"] < 0.78], data[data["position"] >= 0.80]
    weights = len(train) / (3 * train["label"].value_counts())
    model = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        objective="multi:softprob", num_class=3, tree_method="hist", random_state=42)
    model.fit(train[features], train["label"], sample_weight=train["label"].map(weights))
    predicted = model.predict(test[features])
    print(f"Train rows: {len(train)}  Test rows: {len(test)}")
    print(f"Accuracy: {accuracy_score(test['label'], predicted):.4f}\n")
    print(confusion_matrix(test["label"], predicted, labels=[0, 1, 2]), "\n")
    print(classification_report(test["label"], predicted, target_names=LABELS, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
