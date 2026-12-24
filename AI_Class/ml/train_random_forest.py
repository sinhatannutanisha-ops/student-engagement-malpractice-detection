import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# ==============================
# LOAD ONLY FINAL LABEL FILES
# ==============================

DATASET_FOLDER = "AI_Class/ml/dataset/frame_level"

files = [
    os.path.join(DATASET_FOLDER, "label_0.csv"),
    os.path.join(DATASET_FOLDER, "label_1.csv"),
    os.path.join(DATASET_FOLDER, "label_2.csv")
]

df_list = []
for file in files:
    print("Loading:", file)
    df = pd.read_csv(file)
    df_list.append(df)

data = pd.concat(df_list, ignore_index=True)

print("Total samples:", len(data))
print("Class distribution:")
print(data["label"].value_counts())

# ==============================
# CLEAN DATA
# ==============================

data = data.dropna()

# ==============================
# NORMALIZE ANGLES
# ==============================

baseline_pitch = data["pitch"].mean()
print("Baseline pitch:", baseline_pitch)

data["pitch_dev"] = abs(data["pitch"] - baseline_pitch)
data["yaw_dev"] = abs(data["yaw"])
data["roll_dev"] = abs(data["roll"])

FEATURES = [
    "pitch_dev",
    "yaw_dev",
    "roll_dev",
    "movement",
    "mouth_activity"
]

X = data[FEATURES]
y = data["label"]

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# TRAIN MODEL (BALANCED)
# ==============================

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# ==============================
# EVALUATE
# ==============================

y_pred = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

# ==============================
# SAVE MODEL
# ==============================

# The saved model is about 700 MB, too large for GitHub, so .gitignore excludes it.
joblib.dump(model, "AI_Class/ml/models/random_forest_model.pkl")
print("\nModel saved as AI_Class/ml/models/random_forest_model.pkl")
