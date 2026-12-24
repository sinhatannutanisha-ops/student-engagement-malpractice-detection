import os
import glob
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
import matplotlib.pyplot as plt 
import seaborn as sns




# -------------------------------------------------
# LOAD ALL TEMPORAL DATASETS
# -------------------------------------------------

dataset_folder = "AI_Class/ml/dataset"
csv_files = glob.glob(os.path.join(dataset_folder, "temporal_dataset_*.csv"))

if len(csv_files) == 0:
    print("❌ No temporal datasets found.")
    exit()

dataframes = []

print("\nLoading datasets:")
for file in csv_files:
    print("  →", file)
    df = pd.read_csv(file)
    dataframes.append(df)

data = pd.concat(dataframes, ignore_index=True)

print("\nTotal raw samples:", len(data))

# -------------------------------------------------
# FORCE NUMERIC CONVERSION
# -------------------------------------------------

for col in data.columns:
    if col != "label":
        data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna()
data["label"] = data["label"].astype(int)

print("Total samples after cleaning:", len(data))

# -------------------------------------------------
# CHECK CLASS DISTRIBUTION
# -------------------------------------------------

print("\nClass distribution:")
print(data["label"].value_counts())

unique_classes = data["label"].nunique()

if unique_classes < 3:
    print("\n❌ ERROR: Not all 3 classes found in dataset.")
    exit()

# -------------------------------------------------
# FEATURE SELECTION
# -------------------------------------------------

X = data.drop("label", axis=1)
y = data["label"]

# -------------------------------------------------
# TRAIN TEST SPLIT
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------------------------
# CLASS WEIGHTING (Improve cheating recall)
# -------------------------------------------------

class_counts = y_train.value_counts().to_dict()
total_samples = len(y_train)

class_weights = {}

for cls in class_counts:
    class_weights[cls] = total_samples / (3 * class_counts[cls])

print("\nClass Weights:", class_weights)

sample_weights = y_train.map(class_weights)

# -------------------------------------------------
# MODEL
# -------------------------------------------------

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42
)

print("\n🚀 Training XGBoost model with class balancing...")
model.fit(X_train, y_train, sample_weight=sample_weights)

# -------------------------------------------------
# EVALUATION
# -------------------------------------------------

y_pred = model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))
accuracy=accuracy_score(y_test,y_pred)
print("\nAccuracy:",round(accuracy,4))

cm=confusion_matrix(y_test,y_pred)
labels=["Normal","Suspicious","Cheating"]
plt.figure(figsize=(6,5))
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
            xticklabels=labels,
            yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("docs/confusion_matrix_random_split.png")

# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------

importance = model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nTop Important Features:")
print(importance_df.head(10))

# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------

os.makedirs("AI_Class/ml/models", exist_ok=True)

model_path = "AI_Class/ml/models/temporal_cheating_model.pkl"
joblib.dump(model, model_path)

print(f"\n✅ Model saved at: {model_path}")
