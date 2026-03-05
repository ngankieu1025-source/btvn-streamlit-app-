# ================== IMPORT ==================
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

TARGET = "Academic_Status"

# ================== LOAD DATA ==================
train_df = pd.read_csv("train.csv")

print("Train shape:", train_df.shape)

# ================== IDENTIFY COLUMNS ==================
cat_cols = train_df.select_dtypes(include="object").columns.tolist()
num_cols = train_df.select_dtypes(exclude="object").columns.tolist()

if TARGET in cat_cols:
    cat_cols.remove(TARGET)
if TARGET in num_cols:
    num_cols.remove(TARGET)

# ================== HANDLE MISSING ==================
for col in cat_cols:
    train_df[col] = train_df[col].fillna("Unknown")

for col in num_cols:
    train_df[col] = train_df[col].fillna(train_df[col].median())

# ================== FEATURE ENGINEERING ==================
att_cols = [c for c in train_df.columns if "Att" in c or "Attendance" in c]
score_cols = [c for c in train_df.columns if "Score" in c or "Grade" in c or "Mark" in c]

# Attendance features
if len(att_cols) > 0:
    train_df["Att_mean"] = train_df[att_cols].mean(axis=1)
    train_df["Att_std"] = train_df[att_cols].std(axis=1).fillna(0)
    train_df["Att_below_70"] = (train_df[att_cols] < 70).sum(axis=1)

# Score features
if len(score_cols) > 0:
    train_df["Score_mean"] = train_df[score_cols].mean(axis=1)
    train_df["Score_std"] = train_df[score_cols].std(axis=1).fillna(0)
    train_df["Fail_count"] = (train_df[score_cols] < 5.0).sum(axis=1)
    train_df["Good_count"] = (train_df[score_cols] >= 8.0).sum(axis=1)

# Interaction
if len(att_cols) > 0 and len(score_cols) > 0:
    train_df["Performance_Index"] = train_df["Score_mean"] * train_df["Att_mean"] / 100
    train_df["Dropout_Risk"] = train_df["Fail_count"] + train_df["Att_below_70"]

# ================== LABEL ENCODING ==================
label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    label_encoders[col] = le

# ================== SPLIT ==================
X = train_df.drop(columns=[TARGET])
y = train_df[TARGET]

print("Final training shape:", X.shape)

# ================== TRAIN MODELS ==================
lgb = LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=8,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

xgb = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=8,
    random_state=42,
    n_jobs=-1,
    tree_method='hist',
    eval_metric='mlogloss'
)

lgb.fit(X, y)
xgb.fit(X, y)

# ================== ENSEMBLE SETTINGS ==================
best_weight = 0.6
best_threshold = [0.33, 0.33]

# ================== SAVE EVERYTHING ==================
model_bundle = {
    "lgb_model": lgb,
    "xgb_model": xgb,
    "weight": best_weight,
    "threshold": best_threshold,
    "features": X.columns.tolist(),
    "label_encoders": label_encoders
}

with open("academic_warning_model.pkl", "wb") as f:
    pickle.dump(model_bundle, f)

print("✅ Model saved as academic_warning_model.pkl")