"""Telco churn: compare 3 models, then report honest test metrics and drivers.

Usage: python churn.py WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

df = pd.read_csv(sys.argv[1])
# TotalCharges is text, with blanks for brand-new customers
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df.pop("Churn") == "Yes").astype(int)
X = df.drop(columns="customerID")

num = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    "logistic": LogisticRegression(max_iter=2000),
    "forest": RandomForestClassifier(
        n_estimators=400, min_samples_leaf=5, random_state=42),
    "xgboost": XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
}

# Pick the model using the training data only
pipes, scores = {}, {}
for name, model in models.items():
    pipes[name] = Pipeline([("prep", prep), ("model", model)])
    s = cross_val_score(pipes[name], X_tr, y_tr, cv=cv, scoring="roc_auc")
    scores[name] = s.mean()
    print(f"{name:9s} CV AUC {s.mean():.3f} +/- {s.std():.3f}")

best = max(scores, key=scores.get)
pipe = pipes[best]

# Choose the threshold (max F1) on out-of-fold predictions, not the test set
oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
p, r, t = precision_recall_curve(y_tr, oof)
f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9)
threshold = t[np.argmax(f1)]

pipe.fit(X_tr, y_tr)
proba = pipe.predict_proba(X_te)[:, 1]
pred = (proba >= threshold).astype(int)

print(f"\nBest: {best}, threshold {threshold:.2f}")
print(f"Test AUC       {roc_auc_score(y_te, proba):.3f}")
print(f"Precision      {precision_score(y_te, pred):.3f}")
print(f"Recall         {recall_score(y_te, pred):.3f}")
print("Confusion matrix [[TN FP], [FN TP]]:")
print(confusion_matrix(y_te, pred))

imp = permutation_importance(
    pipe, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=42)
drivers = pd.Series(imp.importances_mean, index=X.columns)
print("\nTop churn drivers (drop in AUC when shuffled):")
print(drivers.sort_values(ascending=False).head(5).round(4))

# Save the model for the dashboard, pinned to the versions used here
import joblib
from importlib.metadata import version

joblib.dump((pipe, float(threshold)), "model.joblib")
packages = ["streamlit", "pandas", "numpy", "scikit-learn", "xgboost", "joblib"]
with open("requirements.txt", "w") as f:
    f.writelines(f"{p}=={version(p)}\n" for p in packages)
print("\nSaved model.joblib and requirements.txt")
