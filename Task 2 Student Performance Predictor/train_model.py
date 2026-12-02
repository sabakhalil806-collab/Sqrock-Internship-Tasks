"""
train_model.py - trains a generalizable model and saves it for the app.
Run:  python train_model.py
Needs student_performance_predictor.py in the same folder (uses its load_data).
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from student_performance_predictor import load_data

SEED = 42
TARGET = "Final Marks"
NUM = ["Study Hours", "Attendance", "Previous Score", "Assignments Score"]
CAT = ["Gender", "Parent Education"]

df = load_data()
X, y = df[NUM + CAT], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED)

# One pipeline = imputing + encoding + model, so new data is handled
# exactly like training data (this prevents data leakage).
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), NUM),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]), CAT),
])
pipe = Pipeline([("pre", pre),
                 ("model", RandomForestRegressor(random_state=SEED))])

# 1) Hyperparameter tuning with cross-validation (limits overfitting)
grid = GridSearchCV(
    pipe,
    param_grid={
        "model__n_estimators": [100, 300],
        "model__max_depth": [3, 4, 5, 6],
        "model__min_samples_leaf": [5, 10, 20],
    },
    cv=KFold(5, shuffle=True, random_state=SEED),
    scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("Best params:", grid.best_params_)

# 2) Generalization checks
cv_scores = cross_val_score(best, X_train, y_train, cv=5, scoring="r2")
train_r2 = r2_score(y_train, best.predict(X_train))
pred = best.predict(X_test)
test_r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)

print(f"\nCV R2 (5-fold): {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
print(f"Train R2: {train_r2:.3f} | Test R2: {test_r2:.3f} "
      f"| Gap: {train_r2 - test_r2:.3f}")
print(f"Test MAE: {mae:.2f} | MSE: {mse:.2f}")
if train_r2 - test_r2 > 0.15:  # Random Forests naturally score higher on train data
    print("WARNING: large train/test gap -> overfitting. Reduce max_depth.")
else:
    print("Gap is small -> the model generalizes well.")

# 3) Learning curve (does more data help? is it over/underfitting?)
sizes, tr, va = learning_curve(best, X_train, y_train, cv=5, scoring="r2",
                               train_sizes=np.linspace(0.2, 1.0, 5),
                               random_state=SEED)
plt.figure(figsize=(6, 4))
plt.plot(sizes, tr.mean(1), "o-", label="Training R2", color="#344638")
plt.plot(sizes, va.mean(1), "o-", label="Validation R2", color="#849B7B")
plt.xlabel("Training samples")
plt.ylabel("R2")
plt.title("Learning Curve")
plt.legend()
plt.savefig("learning_curve.png", dpi=120, bbox_inches="tight")
plt.close()

# 4) Save model + metrics for the app
joblib.dump({"model": best,
             "metrics": {"MAE": mae, "MSE": mse, "R2": test_r2,
                         "CV_R2": cv_scores.mean()},
             "features": NUM + CAT}, "student_model.joblib")

# Retrain on ALL data for the final saved model? Optional:
# best.fit(X, y); joblib.dump(...)
print("\nSaved student_model.joblib and learning_curve.png")
