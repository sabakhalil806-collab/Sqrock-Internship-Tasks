"""
Student Performance Predictor
Run: python student_performance_predictor.py
Needs: pip install pandas numpy scikit-learn matplotlib seaborn

To use a real Kaggle dataset instead of synthetic data, set CSV_PATH
to your file and rename the columns to match (see load_data()).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # saves plots to files; remove if you want pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CSV_PATH = None  # e.g. "StudentPerformanceFactors.csv"
RANDOM_STATE = 42


# ---------- 1. DATA COLLECTION ----------
def make_synthetic(n=1000):
    rng = np.random.default_rng(RANDOM_STATE)
    study = rng.uniform(0, 10, n).round(1)
    attendance = rng.uniform(50, 100, n).round(1)
    previous = np.clip(rng.normal(65, 15, n), 0, 100).round(1)
    assignment = np.clip(rng.normal(70, 12, n), 0, 100).round(1)
    gender = rng.choice(["Male", "Female"], n)
    parent_edu = rng.choice(["High School", "Bachelor", "Master"], n,
                            p=[0.4, 0.4, 0.2])
    edu_bonus = pd.Series(parent_edu).map(
        {"High School": 0, "Bachelor": 2, "Master": 4}).values
    final = (0.25 * previous + 0.20 * assignment + 2.5 * study
             + 0.15 * attendance + edu_bonus + rng.normal(0, 4, n))
    final = np.clip(final, 0, 100).round(1)
    df = pd.DataFrame({
        "Study Hours": study, "Attendance": attendance,
        "Previous Score": previous, "Assignments Score": assignment,
        "Gender": gender, "Parent Education": parent_edu,
        "Final Marks": final,
    })
    # add some missing values to practice cleaning
    for col in ["Study Hours", "Attendance", "Parent Education"]:
        df.loc[rng.choice(n, 20, replace=False), col] = np.nan
    return df


def load_data():
    if CSV_PATH:
        return pd.read_csv(CSV_PATH)
    return make_synthetic()


# ---------- 2. PREPROCESSING ----------
def preprocess(df):
    df = df.copy()
    num_cols = df.select_dtypes(include="number").columns
    cat_cols = df.select_dtypes(exclude="number").columns
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode()[0])
    df = pd.get_dummies(df, columns=list(cat_cols), drop_first=True)
    return df


# ---------- 3. EDA ----------
def run_eda(df):
    print("\n--- Dataset info ---")
    print(df.describe().round(2))

    plt.figure(figsize=(6, 4))
    sns.histplot(df["Final Marks"], bins=25, kde=True)
    plt.title("Distribution of Final Marks")
    plt.savefig("eda_distribution.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="Study Hours", y="Final Marks", alpha=0.5)
    sns.regplot(data=df, x="Study Hours", y="Final Marks",
                scatter=False, color="red")
    plt.title("Study Hours vs Final Marks")
    plt.savefig("eda_study_vs_marks.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="Attendance", y="Final Marks", alpha=0.5)
    sns.regplot(data=df, x="Attendance", y="Final Marks",
                scatter=False, color="red")
    plt.title("Attendance vs Final Marks")
    plt.savefig("eda_attendance_vs_marks.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",
                cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig("eda_correlation.png", dpi=120, bbox_inches="tight")
    plt.close()

    print("\nCorrelation with Final Marks:")
    print(df.corr(numeric_only=True)["Final Marks"]
          .sort_values(ascending=False).round(3))


# ---------- 4-6. MODELS, TRAINING, EVALUATION ----------
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s} MAE={mae:6.2f}  MSE={mse:7.2f}  R2={r2:6.3f}")
    return {"Model": name, "MAE": mae, "MSE": mse, "R2": r2}


def main():
    raw = load_data()
    print("Missing values before cleaning:\n", raw.isna().sum())
    df = preprocess(raw)
    run_eda(df)

    X = df.drop(columns="Final Marks")
    y = df["Final Marks"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    # Scaling (needed for Linear Regression; trees don't need it)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (DecisionTreeRegressor(max_depth=6,
                                                random_state=RANDOM_STATE), False),
        "Random Forest": (RandomForestRegressor(n_estimators=200,
                                                random_state=RANDOM_STATE), False),
    }

    print("\n--- Evaluation on unseen test data ---")
    results, preds = [], {}
    for name, (model, scaled) in models.items():
        Xtr, Xte = (X_train_s, X_test_s) if scaled else (X_train, X_test)
        model.fit(Xtr, y_train)
        preds[name] = model.predict(Xte)
        results.append(evaluate(name, y_test, preds[name]))

    pd.DataFrame(results).round(3).to_csv("model_comparison.csv", index=False)

    # Predicted vs actual
    best = max(results, key=lambda r: r["R2"])["Model"]
    print(f"\nBest model: {best}")
    comp = pd.DataFrame({"Actual": y_test.values,
                         "Predicted": preds[best].round(1)}).head(10)
    print(comp)

    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, preds[best], alpha=0.5)
    lim = [y_test.min(), y_test.max()]
    plt.plot(lim, lim, "r--")
    plt.xlabel("Actual Marks")
    plt.ylabel("Predicted Marks")
    plt.title(f"Predicted vs Actual ({best})")
    plt.savefig("predicted_vs_actual.png", dpi=120, bbox_inches="tight")
    plt.close()

    # Feature importance (Random Forest)
    rf = models["Random Forest"][0]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    imp.plot(kind="barh", figsize=(6, 4), title="Feature Importance")
    plt.savefig("feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()

    # Flag students needing support (predicted < 50)
    at_risk = (preds[best] < 50).sum()
    print(f"\nStudents in test set predicted below 50 marks: {at_risk}")
    print("Plots and model_comparison.csv saved in the current folder.")


if __name__ == "__main__":
    main()
