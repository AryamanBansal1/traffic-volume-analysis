"""
05_models.py (MASTER)

Predict daily total traffic using calendar/time features.
Includes models from the original GDOT project lineup:
    1) OLS Linear Regression
    2) Poisson GLM Regression
    3) Random Forest Regressor
    4) XGBoost Regressor

Input:
    clean_hourly.csv  (DD/MM/YY format)

Outputs:
    model_results.txt
    model_figures/
        ols_actual_vs_pred.png
        poisson_actual_vs_pred.png
        rf_actual_vs_pred.png
        rf_feature_importance.png
        xgb_actual_vs_pred.png
        xgb_feature_importance.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor

import statsmodels.api as sm
from statsmodels.formula.api import ols

# XGBoost is optional if not installed
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


# --------------------------
# Setup paths
# --------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "clean_hourly.csv"
FIG_DIR = BASE_DIR / "model_figures"
FIG_DIR.mkdir(exist_ok=True)
RESULTS_PATH = BASE_DIR / "model_results.txt"


# --------------------------
# Helpers
# --------------------------
def make_daily_dataset(df):
    """
    Aggregate hourly -> daily totals and create features.
    """
    daily = df.groupby("Date")["Count"].sum().reset_index()
    daily["DOWNum"] = daily["Date"].dt.dayofweek          # 0=Mon ... 6=Sun
    daily["Weekend"] = daily["DOWNum"].isin([5, 6]).astype(int)
    daily["DayOfMonth"] = daily["Date"].dt.day
    daily["Month"] = daily["Date"].dt.month
    daily = daily.sort_values("Date").reset_index(drop=True)
    daily["TrendIndex"] = np.arange(len(daily))          # simple time trend
    return daily


def eval_metrics(y_true, y_pred):
    """
    Return RMSE, MAE, R2.
    """
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def save_actual_vs_pred_plot(y_test, y_pred, title, out_path):
    """
    Scatter plot of Actual vs Predicted.
    """
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.8)
    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel("Actual Daily Volume")
    plt.ylabel("Predicted Daily Volume")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_feature_importance(importances, features, title, out_path):
    """
    Horizontal bar plot of feature importances.
    """
    imp = pd.Series(importances, index=features).sort_values()
    plt.figure(figsize=(7, 4))
    plt.barh(imp.index, imp.values)
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# --------------------------
# Main
# --------------------------
def main():
    print("\n============================")
    print(" RUNNING MASTER MODEL STEP 5")
    print("============================")

    # ---- Load cleaned hourly data ----
    df = pd.read_csv(DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)

    daily = make_daily_dataset(df)

    print("Daily rows:", len(daily))
    print("Date range:", daily["Date"].min(), "to", daily["Date"].max())

    # ---- Features/Target ----
    features = ["DOWNum", "Weekend", "DayOfMonth", "Month", "TrendIndex"]
    X = daily[features]
    y = daily["Count"]

    # consistent split for all models
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    results = []  # store (model, rmse, mae, r2)

    # =========================================================
    # 1) OLS Linear Regression
    # =========================================================
    print("\n[1/4] Fitting OLS...")

    X_train_sm = sm.add_constant(X_train)
    X_test_sm = sm.add_constant(X_test)

    ols_model = sm.OLS(y_train, X_train_sm).fit()
    ols_pred = ols_model.predict(X_test_sm)

    ols_rmse, ols_mae, ols_r2 = eval_metrics(y_test, ols_pred)
    results.append(("OLS Linear Regression", ols_rmse, ols_mae, ols_r2))

    save_actual_vs_pred_plot(
        y_test, ols_pred,
        "OLS: Actual vs Predicted (Test)",
        FIG_DIR / "ols_actual_vs_pred.png"
    )

    # =========================================================
    # 2) Poisson GLM
    # =========================================================
    print("\n[2/4] Fitting Poisson GLM...")

    pois_model = sm.GLM(
        y_train, X_train_sm, family=sm.families.Poisson()
    ).fit()

    pois_pred = pois_model.predict(X_test_sm)
    pois_rmse, pois_mae, pois_r2 = eval_metrics(y_test, pois_pred)
    results.append(("Poisson GLM", pois_rmse, pois_mae, pois_r2))

    save_actual_vs_pred_plot(
        y_test, pois_pred,
        "Poisson GLM: Actual vs Predicted (Test)",
        FIG_DIR / "poisson_actual_vs_pred.png"
    )

    # =========================================================
    # 3) Random Forest
    # =========================================================
    print("\n[3/4] Fitting Random Forest...")

    rf = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        min_samples_leaf=2
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    rf_rmse, rf_mae, rf_r2 = eval_metrics(y_test, rf_pred)
    results.append(("Random Forest", rf_rmse, rf_mae, rf_r2))

    save_actual_vs_pred_plot(
        y_test, rf_pred,
        "Random Forest: Actual vs Predicted (Test)",
        FIG_DIR / "rf_actual_vs_pred.png"
    )
    save_feature_importance(
        rf.feature_importances_, features,
        "Random Forest Feature Importance",
        FIG_DIR / "rf_feature_importance.png"
    )

    # =========================================================
    # 4) XGBoost
    # =========================================================
    if XGBOOST_AVAILABLE:
        print("\n[4/4] Fitting XGBoost...")

        xgb = XGBRegressor(
            n_estimators=800,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42
        )
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)

        xgb_rmse, xgb_mae, xgb_r2 = eval_metrics(y_test, xgb_pred)
        results.append(("XGBoost", xgb_rmse, xgb_mae, xgb_r2))

        save_actual_vs_pred_plot(
            y_test, xgb_pred,
            "XGBoost: Actual vs Predicted (Test)",
            FIG_DIR / "xgb_actual_vs_pred.png"
        )
        save_feature_importance(
            xgb.feature_importances_, features,
            "XGBoost Feature Importance",
            FIG_DIR / "xgb_feature_importance.png"
        )
    else:
        print("\n[4/4] XGBoost not installed. Skipping.")
        print("Install with: pip install xgboost")
        results.append(("XGBoost (not run)", np.nan, np.nan, np.nan))

    # =========================================================
    # Save master results
    # =========================================================
    res_df = pd.DataFrame(results, columns=["Model", "RMSE", "MAE", "R2"])
    res_df_sorted = res_df.sort_values("RMSE")

    with open(RESULTS_PATH, "w") as f:
        f.write("Predictive Modeling Results (Master)\n")
        f.write("=====================================\n\n")
        f.write("Features used:\n")
        f.write(", ".join(features) + "\n\n")
        f.write("Model Comparison (lower RMSE is better)\n")
        f.write("--------------------------------------\n")
        f.write(res_df_sorted.to_string(index=False))
        f.write("\n\n")

        f.write("OLS Summary\n")
        f.write("-----------\n")
        f.write(str(ols_model.summary()))
        f.write("\n\n")

        f.write("Poisson GLM Summary\n")
        f.write("-------------------\n")
        f.write(str(pois_model.summary()))
        f.write("\n")

    print("\n============================")
    print(" MODELING COMPLETE")
    print("============================")
    print("Saved results ->", RESULTS_PATH)
    print("Saved figures ->", FIG_DIR)
    print("\nTop of comparison table:")
    print(res_df_sorted.head())


if __name__ == "__main__":
    main()