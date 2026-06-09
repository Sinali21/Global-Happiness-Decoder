"""
============================================================
 Global Happiness Decoder — Model Training
============================================================
 Step 5: Model Building (Dual Target)

 What this script does:
   1. Load the feature-engineered dataset
   2. Define feature sets & dual targets
   3. Train 4 models per target:
        - Linear Regression    (baseline, interpretable)
        - Ridge Regression     (regularized linear)
        - Random Forest        (ensemble, handles non-linearity)
        - Gradient Boosting    (best performer)
   4. Cross-validate all models (5-fold)
   5. Evaluate on held-out test set
   6. Save best models to models/
   7. Save evaluation results to data/processed/

 Targets:
   - Happiness score  (2015–2023 combined)
   - Ladder score     (2024 specific)
============================================================
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
PROC_DIR  = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
#  FEATURE SETS
# ─────────────────────────────────────────────

# Core original features (always available)
CORE_FEATURES = [
    "GDP per capita",
    "Social support",
    "Healthy life expectancy",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
]

# Engineered features (from feature_engineering.py)
ENGINEERED_FEATURES = [
    "wealth_health_index",
    "social_freedom_index",
    "corruption_inv",
    "year_normalized",
    "log_gdp",
    "wellbeing_index",
    "freedom_corruption_gap",
    "gdp_social_ratio",
    "regional_happiness_gap",
    "regional_gdp_gap",
    "global_happiness_gap",
    "regional_rank",
    "is_improving",
    "is_top_quartile",
    "is_high_gdp",
    "is_covid_year",
    "is_western",
    "happiness_momentum",
    "gdp_growth_yoy",
    "rank_trend_3yr",
    "region_encoded",
]

# Full feature set for modeling
# Note: we exclude lag features to avoid data leakage in production
ALL_FEATURES = CORE_FEATURES + ENGINEERED_FEATURES

# Targets
TARGET_1 = "Happiness score"
TARGET_2 = "Ladder score"


# ─────────────────────────────────────────────
#  LOAD & PREPARE DATA
# ─────────────────────────────────────────────
def load_and_prepare(target: str):
    """
    Load feature dataset, select relevant columns,
    split into train/test sets.

    Returns X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = pd.read_csv(PROC_DIR / "happiness_features.csv")

    # Drop rows where target is missing
    df = df.dropna(subset=[target])

    X = df[ALL_FEATURES].copy()
    y = df[target].copy()

    # Scale features (important for linear models)
    scaler  = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=ALL_FEATURES
    )

    # 80/20 train-test split, shuffle with fixed seed for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    print(f"  Dataset size  : {len(df)} rows")
    print(f"  Train set     : {len(X_train)} rows")
    print(f"  Test set      : {len(X_test)} rows")
    print(f"  Features used : {len(ALL_FEATURES)}")

    return X_train, X_test, y_train, y_test, scaler, ALL_FEATURES


# ─────────────────────────────────────────────
#  DEFINE MODELS
# ─────────────────────────────────────────────
def get_models() -> dict:
    """
    Return all 4 models with tuned hyperparameters.
    These are chosen to balance accuracy vs interpretability.
    """
    return {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(
            alpha=1.0,          # regularization strength
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,   # number of trees
            max_depth=8,        # prevent overfitting
            min_samples_leaf=4, # smooth predictions
            random_state=42,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300,   # boosting rounds
            learning_rate=0.05, # slow learning = better generalization
            max_depth=4,        # shallow trees for boosting
            min_samples_leaf=4,
            subsample=0.8,      # stochastic boosting
            random_state=42,
        ),
    }


# ─────────────────────────────────────────────
#  TRAIN & EVALUATE
# ─────────────────────────────────────────────
def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """
    Train model, run 5-fold cross-validation, evaluate on test set.
    Returns a dict of metrics.
    """
    # Cross-validation on training set
    kf     = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2  = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")
    cv_mae = cross_val_score(model, X_train, y_train, cv=kf,
                             scoring="neg_mean_absolute_error")

    # Train on full training set
    model.fit(X_train, y_train)

    # Test set predictions
    y_pred = model.predict(X_test)

    # Metrics
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results = {
        "model_name":   model_name,
        "cv_r2_mean":   round(cv_r2.mean(),   4),
        "cv_r2_std":    round(cv_r2.std(),    4),
        "cv_mae_mean":  round(-cv_mae.mean(), 4),
        "test_r2":      round(r2,   4),
        "test_mae":     round(mae,  4),
        "test_rmse":    round(rmse, 4),
    }

    # Feature importance (for tree models)
    if hasattr(model, "feature_importances_"):
        results["feature_importances"] = dict(
            zip(X_train.columns,
                model.feature_importances_.round(6).tolist())
        )
    elif hasattr(model, "coef_"):
        results["feature_importances"] = dict(
            zip(X_train.columns,
                np.abs(model.coef_).round(6).tolist())
        )

    return results, model


def train_all_models(target: str, label: str):
    """
    Train all 4 models for a given target variable.
    Returns best model, scaler, all results.
    """
    print(f"\n{'='*60}")
    print(f"  🎯 TARGET: {target}  ({label})")
    print(f"{'='*60}")

    X_train, X_test, y_train, y_test, scaler, features = load_and_prepare(target)

    models  = get_models()
    results = []
    trained = {}

    for name, model in models.items():
        print(f"\n  🔧 Training: {name}...")
        res, fitted = evaluate_model(
            model, X_train, X_test, y_train, y_test, name
        )
        results.append(res)
        trained[name] = fitted

        print(f"     CV  R²  : {res['cv_r2_mean']:.4f} ± {res['cv_r2_std']:.4f}")
        print(f"     Test R² : {res['test_r2']:.4f}")
        print(f"     Test MAE: {res['test_mae']:.4f}")
        print(f"     Test RMSE:{res['test_rmse']:.4f}")

    # Pick best model by test R²
    best_result = max(results, key=lambda x: x["test_r2"])
    best_name   = best_result["model_name"]
    best_model  = trained[best_name]

    print(f"\n  🏆 Best model: {best_name}")
    print(f"     Test R² = {best_result['test_r2']:.4f}")

    return best_model, scaler, results, features, X_test, y_test


# ─────────────────────────────────────────────
#  SAVE MODELS & RESULTS
# ─────────────────────────────────────────────
def save_model(model, scaler, features, target_name: str):
    """Save model, scaler, and feature list as pickle files."""
    safe_name = target_name.lower().replace(" ", "_")

    # Save model
    model_path = MODEL_DIR / f"{safe_name}_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # Save scaler
    scaler_path = MODEL_DIR / f"{safe_name}_scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    # Save feature list
    features_path = MODEL_DIR / f"{safe_name}_features.json"
    with open(features_path, "w") as f:
        json.dump(features, f, indent=2)

    print(f"\n  💾 Saved: {model_path.name}")
    print(f"  💾 Saved: {scaler_path.name}")
    print(f"  💾 Saved: {features_path.name}")


def save_results(all_results: dict):
    """Save all model evaluation results to CSV."""
    rows = []
    for target, results in all_results.items():
        for res in results:
            row = {"target": target}
            row.update({k: v for k, v in res.items()
                        if k != "feature_importances"})
            rows.append(row)

    df = pd.DataFrame(rows)
    out = PROC_DIR / "model_evaluation_results.csv"
    df.to_csv(out, index=False)
    print(f"\n  💾 Saved: model_evaluation_results.csv")
    return df


def save_feature_importance(results_list: list, target_name: str):
    """Save top feature importances to CSV."""
    for res in results_list:
        if res.get("feature_importances") and res["model_name"] in [
            "Gradient Boosting", "Random Forest"
        ]:
            fi = pd.Series(res["feature_importances"]).sort_values(ascending=False)
            safe = target_name.lower().replace(" ", "_")
            out  = PROC_DIR / f"feature_importance_{safe}_{res['model_name'].lower().replace(' ', '_')}.csv"
            fi.to_csv(out, header=["importance"])
            print(f"  💾 Saved: {out.name}")
            break


# ─────────────────────────────────────────────
#  FINAL REPORT
# ─────────────────────────────────────────────
def print_final_report(eval_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("  📊 FINAL MODEL EVALUATION REPORT")
    print("=" * 60)

    for target in eval_df["target"].unique():
        print(f"\n  Target: {target}")
        print(f"  {'Model':<25} {'CV R²':>8} {'Test R²':>8} {'MAE':>8} {'RMSE':>8}")
        print(f"  {'-'*60}")
        sub = eval_df[eval_df["target"] == target].sort_values(
            "test_r2", ascending=False
        )
        for _, row in sub.iterrows():
            flag = " 🏆" if row["test_r2"] == sub["test_r2"].max() else ""
            print(
                f"  {row['model_name']:<25}"
                f" {row['cv_r2_mean']:>8.4f}"
                f" {row['test_r2']:>8.4f}"
                f" {row['test_mae']:>8.4f}"
                f" {row['test_rmse']:>8.4f}{flag}"
            )

    print("\n" + "=" * 60)
    print("  Models saved to: models/")
    print("  Results saved to: data/processed/model_evaluation_results.csv")
    print("=" * 60)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def run_training():
    print("🚀 Starting Model Training — Global Happiness Decoder")
    print("=" * 60)

    all_results = {}

    # ── Target 1: Happiness Score ──
    best_model_1, scaler_1, results_1, features_1, _, _ = train_all_models(
        target=TARGET_1, label="2015–2024 Combined"
    )
    save_model(best_model_1, scaler_1, features_1, TARGET_1)
    save_feature_importance(results_1, TARGET_1)
    all_results[TARGET_1] = results_1

    # ── Target 2: Ladder Score ──
    best_model_2, scaler_2, results_2, features_2, _, _ = train_all_models(
        target=TARGET_2, label="Subjective Wellbeing"
    )
    save_model(best_model_2, scaler_2, features_2, TARGET_2)
    save_feature_importance(results_2, TARGET_2)
    all_results[TARGET_2] = results_2

    # ── Save all results ──
    eval_df = save_results(all_results)
    print_final_report(eval_df)

    print("\n✅ Model training complete!")
    print("   Next → Step 6: SHAP Explainability (src/shap_explainer.py)\n")

    return best_model_1, best_model_2


if __name__ == "__main__":
    model1, model2 = run_training()