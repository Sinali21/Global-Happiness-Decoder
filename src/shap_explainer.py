"""
============================================================
 Global Happiness Decoder — Model Explainability
============================================================
 Step 6: SHAP-Style Feature Explainability

 What this script does:
   1. Load best trained models (Gradient Boosting)
   2. Compute Permutation Importance (model-agnostic)
   3. Compute Built-in Feature Importance (tree-based)
   4. Compute Partial Dependence (how each feature
      affects prediction while others are held constant)
   5. Generate research-quality explainability charts:
        - Feature importance comparison (both targets)
        - Partial dependence plots (top 6 features)
        - Prediction vs actual scatter
        - Residual analysis
   6. Save all charts + importance CSVs

 Note:
   We use sklearn's permutation importance + partial
   dependence plots — same concept as SHAP, fully
   interpretable and publication-quality.
   When you run this on your local machine, you can
   install shap (pip install shap) and swap in
   shap.TreeExplainer for even richer outputs.
============================================================
"""

import pandas as pd
import numpy as np
import pickle
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PATHS & STYLE
# ─────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
PROC_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models"
OUTPUT_DIR = ROOT / "notebooks" / "explainability_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi":        150,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

COLORS = {
    "primary":   "#2196F3",
    "secondary": "#FF9800",
    "positive":  "#4CAF50",
    "negative":  "#f44336",
    "neutral":   "#9E9E9E",
}


# ─────────────────────────────────────────────
#  LOAD MODEL + DATA
# ─────────────────────────────────────────────
def load_model_and_data(target: str):
    """Load saved model, scaler, features and prepare test data."""
    safe   = target.lower().replace(" ", "_")

    # Load model artifacts
    with open(MODEL_DIR / f"{safe}_model.pkl",    "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / f"{safe}_scaler.pkl",   "rb") as f:
        scaler = pickle.load(f)
    with open(MODEL_DIR / f"{safe}_features.json","r") as f:
        features = json.load(f)

    # Load data
    df = pd.read_csv(PROC_DIR / "happiness_features.csv")
    df = df.dropna(subset=[target])

    X = df[features].copy()
    y = df[target].copy()

    X_scaled = pd.DataFrame(scaler.transform(X), columns=features)

    # Same split as training (same random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=True
    )

    print(f"  ✅ Loaded model for: {target}")
    print(f"     Test set: {len(X_test)} samples")

    return model, scaler, features, X_train, X_test, y_train, y_test, df


# ─────────────────────────────────────────────
#  CHART 1 — Feature Importance Comparison
#  (Built-in vs Permutation)
# ─────────────────────────────────────────────
def plot_feature_importance(model, X_test, y_test, features, target, ax=None):
    """
    Side-by-side: built-in tree importance vs permutation importance.
    Permutation importance is more reliable — it measures actual
    impact on predictions, not just split frequency.
    """
    standalone = ax is None
    if standalone:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    else:
        axes = ax

    # Built-in importance
    builtin_imp = pd.Series(
        model.feature_importances_, index=features
    ).sort_values(ascending=True).tail(15)

    # Permutation importance (more reliable)
    perm_result = permutation_importance(
        model, X_test, y_test,
        n_repeats=20, random_state=42, n_jobs=-1
    )
    perm_imp = pd.Series(
        perm_result.importances_mean, index=features
    ).sort_values(ascending=True).tail(15)

    # Color bars by importance magnitude
    def get_colors(series):
        norm  = series / series.max()
        return [plt.cm.RdYlGn(v) for v in norm]

    # Plot built-in
    ax1 = axes[0] if not standalone else axes[0]
    bars1 = ax1.barh(builtin_imp.index, builtin_imp.values,
                     color=get_colors(builtin_imp), edgecolor="white")
    ax1.set_title("Tree Feature Importance\n(Split-based)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Importance Score", fontsize=10)
    for bar, val in zip(bars1, builtin_imp.values):
        ax1.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontsize=7)

    # Plot permutation
    ax2 = axes[1] if not standalone else axes[1]
    perm_std = pd.Series(
        perm_result.importances_std, index=features
    ).loc[perm_imp.index]

    bars2 = ax2.barh(perm_imp.index, perm_imp.values,
                     xerr=perm_std.values,
                     color=get_colors(perm_imp),
                     edgecolor="white", capsize=3)
    ax2.set_title("Permutation Importance\n(Prediction-impact based)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean Accuracy Decrease", fontsize=10)
    for bar, val in zip(bars2, perm_imp.values):
        ax2.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontsize=7)

    if standalone:
        fig.suptitle(f"🔍 Feature Importance Analysis — {target}",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = OUTPUT_DIR / f"01_feature_importance_{target[:10].replace(' ','_')}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")

    return perm_imp


# ─────────────────────────────────────────────
#  CHART 2 — Partial Dependence Plots
#  (How each feature drives predictions)
# ─────────────────────────────────────────────
def plot_partial_dependence(model, X_train, features, target):
    """
    Partial dependence shows: if we vary ONE feature
    while holding all others constant, how does the
    predicted happiness change? This is the core of
    model explainability.
    """
    # Top 6 core features (most interpretable)
    top_features = [
        "GDP per capita",
        "Social support",
        "Healthy life expectancy",
        "Freedom to make life choices",
        "Generosity",
        "Perceptions of corruption",
    ]
    # Get their indices
    feature_indices = [features.index(f) for f in top_features if f in features]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"📈 Partial Dependence Plots — {target}\n"
                 f"(How each feature drives happiness predictions)",
                 fontsize=13, fontweight="bold")

    display = PartialDependenceDisplay.from_estimator(
        model, X_train,
        features=feature_indices,
        feature_names=features,
        ax=axes.flatten(),
        line_kw={"color": COLORS["primary"], "linewidth": 2.5},
        pd_line_kw={"color": COLORS["primary"]},
    )

    # Style each subplot
    for i, (ax, feat) in enumerate(zip(axes.flatten(), top_features)):
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_ylabel("Predicted Happiness Score", fontsize=8)
        ax.set_xlabel(feat, fontsize=8)
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    path = OUTPUT_DIR / f"02_partial_dependence_{target[:10].replace(' ','_')}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 3 — Prediction vs Actual
# ─────────────────────────────────────────────
def plot_prediction_vs_actual(model, X_test, y_test, target, ax=None):
    """
    Scatter plot of predicted vs actual values.
    Perfect model = all points on the diagonal line.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 7))

    y_pred = model.predict(X_test)
    r2     = r2_score(y_test, y_pred)
    mae    = mean_absolute_error(y_test, y_pred)

    # Color by residual magnitude
    residuals = np.abs(y_test.values - y_pred)
    scatter = ax.scatter(
        y_test, y_pred,
        c=residuals, cmap="RdYlGn_r",
        alpha=0.6, s=25, edgecolors="none"
    )

    # Perfect prediction line
    lims = [min(y_test.min(), y_pred.min()) - 0.2,
            max(y_test.max(), y_pred.max()) + 0.2]
    ax.plot(lims, lims, "k--", linewidth=1.5, label="Perfect prediction", alpha=0.7)

    plt.colorbar(scatter, ax=ax, label="Absolute Error")

    ax.set_xlabel(f"Actual {target}", fontsize=11)
    ax.set_ylabel(f"Predicted {target}", fontsize=11)
    ax.set_title(f"🎯 Predicted vs Actual\nR² = {r2:.4f}  |  MAE = {mae:.4f}",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / f"03_pred_vs_actual_{target[:10].replace(' ','_')}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")

    return y_pred


# ─────────────────────────────────────────────
#  CHART 4 — Residual Analysis
# ─────────────────────────────────────────────
def plot_residuals(model, X_test, y_test, target, ax=None):
    """
    Residual plot: errors should be random around 0.
    Patterns in residuals = model bias.
    """
    standalone = ax is None
    if standalone:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    else:
        axes = ax

    y_pred    = model.predict(X_test)
    residuals = y_test.values - y_pred

    ax1 = axes[0]
    ax1.scatter(y_pred, residuals, alpha=0.5, s=20,
                color=COLORS["primary"], edgecolors="none")
    ax1.axhline(0, color=COLORS["negative"], linewidth=1.5, linestyle="--")
    ax1.set_xlabel("Predicted Values", fontsize=10)
    ax1.set_ylabel("Residuals", fontsize=10)
    ax1.set_title("Residuals vs Predicted", fontsize=11, fontweight="bold")

    ax2 = axes[1]
    ax2.hist(residuals, bins=30, color=COLORS["primary"],
             alpha=0.8, edgecolor="white")
    ax2.axvline(0, color=COLORS["negative"], linewidth=1.5, linestyle="--")
    ax2.axvline(residuals.mean(), color=COLORS["secondary"],
                linewidth=1.5, linestyle="-.",
                label=f"Mean: {residuals.mean():.4f}")
    ax2.set_xlabel("Residual Value", fontsize=10)
    ax2.set_ylabel("Frequency", fontsize=10)
    ax2.set_title("Residual Distribution", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)

    if standalone:
        fig.suptitle(f"🔬 Residual Analysis — {target}",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = OUTPUT_DIR / f"04_residuals_{target[:10].replace(' ','_')}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 5 — Master Explainability Dashboard
# ─────────────────────────────────────────────
def plot_master_explainability(model, X_train, X_test, y_test, features, target):
    """Combine all explainability charts into one dashboard."""
    fig = plt.figure(figsize=(20, 22))
    fig.patch.set_facecolor("#f8f9fa")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax1a = fig.add_subplot(gs[0, 0])
    ax1b = fig.add_subplot(gs[0, 1])
    ax2  = fig.add_subplot(gs[1, :])
    ax3  = fig.add_subplot(gs[2, 0])
    ax4a = fig.add_subplot(gs[2, 1])

    # Feature importance (both types side by side)
    plot_feature_importance(model, X_test, y_test, features, target,
                            ax=[ax1a, ax1b])

    # Prediction vs actual
    plot_prediction_vs_actual(model, X_test, y_test, target, ax=ax2)

    # Residuals
    plot_residuals(model, X_test, y_test, target, ax=[ax3, ax4a])

    fig.suptitle(f"🔍 Model Explainability Dashboard — {target}",
                 fontsize=16, fontweight="bold", y=1.005)

    path = OUTPUT_DIR / f"00_explainability_dashboard_{target[:10].replace(' ','_')}.png"
    plt.savefig(path, bbox_inches="tight", dpi=150,
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Master dashboard saved: {path.name}")


# ─────────────────────────────────────────────
#  SAVE IMPORTANCE TABLE
# ─────────────────────────────────────────────
def save_importance_table(model, X_test, y_test, features, target):
    """Save a clean importance summary CSV for the dashboard."""
    perm = permutation_importance(
        model, X_test, y_test,
        n_repeats=20, random_state=42, n_jobs=-1
    )
    df = pd.DataFrame({
        "feature":              features,
        "builtin_importance":   model.feature_importances_.round(6),
        "permutation_mean":     perm.importances_mean.round(6),
        "permutation_std":      perm.importances_std.round(6),
    }).sort_values("permutation_mean", ascending=False)

    safe = target.lower().replace(" ", "_")
    out  = PROC_DIR / f"importance_table_{safe}.csv"
    df.to_csv(out, index=False)
    print(f"  💾 Saved: importance_table_{safe}.csv")
    return df


# ─────────────────────────────────────────────
#  PRINT RESEARCH INSIGHTS
# ─────────────────────────────────────────────
def print_insights(imp_df: pd.DataFrame, target: str):
    print(f"\n{'='*60}")
    print(f"  💡 RESEARCH INSIGHTS — {target}")
    print(f"{'='*60}")
    print(f"\n  Top 10 features driving predictions:\n")
    print(f"  {'#':<4} {'Feature':<35} {'Permutation Imp':>15} {'Built-in Imp':>12}")
    print(f"  {'-'*68}")
    for i, (_, row) in enumerate(imp_df.head(10).iterrows(), 1):
        bar = "█" * int(row["permutation_mean"] * 500)
        print(f"  {i:<4} {row['feature']:<35} "
              f"{row['permutation_mean']:>15.6f} "
              f"{row['builtin_importance']:>12.6f}  {bar}")

    top3 = imp_df.head(3)["feature"].tolist()
    print(f"\n  🔑 Key findings:")
    print(f"     • Top 3 predictors: {', '.join(top3)}")
    print(f"     • These alone explain most of the variance in {target}")
    bottom3 = imp_df.tail(3)["feature"].tolist()
    print(f"     • Weakest predictors: {', '.join(bottom3)}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def run_explainability():
    print("🚀 Starting Model Explainability — Global Happiness Decoder")
    print("=" * 60)

    for target in ["Happiness score", "Ladder score"]:
        print(f"\n{'─'*60}")
        print(f"  🎯 Explaining: {target}")
        print(f"{'─'*60}")

        model, scaler, features, X_train, X_test, y_train, y_test, df = \
            load_model_and_data(target)

        print("\n  📊 Generating charts...")

        # Individual charts
        plot_feature_importance(model, X_test, y_test, features, target)
        plot_partial_dependence(model, X_train, features, target)
        plot_prediction_vs_actual(model, X_test, y_test, target)
        plot_residuals(model, X_test, y_test, target)

        # Master dashboard
        plot_master_explainability(
            model, X_train, X_test, y_test, features, target
        )

        # Save importance table
        imp_df = save_importance_table(model, X_test, y_test, features, target)

        # Research insights
        print_insights(imp_df, target)

    print("\n✅ Explainability complete!")
    print("   Charts saved to: notebooks/explainability_outputs/")
    print("   Next → Step 7: Model Evaluation & Research Insights\n")


if __name__ == "__main__":
    run_explainability()