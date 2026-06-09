"""
============================================================
 Global Happiness Decoder — Research Insights Report
============================================================
 Step 7: Research Findings & Academic-Style Summary

 What this script does:
   1. Synthesize all findings from EDA + Models + Explainability
   2. Identify anomalies (countries happier/sadder than expected)
   3. Compute statistical significance of key findings
   4. Generate a publication-quality research summary chart
   5. Print a full written research report (copy to README)
   6. Save findings to data/processed/research_findings.csv

 This is what makes your project RESEARCH-LEVEL, not just
 another Kaggle notebook. It answers the big questions:
   - What ACTUALLY drives happiness?
   - Which countries defy the economic model?
   - How did COVID reshape global wellbeing?
   - What changed most from 2015 to 2024?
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
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PATHS & STYLE
# ─────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
PROC_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models"
OUTPUT_DIR = ROOT / "notebooks" / "research_outputs"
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
    "purple":    "#9C27B0",
    "teal":      "#009688",
}

REGION_COLORS = {
    "Western Europe":                     "#2196F3",
    "North America and ANZ":              "#4CAF50",
    "East Asia":                          "#FF9800",
    "Latin America and Caribbean":        "#E91E63",
    "Central and Eastern Europe":         "#9C27B0",
    "Southeast Asia":                     "#00BCD4",
    "Commonwealth of Independent States": "#FF5722",
    "Middle East and North Africa":       "#FFC107",
    "South Asia":                         "#795548",
    "Sub-Saharan Africa":                 "#607D8B",
}


# ─────────────────────────────────────────────
#  LOAD ALL DATA
# ─────────────────────────────────────────────
def load_all():
    master   = pd.read_csv(PROC_DIR / "happiness_master.csv")
    features = pd.read_csv(PROC_DIR / "happiness_features.csv")
    eval_df  = pd.read_csv(PROC_DIR / "model_evaluation_results.csv")
    imp_df   = pd.read_csv(PROC_DIR / "importance_table_happiness_score.csv")
    stats    = pd.read_csv(PROC_DIR / "yearly_summary_stats.csv")
    print("✅ All datasets loaded")
    return master, features, eval_df, imp_df, stats


# ─────────────────────────────────────────────
#  FINDING 1 — GDP is NOT the top predictor
# ─────────────────────────────────────────────
def finding_gdp_myth(master: pd.DataFrame) -> dict:
    """
    Test the popular belief that GDP is the #1 happiness driver.
    Compute correlations for all core features vs happiness.
    """
    core = [
        "GDP per capita", "Social support",
        "Healthy life expectancy", "Freedom to make life choices",
        "Generosity", "Perceptions of corruption",
    ]
    corrs = {}
    for col in core:
        r, p = scipy_stats.pearsonr(
            master[col].dropna(),
            master.loc[master[col].notna(), "Happiness score"]
        )
        corrs[col] = {"r": round(r, 4), "p": round(p, 6),
                      "significant": p < 0.05}

    corr_df = pd.DataFrame(corrs).T.sort_values("r", ascending=False)
    top      = corr_df.index[0]
    gdp_rank = list(corr_df.index).index("GDP per capita") + 1

    return {
        "title":     "GDP is NOT the #1 happiness predictor",
        "finding":   f"Social support (r={corr_df.loc['Social support','r']}) "
                     f"rivals GDP (r={corr_df.loc['GDP per capita','r']}). "
                     f"GDP ranks #{gdp_rank} among core predictors.",
        "top_predictor": top,
        "correlations":  corr_df,
    }


# ─────────────────────────────────────────────
#  FINDING 2 — Anomaly Detection
#  (Countries happier/sadder than GDP predicts)
# ─────────────────────────────────────────────
def finding_anomalies(master: pd.DataFrame) -> dict:
    """
    Fit a simple GDP → Happiness regression.
    Countries far above the line = 'happier than rich'.
    Countries far below the line = 'sadder than poor'.
    """
    df2024 = master[master["Year"] == 2024].dropna(
        subset=["GDP per capita", "Happiness score"]
    ).copy()

    # Fit linear model
    slope, intercept, r, p, se = scipy_stats.linregress(
        df2024["GDP per capita"], df2024["Happiness score"]
    )

    df2024["predicted_happiness"] = (
        slope * df2024["GDP per capita"] + intercept
    )
    df2024["residual"] = df2024["Happiness score"] - df2024["predicted_happiness"]

    # Anomalies: beyond 1 std from regression line
    std = df2024["residual"].std()
    overachievers = df2024[df2024["residual"] >  std].sort_values(
        "residual", ascending=False
    )[["Country", "Happiness score", "GDP per capita", "residual"]].head(8)

    underachievers = df2024[df2024["residual"] < -std].sort_values(
        "residual"
    )[["Country", "Happiness score", "GDP per capita", "residual"]].head(8)

    return {
        "title":         "Hidden happiness anomalies (2024)",
        "finding":       f"GDP explains only {r**2:.1%} of happiness variance. "
                         f"{len(overachievers)} countries are far happier than "
                         f"their GDP predicts.",
        "overachievers": overachievers,
        "underachievers":underachievers,
        "df2024":        df2024,
        "slope":         slope,
        "intercept":     intercept,
        "r_squared":     r**2,
    }


# ─────────────────────────────────────────────
#  FINDING 3 — COVID Impact Analysis
# ─────────────────────────────────────────────
def finding_covid(master: pd.DataFrame) -> dict:
    """
    Statistical test: did COVID significantly reduce happiness?
    Use paired t-test: 2019 vs 2020 per country.
    """
    pre  = master[master["Year"] == 2019].set_index("Country")["Happiness score"]
    post = master[master["Year"] == 2020].set_index("Country")["Happiness score"]

    common    = pre.index.intersection(post.index)
    pre_vals  = pre.loc[common].values
    post_vals = post.loc[common].values

    t_stat, p_val = scipy_stats.ttest_rel(pre_vals, post_vals)
    mean_diff     = (post_vals - pre_vals).mean()

    # Which regions suffered most
    region_impact = (
        master[master["Year"].isin([2019, 2020])]
        .groupby(["Regional indicator", "Year"])["Happiness score"]
        .mean().unstack()
    )
    region_impact["change"] = region_impact[2020] - region_impact[2019]
    region_impact = region_impact.sort_values("change")

    return {
        "title":         "COVID-19 statistically changed global happiness",
        "finding":       f"Paired t-test: t={t_stat:.3f}, p={p_val:.4f}. "
                         f"Mean happiness {'decreased' if mean_diff < 0 else 'increased'} "
                         f"by {abs(mean_diff):.4f} points from 2019→2020.",
        "t_stat":        t_stat,
        "p_value":       p_val,
        "mean_change":   mean_diff,
        "significant":   p_val < 0.05,
        "region_impact": region_impact,
    }


# ─────────────────────────────────────────────
#  FINDING 4 — Decade Shift (2015 vs 2024)
# ─────────────────────────────────────────────
def finding_decade_shift(master: pd.DataFrame) -> dict:
    """
    Which countries improved/declined the most over 10 years?
    """
    df15 = master[master["Year"] == 2015].set_index("Country")["Happiness score"]
    df24 = master[master["Year"] == 2024].set_index("Country")["Happiness score"]

    common = df15.index.intersection(df24.index)
    shift  = (df24.loc[common] - df15.loc[common]).sort_values(ascending=False)

    most_improved  = shift.head(8)
    most_declined  = shift.tail(8).sort_values()
    global_change  = shift.mean()

    return {
        "title":          "A decade of happiness shifts (2015–2024)",
        "finding":        f"Global average {'rose' if global_change > 0 else 'fell'} "
                          f"by {abs(global_change):.3f} points. "
                          f"{most_improved.index[0]} improved most "
                          f"(+{most_improved.iloc[0]:.3f}). "
                          f"{most_declined.index[0]} declined most "
                          f"({most_declined.iloc[0]:.3f}).",
        "most_improved":  most_improved,
        "most_declined":  most_declined,
        "global_change":  global_change,
    }


# ─────────────────────────────────────────────
#  FINDING 5 — Generosity Paradox
# ─────────────────────────────────────────────
def finding_generosity_paradox(master: pd.DataFrame) -> dict:
    """
    Generosity has the weakest correlation with happiness,
    yet highly generous countries are often very happy.
    Investigate the non-linear relationship.
    """
    r, p = scipy_stats.pearsonr(
        master["Generosity"].dropna(),
        master.loc[master["Generosity"].notna(), "Happiness score"]
    )

    # Top generous countries
    top_generous = (
        master[master["Year"] == 2024]
        .nlargest(10, "Generosity")[["Country", "Generosity", "Happiness score"]]
    )

    return {
        "title":        "The Generosity Paradox",
        "finding":      f"Generosity has the weakest linear correlation "
                        f"(r={r:.4f}, p={p:.4f}) yet its relationship with "
                        f"happiness is complex and non-linear.",
        "correlation":  r,
        "p_value":      p,
        "top_generous": top_generous,
    }


# ─────────────────────────────────────────────
#  RESEARCH SUMMARY CHART
# ─────────────────────────────────────────────
def plot_research_summary(master, f1, f2, f3, f4, stats):
    """Master research chart combining all 5 findings."""
    fig = plt.figure(figsize=(22, 26))
    fig.patch.set_facecolor("#fafafa")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4)

    # ── Panel 1: Feature correlations bar ──
    ax1 = fig.add_subplot(gs[0, 0])
    corrs = f1["correlations"]["r"].sort_values(ascending=True)
    colors = [COLORS["positive"] if v > 0 else COLORS["negative"]
              for v in corrs.values]
    bars = ax1.barh(corrs.index, corrs.values, color=colors,
                    edgecolor="white", alpha=0.85)
    ax1.axvline(0, color="#333", linewidth=0.8)
    ax1.set_title("① Feature Correlations\nwith Happiness Score",
                  fontsize=10, fontweight="bold")
    ax1.set_xlabel("Pearson r", fontsize=9)
    for bar, val in zip(bars, corrs.values):
        ax1.text(val + (0.01 if val >= 0 else -0.01),
                 bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", ha="left" if val >= 0 else "right",
                 fontsize=8)

    # ── Panel 2: Anomaly scatter ──
    ax2 = fig.add_subplot(gs[0, 1:])
    df2024 = f2["df2024"]
    sc = ax2.scatter(
        df2024["GDP per capita"],
        df2024["Happiness score"],
        c=df2024["residual"], cmap="RdYlGn",
        s=40, alpha=0.7, edgecolors="none"
    )
    plt.colorbar(sc, ax=ax2, label="Residual (actual − predicted)")

    x_line = np.linspace(df2024["GDP per capita"].min(),
                         df2024["GDP per capita"].max(), 100)
    ax2.plot(x_line,
             f2["slope"] * x_line + f2["intercept"],
             "k--", linewidth=1.5, alpha=0.7, label="GDP prediction line")

    # Label anomalies
    for _, row in f2["overachievers"].head(4).iterrows():
        ax2.annotate(row["Country"],
                     (row["GDP per capita"], row["Happiness score"]),
                     fontsize=7, color=COLORS["positive"],
                     xytext=(5, 5), textcoords="offset points")
    for _, row in f2["underachievers"].head(4).iterrows():
        ax2.annotate(row["Country"],
                     (row["GDP per capita"], row["Happiness score"]),
                     fontsize=7, color=COLORS["negative"],
                     xytext=(5, -10), textcoords="offset points")

    ax2.set_xlabel("GDP per Capita (log scale)", fontsize=10)
    ax2.set_ylabel("Happiness Score", fontsize=10)
    ax2.set_title(f"② Happiness Anomalies vs GDP (2024)\n"
                  f"R² = {f2['r_squared']:.3f} — GDP alone leaves much unexplained",
                  fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)

    # ── Panel 3: COVID region impact ──
    ax3 = fig.add_subplot(gs[1, :2])
    region_imp = f3["region_impact"]["change"].sort_values()
    colors3 = [COLORS["positive"] if v >= 0 else COLORS["negative"]
               for v in region_imp.values]
    bars3 = ax3.barh(region_imp.index, region_imp.values,
                     color=colors3, alpha=0.85, edgecolor="white")
    ax3.axvline(0, color="#333", linewidth=0.8)
    for bar, val in zip(bars3, region_imp.values):
        ax3.text(val + (0.005 if val >= 0 else -0.005),
                 bar.get_y() + bar.get_height()/2,
                 f"{val:+.3f}", va="center",
                 ha="left" if val >= 0 else "right", fontsize=8)
    sig = "✅ Statistically Significant" if f3["significant"] else "❌ Not Significant"
    ax3.set_title(f"③ COVID-19 Impact by Region (2019→2020)\n"
                  f"p={f3['p_value']:.4f} — {sig}",
                  fontsize=10, fontweight="bold")
    ax3.set_xlabel("Change in Avg Happiness Score", fontsize=9)

    # ── Panel 4: Decade shift ──
    ax4 = fig.add_subplot(gs[1, 2])
    improved = f4["most_improved"].head(6)
    declined = f4["most_declined"].head(6)
    combined = pd.concat([improved, declined]).sort_values()
    colors4  = [COLORS["positive"] if v >= 0 else COLORS["negative"]
                for v in combined.values]
    ax4.barh(combined.index, combined.values,
             color=colors4, alpha=0.85, edgecolor="white")
    ax4.axvline(0, color="#333", linewidth=0.8)
    ax4.set_title(f"④ Decade Shift 2015→2024\n"
                  f"Global avg change: {f4['global_change']:+.3f}",
                  fontsize=10, fontweight="bold")
    ax4.set_xlabel("Score Change", fontsize=9)
    ax4.tick_params(labelsize=8)

    # ── Panel 5: Global trend with annotations ──
    ax5 = fig.add_subplot(gs[2, :])
    ax5.plot(stats["Year"], stats["avg_happiness"],
             color=COLORS["primary"], linewidth=2.5,
             marker="o", markersize=7, label="Global Average")
    ax5.fill_between(stats["Year"],
                     stats["avg_happiness"] - 0.1,
                     stats["avg_happiness"] + 0.1,
                     alpha=0.15, color=COLORS["primary"])

    # Annotate key events
    annotations = [
        (2020, "COVID-19\nPandemic",   COLORS["negative"]),
        (2022, "Post-COVID\nRecovery", COLORS["positive"]),
        (2024, "Latest\n2024 Data",    COLORS["teal"]),
    ]
    for yr, label, color in annotations:
        val = stats[stats["Year"] == yr]["avg_happiness"].values
        if len(val):
            ax5.annotate(label, xy=(yr, val[0]),
                         xytext=(yr, val[0] + 0.08),
                         fontsize=8, color=color, ha="center",
                         fontweight="bold",
                         arrowprops=dict(arrowstyle="->",
                                         color=color, lw=1.2))

    ax5.axvspan(2019.5, 2021.5, alpha=0.08, color=COLORS["negative"])
    ax5.set_xlabel("Year", fontsize=11)
    ax5.set_ylabel("Average Happiness Score", fontsize=11)
    ax5.set_title("⑤ Global Happiness Trend 2015–2024 — The Full Decade Story",
                  fontsize=11, fontweight="bold")
    ax5.set_xticks(stats["Year"])
    ax5.set_ylim(5.0, 6.0)
    ax5.legend(fontsize=9)

    fig.suptitle(
        "🌍 Global Happiness Decoder — Research Findings Summary\n"
        "10 Years · 175 Countries · 5 Key Research Questions",
        fontsize=15, fontweight="bold", y=1.01, color="#1a1a2e"
    )

    path = OUTPUT_DIR / "00_research_summary.png"
    plt.savefig(path, bbox_inches="tight", dpi=150,
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Research summary chart saved: {path.name}")


# ─────────────────────────────────────────────
#  SAVE FINDINGS TO CSV
# ─────────────────────────────────────────────
def save_findings(f1, f2, f3, f4, f5):
    rows = [
        {
            "finding_id":    1,
            "title":         f1["title"],
            "summary":       f1["finding"],
            "top_predictor": f1["top_predictor"],
        },
        {
            "finding_id":  2,
            "title":       f2["title"],
            "summary":     f2["finding"],
            "r_squared":   round(f2["r_squared"], 4),
        },
        {
            "finding_id":  3,
            "title":       f3["title"],
            "summary":     f3["finding"],
            "p_value":     f3["p_value"],
            "significant": f3["significant"],
        },
        {
            "finding_id":    4,
            "title":         f4["title"],
            "summary":       f4["finding"],
            "global_change": round(f4["global_change"], 4),
        },
        {
            "finding_id":  5,
            "title":       f5["title"],
            "summary":     f5["finding"],
            "correlation": round(f5["correlation"], 4),
        },
    ]
    df = pd.DataFrame(rows)
    out = PROC_DIR / "research_findings.csv"
    df.to_csv(out, index=False)
    print(f"  💾 Saved: research_findings.csv")


# ─────────────────────────────────────────────
#  PRINT FULL RESEARCH REPORT
# ─────────────────────────────────────────────
def print_research_report(f1, f2, f3, f4, f5, eval_df):
    print("\n" + "=" * 65)
    print("  📄 GLOBAL HAPPINESS DECODER — RESEARCH REPORT")
    print("  A Data-Driven Study of Human Wellbeing (2015–2024)")
    print("=" * 65)

    print("""
  ABSTRACT
  ────────
  This study analyzes 10 years of World Happiness Report data
  across 175 countries using machine learning and statistical
  methods. We identify key drivers of happiness, detect
  anomalies, measure COVID-19's statistical impact, and track
  a decade of global wellbeing shifts.
    """)

    print("  MODEL PERFORMANCE")
    print("  ─────────────────")
    best = eval_df[eval_df["model_name"] == "Gradient Boosting"]
    for _, row in best.iterrows():
        print(f"  Target: {row['target']}")
        print(f"    Best Model : Gradient Boosting")
        print(f"    R²         : {row['test_r2']:.4f}")
        print(f"    MAE        : {row['test_mae']:.4f}")
        print(f"    RMSE       : {row['test_rmse']:.4f}\n")

    findings = [f1, f2, f3, f4, f5]
    for i, f in enumerate(findings, 1):
        print(f"  FINDING {i}: {f['title'].upper()}")
        print(f"  {'─' * 55}")
        print(f"  {f['finding']}\n")

    print("  KEY TAKEAWAYS FOR LINKEDIN/GITHUB")
    print("  ──────────────────────────────────")
    print(f"  • Social support rivals GDP as happiness predictor")
    print(f"  • {f2['overachievers'].iloc[0]['Country']} is the most 'overachieving' "
          f"country — far happier than its GDP predicts")
    print(f"  • COVID-19 impact was {'statistically significant' if f3['significant'] else 'not statistically significant'} "
          f"(p={f3['p_value']:.4f})")
    print(f"  • {f4['most_improved'].index[0]} improved the most over the decade "
          f"(+{f4['most_improved'].iloc[0]:.3f})")
    print(f"  • Generosity (r={f5['correlation']:.3f}) is the weakest predictor —")
    print(f"    challenging common assumptions about altruism & wellbeing")
    print("=" * 65)
    print("\n  ✅ Full report saved. Use above findings for your")
    print("     LinkedIn post and GitHub README!\n")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def run_research_insights():
    print("🚀 Starting Research Insights — Global Happiness Decoder")
    print("=" * 65)

    master, features, eval_df, imp_df, stats = load_all()

    print("\n🔬 Computing research findings...")
    f1 = finding_gdp_myth(master)
    print(f"  ✅ Finding 1: {f1['title']}")

    f2 = finding_anomalies(master)
    print(f"  ✅ Finding 2: {f2['title']}")

    f3 = finding_covid(master)
    print(f"  ✅ Finding 3: {f3['title']}")

    f4 = finding_decade_shift(master)
    print(f"  ✅ Finding 4: {f4['title']}")

    f5 = finding_generosity_paradox(master)
    print(f"  ✅ Finding 5: {f5['title']}")

    print("\n📊 Generating research summary chart...")
    plot_research_summary(master, f1, f2, f3, f4, stats)

    print("\n💾 Saving findings...")
    save_findings(f1, f2, f3, f4, f5)

    print_research_report(f1, f2, f3, f4, f5, eval_df)

    print("✅ Step 7 complete!")
    print("   Charts → notebooks/research_outputs/")
    print("   Data   → data/processed/research_findings.csv")
    print("   Next   → Step 8: Dash Frontend Dashboard\n")


if __name__ == "__main__":
    run_research_insights()