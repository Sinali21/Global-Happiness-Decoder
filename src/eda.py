"""
============================================================
 Global Happiness Decoder — Exploratory Data Analysis (EDA)
============================================================
 Step 3: Research-Quality Visualizations

 Charts produced:
   1.  Happiness score distribution (all years)
   2.  Regional happiness comparison (boxplot)
   3.  Correlation heatmap (features vs targets)
   4.  Top 10 & Bottom 10 countries (2024)
   5.  Global happiness trend over time (2015–2024)
   6.  COVID-19 impact — before vs after comparison
   7.  Feature vs Happiness scatter grid
   8.  Happiness tier distribution over years (stacked bar)
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PATHS & STYLE
# ─────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
PROC_DIR    = ROOT / "data" / "processed"
OUTPUT_DIR  = ROOT / "notebooks" / "eda_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Research-quality style
plt.rcParams.update({
    "figure.dpi":        150,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

# Color palette
PALETTE     = "viridis"
REGION_COLORS = {
    "Western Europe":               "#2196F3",
    "North America and ANZ":        "#4CAF50",
    "East Asia":                    "#FF9800",
    "Latin America and Caribbean":  "#E91E63",
    "Central and Eastern Europe":   "#9C27B0",
    "Southeast Asia":               "#00BCD4",
    "Commonwealth of Independent States": "#FF5722",
    "Middle East and North Africa": "#FFC107",
    "South Asia":                   "#795548",
    "Sub-Saharan Africa":           "#607D8B",
}

TIER_COLORS = {
    "Very High": "#1a9641",
    "High":      "#a6d96a",
    "Medium":    "#fdae61",
    "Low":       "#d7191c",
}


# ─────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────
def load_data():
    master = pd.read_csv(PROC_DIR / "happiness_master.csv")
    df2024 = pd.read_csv(PROC_DIR / "happiness_2024_clean.csv")
    stats  = pd.read_csv(PROC_DIR / "yearly_summary_stats.csv")
    print(f"✅ Loaded master: {master.shape}, 2024: {df2024.shape}")
    return master, df2024, stats


# ─────────────────────────────────────────────
#  CHART 1 — Happiness Score Distribution
# ─────────────────────────────────────────────
def plot_happiness_distribution(master, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(10, 5))

    years      = [2015, 2018, 2020, 2022, 2024]
    year_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(years)))

    for yr, color in zip(years, year_colors):
        data = master[master["Year"] == yr]["Happiness score"].dropna()
        ax.hist(data, bins=20, alpha=0.5, color=color,
                label=str(yr), edgecolor="white", linewidth=0.5)

    ax.axvline(master["Happiness score"].mean(), color="#e63946",
               linestyle="--", linewidth=1.8, label=f'Overall mean ({master["Happiness score"].mean():.2f})')
    ax.set_xlabel("Happiness Score", fontsize=11)
    ax.set_ylabel("Number of Countries", fontsize=11)
    ax.set_title("📊 Distribution of Global Happiness Scores (2015–2024)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "01_happiness_distribution.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 2 — Regional Happiness Boxplot
# ─────────────────────────────────────────────
def plot_regional_boxplot(master, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(12, 6))

    region_order = (master.groupby("Regional indicator")["Happiness score"]
                    .median().sort_values(ascending=False).index.tolist())

    colors = [REGION_COLORS.get(r, "#888888") for r in region_order]

    bp = ax.boxplot(
        [master[master["Regional indicator"] == r]["Happiness score"].dropna().values
         for r in region_order],
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_xticklabels(region_order, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Happiness Score", fontsize=11)
    ax.set_title("🌍 Happiness Score by World Region (2015–2024)",
                 fontsize=13, fontweight="bold", pad=12)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "02_regional_boxplot.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 3 — Correlation Heatmap
# ─────────────────────────────────────────────
def plot_correlation_heatmap(master, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(11, 8))

    feature_cols = [
        "GDP per capita", "Social support", "Healthy life expectancy",
        "Freedom to make life choices", "Generosity", "Perceptions of corruption",
        "wealth_health_index", "social_freedom_index", "corruption_inv",
        "Happiness score", "Ladder score",
    ]
    corr = master[feature_cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, ax=ax, mask=mask,
        annot=True, fmt=".2f", annot_kws={"size": 8},
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("🔥 Feature Correlation Matrix",
                 fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "03_correlation_heatmap.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 4 — Top 10 & Bottom 10 Countries 2024
# ─────────────────────────────────────────────
def plot_top_bottom_countries(df2024, ax_top=None, ax_bot=None):
    standalone = ax_top is None
    if standalone:
        fig, (ax_top, ax_bot) = plt.subplots(1, 2, figsize=(14, 6))

    df_sorted = df2024.sort_values("Happiness score", ascending=False)
    top10 = df_sorted.head(10)
    bot10 = df_sorted.tail(10).sort_values("Happiness score")

    # Top 10
    bars = ax_top.barh(top10["Country"], top10["Happiness score"],
                       color=plt.cm.Greens(np.linspace(0.4, 0.9, 10)))
    ax_top.set_xlim(0, 10)
    ax_top.set_xlabel("Happiness Score", fontsize=10)
    ax_top.set_title("🏆 Top 10 Happiest Countries (2024)",
                     fontsize=12, fontweight="bold")
    for bar, val in zip(bars, top10["Happiness score"]):
        ax_top.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=8)

    # Bottom 10
    bars2 = ax_bot.barh(bot10["Country"], bot10["Happiness score"],
                        color=plt.cm.Reds(np.linspace(0.4, 0.9, 10)))
    ax_bot.set_xlim(0, 10)
    ax_bot.set_xlabel("Happiness Score", fontsize=10)
    ax_bot.set_title("📉 Bottom 10 Countries (2024)",
                     fontsize=12, fontweight="bold")
    for bar, val in zip(bars2, bot10["Happiness score"]):
        ax_bot.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=8)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "04_top_bottom_countries.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 5 — Global Trend Over Time
# ─────────────────────────────────────────────
def plot_global_trend(master, stats, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(12, 5))

    # Global average line
    ax.plot(stats["Year"], stats["avg_happiness"],
            color="#2196F3", linewidth=2.5, marker="o",
            markersize=6, label="Global Average", zorder=5)

    # Fill between min and max
    yearly_min = master.groupby("Year")["Happiness score"].min()
    yearly_max = master.groupby("Year")["Happiness score"].max()
    ax.fill_between(stats["Year"], yearly_min, yearly_max,
                    alpha=0.12, color="#2196F3", label="Min–Max Range")

    # Region lines
    for region, color in list(REGION_COLORS.items())[:6]:
        rdata = (master[master["Regional indicator"] == region]
                 .groupby("Year")["Happiness score"].mean())
        ax.plot(rdata.index, rdata.values, linewidth=1.2,
                alpha=0.7, color=color, linestyle="--", label=region)

    # COVID annotation
    ax.axvspan(2019.5, 2021.5, alpha=0.1, color="#e63946", label="COVID Period")
    ax.annotate("COVID-19\nPandemic", xy=(2020, 7.8),
                fontsize=8, color="#e63946", ha="center",
                fontweight="bold")

    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Happiness Score", fontsize=11)
    ax.set_title("📈 Global Happiness Trend 2015–2024 (by Region)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.set_xticks(stats["Year"])

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "05_global_trend.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 6 — COVID Impact Analysis
# ─────────────────────────────────────────────
def plot_covid_impact(master, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(11, 5))

    pre_covid  = master[master["Year"].isin([2018, 2019])].groupby("Regional indicator")["Happiness score"].mean()
    post_covid = master[master["Year"].isin([2020, 2021])].groupby("Regional indicator")["Happiness score"].mean()

    regions = pre_covid.index.tolist()
    x       = np.arange(len(regions))
    width   = 0.35

    bars1 = ax.bar(x - width/2, pre_covid.values,  width, label="Pre-COVID (2018–19)",
                   color="#4CAF50", alpha=0.8, edgecolor="white")
    bars2 = ax.bar(x + width/2, post_covid.values, width, label="During COVID (2020–21)",
                   color="#f44336", alpha=0.8, edgecolor="white")

    # Delta annotations
    for i, (pre, post) in enumerate(zip(pre_covid.values, post_covid.values)):
        delta = post - pre
        color = "#1a9641" if delta >= 0 else "#d7191c"
        ax.annotate(f"{delta:+.2f}", xy=(i, max(pre, post) + 0.05),
                    ha="center", fontsize=7, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(regions, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Avg Happiness Score", fontsize=11)
    ax.set_title("🦠 COVID-19 Impact on Happiness by Region",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "06_covid_impact.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 7 — Feature vs Happiness Scatter Grid
# ─────────────────────────────────────────────
def plot_feature_scatter_grid(master):
    features = [
        "GDP per capita", "Social support",
        "Healthy life expectancy", "Freedom to make life choices",
        "Generosity", "Perceptions of corruption",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    tier_order  = ["Low", "Medium", "High", "Very High"]
    tier_colors_list = [TIER_COLORS[t] for t in tier_order]

    for ax, feat in zip(axes, features):
        for tier, color in zip(tier_order, tier_colors_list):
            sub = master[master["happiness_tier"] == tier]
            ax.scatter(sub[feat], sub["Happiness score"],
                       c=color, alpha=0.4, s=12, label=tier)

        # Trend line
        x = master[feat].dropna()
        y = master.loc[x.index, "Happiness score"]
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p(x_line), color="#333", linewidth=1.5,
                linestyle="--", alpha=0.7)

        corr = master[[feat, "Happiness score"]].corr().iloc[0, 1]
        ax.set_xlabel(feat, fontsize=9)
        ax.set_ylabel("Happiness Score", fontsize=9)
        ax.set_title(f"{feat}\n(r = {corr:.3f})", fontsize=9, fontweight="bold")

    axes[0].legend(title="Tier", fontsize=7, title_fontsize=8,
                   loc="upper left", markerscale=1.5)
    fig.suptitle("🔍 Feature vs Happiness Score — Scatter Grid",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = OUTPUT_DIR / "07_feature_scatter_grid.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  CHART 8 — Happiness Tier Distribution Over Years
# ─────────────────────────────────────────────
def plot_tier_distribution(master, ax=None):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(12, 5))

    tier_order  = ["Very High", "High", "Medium", "Low"]
    tier_by_year = (master.groupby(["Year", "happiness_tier"])
                    .size().unstack(fill_value=0)[tier_order])

    bottom = np.zeros(len(tier_by_year))
    for tier in tier_order:
        values = tier_by_year[tier].values
        ax.bar(tier_by_year.index, values, bottom=bottom,
               color=TIER_COLORS[tier], label=tier,
               edgecolor="white", linewidth=0.5)
        bottom += values

    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Number of Countries", fontsize=11)
    ax.set_title("🎯 Happiness Tier Distribution by Year (2015–2024)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(title="Happiness Tier", fontsize=9, loc="upper right")
    ax.set_xticks(tier_by_year.index)

    if standalone:
        plt.tight_layout()
        path = OUTPUT_DIR / "08_tier_distribution.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {path.name}")


# ─────────────────────────────────────────────
#  MASTER DASHBOARD — All charts in one figure
# ─────────────────────────────────────────────
def plot_master_dashboard(master, df2024, stats):
    print("\n🖼️  Generating master dashboard (all charts)...")

    fig = plt.figure(figsize=(22, 28))
    fig.patch.set_facecolor("#f8f9fa")

    gs = gridspec.GridSpec(4, 4, figure=fig,
                           hspace=0.55, wspace=0.4)

    # Row 0
    ax1 = fig.add_subplot(gs[0, :2])
    ax2 = fig.add_subplot(gs[0, 2:])

    # Row 1
    ax3 = fig.add_subplot(gs[1, :])

    # Row 2
    ax4a = fig.add_subplot(gs[2, :2])
    ax4b = fig.add_subplot(gs[2, 2:])

    # Row 3
    ax5 = fig.add_subplot(gs[3, :2])
    ax6 = fig.add_subplot(gs[3, 2:])

    plot_happiness_distribution(master, ax=ax1)
    plot_regional_boxplot(master, ax=ax2)
    plot_global_trend(master, stats, ax=ax3)
    plot_top_bottom_countries(df2024, ax_top=ax4a, ax_bot=ax4b)
    plot_covid_impact(master, ax=ax5)
    plot_tier_distribution(master, ax=ax6)

    fig.suptitle("🌍 Global Happiness Decoder — EDA Dashboard",
                 fontsize=18, fontweight="bold", y=1.005,
                 color="#1a1a2e")

    path = OUTPUT_DIR / "00_master_dashboard.png"
    plt.savefig(path, bbox_inches="tight", dpi=150,
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Master dashboard saved: {path.name}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def run_eda():
    print("🚀 Starting EDA — Global Happiness Decoder")
    print("=" * 60)

    master, df2024, stats = load_data()

    print("\n📊 Generating individual charts...")
    plot_happiness_distribution(master)
    plot_regional_boxplot(master)
    plot_correlation_heatmap(master)
    plot_top_bottom_countries(df2024)
    plot_global_trend(master, stats)
    plot_covid_impact(master)
    plot_feature_scatter_grid(master)
    plot_tier_distribution(master)

    # Master dashboard
    plot_master_dashboard(master, df2024, stats)

    print(f"\n✅ All charts saved to: notebooks/eda_outputs/")
    print("=" * 60)


if __name__ == "__main__":
    run_eda()
