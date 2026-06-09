"""
============================================================
 Global Happiness Decoder — Feature Engineering
============================================================
 Step 4: Advanced Feature Engineering

 What this script does:
   1. Load the cleaned master dataset
   2. Build advanced time-series features (momentum, rolling avg)
   3. Build ratio & interaction features
   4. Build relative comparison features (vs region, vs global)
   5. Build binary signal features
   6. Save final ML-ready dataset to data/processed/

 Output:
   data/processed/happiness_features.csv   ← full ML dataset
   data/processed/feature_summary.csv      ← feature stats summary
============================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"


# ─────────────────────────────────────────────
#  LOAD
# ─────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    path = PROC_DIR / "happiness_master.csv"
    df   = pd.read_csv(path)
    # Sort by country then year — critical for time-series features
    df   = df.sort_values(["Country", "Year"]).reset_index(drop=True)
    print(f"✅ Loaded master dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# ─────────────────────────────────────────────
#  FEATURE GROUP 1 — Time-Series Features
#  (per country, across years)
# ─────────────────────────────────────────────
def add_timeseries_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Capture how each country's happiness evolves over time.

    Features:
    - happiness_lag1        : happiness score from previous year
    - happiness_lag2        : happiness score from 2 years ago
    - happiness_rolling3    : 3-year rolling average (smoothed trend)
    - happiness_momentum    : current score minus 3-year rolling avg
                              (positive = improving above own trend)
    - gdp_growth_yoy        : year-over-year GDP per capita change
    - rank_trend_3yr        : average rank change over last 3 years
    """
    print("\n📐 Adding time-series features...")
    df = df.copy()

    grp = df.groupby("Country")

    # Lag features
    df["happiness_lag1"] = grp["Happiness score"].shift(1)
    df["happiness_lag2"] = grp["Happiness score"].shift(2)

    # Rolling 3-year average
    df["happiness_rolling3"] = (
        grp["Happiness score"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )

    # Momentum = how far above/below own rolling trend
    df["happiness_momentum"] = df["Happiness score"] - df["happiness_rolling3"]

    # GDP year-over-year change
    df["gdp_growth_yoy"] = grp["GDP per capita"].diff().fillna(0)

    # 3-year average rank change (positive = consistently improving)
    df["rank_trend_3yr"] = (
        grp["rank_change_yoy"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )

    # Fill lags with country mean (for first-year entries)
    df["happiness_lag1"] = df["happiness_lag1"].fillna(df["Happiness score"])
    df["happiness_lag2"] = df["happiness_lag2"].fillna(df["Happiness score"])

    print("  ✅ happiness_lag1, happiness_lag2, happiness_rolling3")
    print("  ✅ happiness_momentum, gdp_growth_yoy, rank_trend_3yr")
    return df


# ─────────────────────────────────────────────
#  FEATURE GROUP 2 — Ratio & Interaction Features
# ─────────────────────────────────────────────
def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Capture relationships BETWEEN features.

    Features:
    - gdp_social_ratio        : GDP ÷ Social support
                                (high = rich but low community)
    - freedom_corruption_gap  : Freedom - Perceptions of corruption
                                (high = free AND clean government)
    - log_gdp                 : log(GDP per capita)
                                (normalizes economic skew)
    - generosity_per_gdp      : Generosity ÷ GDP
                                (are poorer countries more generous?)
    - wellbeing_index         : composite of 4 key pillars
    """
    print("\n📐 Adding ratio & interaction features...")
    df = df.copy()

    # GDP ÷ Social support (avoid div by zero)
    df["gdp_social_ratio"] = df["GDP per capita"] / (df["Social support"] + 1e-9)

    # Freedom minus corruption (governance quality)
    df["freedom_corruption_gap"] = (
        df["Freedom to make life choices"] - df["Perceptions of corruption"]
    )

    # Log GDP (standard econometric transformation)
    df["log_gdp"] = np.log1p(df["GDP per capita"])

    # Generosity relative to wealth
    df["generosity_per_gdp"] = df["Generosity"] / (df["GDP per capita"] + 1e-9)

    # Composite wellbeing index (equal weight of 4 pillars)
    df["wellbeing_index"] = (
        df["Social support"]
        + df["Freedom to make life choices"]
        + df["corruption_inv"]          # already 1 - corruption
        + df["Generosity"]
    ) / 4.0

    print("  ✅ gdp_social_ratio, freedom_corruption_gap, log_gdp")
    print("  ✅ generosity_per_gdp, wellbeing_index")
    return df


# ─────────────────────────────────────────────
#  FEATURE GROUP 3 — Relative Comparison Features
#  (country vs its region / vs global)
# ─────────────────────────────────────────────
def add_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    How does a country perform RELATIVE to peers?

    Features:
    - regional_happiness_gap  : country score - region avg score
                                (positive = happier than neighbors)
    - global_happiness_gap    : country score - global avg score
    - regional_gdp_gap        : country GDP - region avg GDP
    - regional_rank           : rank within its own region (1 = best)
    """
    print("\n📐 Adding relative comparison features...")
    df = df.copy()

    # Per year, per region averages
    region_year_avg = df.groupby(["Year", "Regional indicator"])[
        ["Happiness score", "GDP per capita"]
    ].transform("mean")

    df["regional_happiness_gap"] = (
        df["Happiness score"] - region_year_avg["Happiness score"]
    )
    df["regional_gdp_gap"] = (
        df["GDP per capita"] - region_year_avg["GDP per capita"]
    )

    # Per year global average
    global_avg = df.groupby("Year")["Happiness score"].transform("mean")
    df["global_happiness_gap"] = df["Happiness score"] - global_avg

    # Rank within region per year (1 = happiest in region)
    df["regional_rank"] = (
        df.groupby(["Year", "Regional indicator"])["Happiness score"]
        .rank(ascending=False)
        .astype(int)
    )

    print("  ✅ regional_happiness_gap, global_happiness_gap")
    print("  ✅ regional_gdp_gap, regional_rank")
    return df


# ─────────────────────────────────────────────
#  FEATURE GROUP 4 — Binary Signal Features
# ─────────────────────────────────────────────
def add_binary_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple yes/no signals useful for tree-based models.

    Features:
    - is_improving        : 1 if rank improved vs last year
    - is_top_quartile     : 1 if happiness score in top 25%
    - is_high_gdp         : 1 if GDP per capita above global median
    - is_covid_year       : 1 if year is 2020 or 2021
    - is_western          : 1 if Western Europe or North America
    """
    print("\n📐 Adding binary signal features...")
    df = df.copy()

    df["is_improving"]    = (df["rank_change_yoy"] > 0).astype(int)

    # Top quartile per year
    top25 = df.groupby("Year")["Happiness score"].transform(
        lambda x: x.quantile(0.75)
    )
    df["is_top_quartile"] = (df["Happiness score"] >= top25).astype(int)

    # High GDP per year
    gdp_median = df.groupby("Year")["GDP per capita"].transform("median")
    df["is_high_gdp"]     = (df["GDP per capita"] >= gdp_median).astype(int)

    df["is_covid_year"]   = df["Year"].isin([2020, 2021]).astype(int)

    western_regions = ["Western Europe", "North America and ANZ"]
    df["is_western"]      = df["Regional indicator"].isin(western_regions).astype(int)

    print("  ✅ is_improving, is_top_quartile, is_high_gdp")
    print("  ✅ is_covid_year, is_western")
    return df


# ─────────────────────────────────────────────
#  SAVE & REPORT
# ─────────────────────────────────────────────
def save_features(df: pd.DataFrame):
    """Save the final ML-ready dataset and a feature summary."""

    # Save full dataset
    out = PROC_DIR / "happiness_features.csv"
    df.to_csv(out, index=False)
    print(f"\n💾 Saved: happiness_features.csv → {df.shape[0]} rows × {df.shape[1]} cols")

    # Feature summary stats
    new_features = [
        "happiness_lag1", "happiness_lag2", "happiness_rolling3",
        "happiness_momentum", "gdp_growth_yoy", "rank_trend_3yr",
        "gdp_social_ratio", "freedom_corruption_gap", "log_gdp",
        "generosity_per_gdp", "wellbeing_index",
        "regional_happiness_gap", "global_happiness_gap",
        "regional_gdp_gap", "regional_rank",
        "is_improving", "is_top_quartile", "is_high_gdp",
        "is_covid_year", "is_western",
    ]

    summary = df[new_features].describe().T.round(4)
    summary["missing"] = df[new_features].isnull().sum()
    summary.to_csv(PROC_DIR / "feature_summary.csv")
    print(f"💾 Saved: feature_summary.csv → {len(new_features)} new features summarized")

    return new_features


def print_report(df: pd.DataFrame, new_features: list):
    print("\n" + "=" * 60)
    print("  📊 FEATURE ENGINEERING REPORT")
    print("=" * 60)
    print(f"  Total features (after engineering) : {df.shape[1]}")
    print(f"  New features added                 : {len(new_features)}")
    print(f"  Missing values                     : {df.isnull().sum().sum()}")
    print(f"  Dataset shape                      : {df.shape}")
    print()
    print("  New features by group:")
    print("  ├── Time-Series (6) : lag1, lag2, rolling3, momentum, gdp_growth, rank_trend")
    print("  ├── Ratios     (5) : gdp_social_ratio, freedom_gap, log_gdp, generosity_gdp, wellbeing")
    print("  ├── Relative   (4) : regional_gap, global_gap, gdp_gap, regional_rank")
    print("  └── Binary     (5) : improving, top_quartile, high_gdp, covid_year, western")
    print()

    # Correlation of new features with target
    print("  Top new features correlated with Happiness score:")
    corrs = df[new_features + ["Happiness score"]].corr()["Happiness score"].drop("Happiness score")
    top   = corrs.abs().sort_values(ascending=False).head(8)
    for feat, val in top.items():
        direction = "↑" if corrs[feat] > 0 else "↓"
        bar = "█" * int(abs(val) * 20)
        print(f"    {direction} {feat:<35} r={corrs[feat]:+.3f}  {bar}")
    print("=" * 60)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def run_feature_engineering():
    print("🚀 Starting Feature Engineering — Global Happiness Decoder")
    print("=" * 60)

    df = load_data()
    df = add_timeseries_features(df)
    df = add_ratio_features(df)
    df = add_relative_features(df)
    df = add_binary_features(df)

    new_features = save_features(df)
    print_report(df, new_features)

    print("\n✅ Feature engineering complete!")
    print("   Next → Step 5: Model Building (src/train_models.py)\n")
    return df


if __name__ == "__main__":
    df = run_feature_engineering()