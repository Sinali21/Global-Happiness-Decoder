"""
============================================================
 Global Happiness Decoder — Data Pipeline
============================================================
 Step 2: Data Cleaning & Preprocessing
 
 What this script does:
   1. Load raw CSV files (handles ; separator, , decimal)
   2. Standardize column names across all years
   3. Unify dual targets (Happiness score + Ladder score)
   4. Fix missing values
   5. Feature engineering (region encoding, year normalization)
   6. Save cleaned datasets to data/processed/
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
ROOT       = Path(__file__).resolve().parent.parent
RAW_DIR    = ROOT / "data" / "raw"
PROC_DIR   = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────

# All feature columns (same across every year)
FEATURE_COLS = [
    "GDP per capita",
    "Social support",
    "Healthy life expectancy",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
]

# Target columns
TARGET_HAPPINESS  = "Happiness score"
TARGET_LADDER     = "Ladder score"

# Known regional indicator fill map for the 3 missing values
REGION_FILL_MAP = {
    "Kosovo":               "Central and Eastern Europe",
    "North Cyprus":         "Western Europe",
    "Somaliland region":    "Sub-Saharan Africa",
}


# ─────────────────────────────────────────────
#  STEP 1 — LOAD RAW FILES
# ─────────────────────────────────────────────

def load_raw(filename: str) -> pd.DataFrame:
    """
    Load a single raw CSV with correct delimiter and decimal settings.
    Files use semicolon (;) as separator and comma (,) as decimal point.
    """
    path = RAW_DIR / filename
    df = pd.read_csv(path, sep=";", decimal=",")
    print(f"  ✅ Loaded {filename:45s} → {df.shape[0]:>4} rows × {df.shape[1]} cols")
    return df


def load_all_raw() -> dict:
    """Load all 4 raw datasets and return as a dictionary."""
    print("\n📂 Loading raw files...")
    return {
        "2015":     load_raw("world_happiness_2015.csv"),
        "2020":     load_raw("world_happiness_2020.csv"),
        "2024":     load_raw("world_happiness_2024.csv"),
        "combined": load_raw("world_happiness_combined.csv"),
    }


# ─────────────────────────────────────────────
#  STEP 2 — STANDARDIZE COLUMN NAMES
# ─────────────────────────────────────────────

def standardize_columns(df: pd.DataFrame, year: str) -> pd.DataFrame:
    """
    Ensure every dataframe has consistent column names.
    
    Key fix: 2024 uses 'Ladder score' instead of 'Happiness score'.
    We keep BOTH target columns and fill null where not applicable.
    """
    df = df.copy()

    # Add Year column if missing (individual year files don't have it)
    if "Year" not in df.columns:
        df["Year"] = int(year)

    # 2024 uses 'Ladder score' — rename to align, but also keep original
    if "Ladder score" in df.columns and "Happiness score" not in df.columns:
        df["Happiness score"] = df["Ladder score"]   # treat as same target

    # Ensure both target columns exist
    if "Happiness score" not in df.columns:
        df["Happiness score"] = np.nan
    if "Ladder score" not in df.columns:
        df["Ladder score"] = df["Happiness score"]   # mirror from happiness

    # Standardize column name casing and spacing
    df.columns = df.columns.str.strip()

    return df


# ─────────────────────────────────────────────
#  STEP 3 — FIX MISSING VALUES
# ─────────────────────────────────────────────

def fix_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle all missing values in the dataset.
    
    Strategy:
    - Regional indicator : fill from known map, then by most common region
    - Numeric features   : fill with yearly median (robust to outliers)
    - Target columns     : drop rows where BOTH targets are missing
    """
    df = df.copy()

    # --- Regional indicator ---
    # Fill known countries first
    for country, region in REGION_FILL_MAP.items():
        mask = (df["Country"] == country) & (df["Regional indicator"].isna())
        df.loc[mask, "Regional indicator"] = region

    # Fill any remaining with mode per year
    if df["Regional indicator"].isna().any():
        df["Regional indicator"] = df.groupby("Year")["Regional indicator"].transform(
            lambda x: x.fillna(x.mode()[0] if not x.mode().empty else "Unknown")
        )

    # --- Numeric features: fill with yearly median ---
    for col in FEATURE_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df.groupby("Year")[col].transform(
                lambda x: x.fillna(x.median())
            )

    # --- Targets: drop only if BOTH are missing ---
    before = len(df)
    df = df.dropna(subset=["Happiness score", "Ladder score"], how="all")
    dropped = before - len(df)
    if dropped:
        print(f"  ⚠️  Dropped {dropped} rows with both targets missing")

    return df


# ─────────────────────────────────────────────
#  STEP 4 — FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional features to enrich the dataset.
    
    New features:
    - region_encoded      : label-encoded region (for ML models)
    - year_normalized     : year scaled to 0–1 range
    - wealth_health_index : GDP × life expectancy composite
    - social_freedom_index: social support × freedom composite
    - corruption_inv      : 1 - corruption (higher = less corruption)
    - happiness_tier      : categorical bucket (Low / Medium / High / Very High)
    """
    df = df.copy()

    # 1. Region label encoding
    regions = sorted(df["Regional indicator"].dropna().unique())
    region_map = {r: i for i, r in enumerate(regions)}
    df["region_encoded"] = df["Regional indicator"].map(region_map)

    # 2. Year normalization (2015 → 0.0, 2024 → 1.0)
    year_min, year_max = df["Year"].min(), df["Year"].max()
    df["year_normalized"] = (df["Year"] - year_min) / (year_max - year_min + 1e-9)

    # 3. Composite interaction features
    df["wealth_health_index"]  = df["GDP per capita"] * (df["Healthy life expectancy"] / 100)
    df["social_freedom_index"] = df["Social support"] * df["Freedom to make life choices"]
    df["corruption_inv"]       = 1 - df["Perceptions of corruption"]

    # 4. Happiness tier (based on Happiness score)
    def happiness_tier(score):
        if score >= 6.5:   return "Very High"
        elif score >= 5.5: return "High"
        elif score >= 4.0: return "Medium"
        else:              return "Low"

    df["happiness_tier"] = df["Happiness score"].apply(happiness_tier)

    # 5. Rank change year-over-year (per country)
    df = df.sort_values(["Country", "Year"])
    df["rank_change_yoy"] = df.groupby("Country")["Ranking"].diff().fillna(0) * -1  # positive = improved

    print(f"  ✅ Engineered 6 new features: wealth_health_index, social_freedom_index,")
    print(f"     corruption_inv, happiness_tier, year_normalized, rank_change_yoy")

    return df


# ─────────────────────────────────────────────
#  STEP 5 — BUILD MASTER CLEAN DATASET
# ─────────────────────────────────────────────

def build_master_dataset(raw: dict) -> pd.DataFrame:
    """
    Build the master clean dataset from the combined file.
    This is the primary dataset used for all analysis and modeling.
    """
    print("\n🔧 Building master dataset from combined file...")

    df = raw["combined"].copy()
    df = standardize_columns(df, year="combined")
    df = fix_missing_values(df)
    df = engineer_features(df)

    # Final column ordering
    id_cols      = ["Country", "Regional indicator", "Year", "Ranking"]
    target_cols  = ["Happiness score", "Ladder score", "happiness_tier"]
    feature_cols = FEATURE_COLS + [
        "wealth_health_index", "social_freedom_index",
        "corruption_inv", "year_normalized", "rank_change_yoy", "region_encoded"
    ]

    ordered_cols = [c for c in id_cols + target_cols + feature_cols if c in df.columns]
    df = df[ordered_cols]

    print(f"  ✅ Master dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def build_year_datasets(raw: dict) -> dict:
    """
    Build individual clean datasets for 2015, 2020, 2024.
    Used for year-specific deep-dive analysis.
    """
    print("\n🔧 Building individual year datasets...")
    cleaned = {}
    for year in ["2015", "2020", "2024"]:
        df = raw[year].copy()
        df = standardize_columns(df, year=year)
        df = fix_missing_values(df)
        df = engineer_features(df)
        cleaned[year] = df
        print(f"  ✅ {year}: {df.shape[0]} rows × {df.shape[1]} cols")
    return cleaned


# ─────────────────────────────────────────────
#  STEP 6 — SAVE PROCESSED FILES
# ─────────────────────────────────────────────

def save_processed(master: pd.DataFrame, year_dfs: dict):
    """Save all cleaned datasets to data/processed/"""
    print("\n💾 Saving processed files...")

    # Master dataset
    out = PROC_DIR / "happiness_master.csv"
    master.to_csv(out, index=False)
    print(f"  ✅ happiness_master.csv     → {master.shape[0]} rows × {master.shape[1]} cols")

    # Individual years
    for year, df in year_dfs.items():
        out = PROC_DIR / f"happiness_{year}_clean.csv"
        df.to_csv(out, index=False)
        print(f"  ✅ happiness_{year}_clean.csv  → {df.shape[0]} rows × {df.shape[1]} cols")

    # Summary stats (useful for dashboard)
    stats = master.groupby("Year").agg(
        avg_happiness    = ("Happiness score", "mean"),
        median_happiness = ("Happiness score", "median"),
        avg_gdp          = ("GDP per capita",  "mean"),
        avg_social       = ("Social support",  "mean"),
        avg_freedom      = ("Freedom to make life choices", "mean"),
        avg_health       = ("Healthy life expectancy", "mean"),
        country_count    = ("Country", "count"),
    ).reset_index().round(4)

    stats_out = PROC_DIR / "yearly_summary_stats.csv"
    stats.to_csv(stats_out, index=False)
    print(f"  ✅ yearly_summary_stats.csv → {stats.shape[0]} rows (one per year)")


# ─────────────────────────────────────────────
#  STEP 7 — PIPELINE REPORT
# ─────────────────────────────────────────────

def print_report(master: pd.DataFrame):
    """Print a clean summary report of the processed dataset."""
    print("\n" + "="*60)
    print("  📊 PIPELINE REPORT — Global Happiness Decoder")
    print("="*60)
    print(f"  Total records       : {len(master):,}")
    print(f"  Years covered       : {sorted(master['Year'].unique())}")
    print(f"  Countries           : {master['Country'].nunique()}")
    print(f"  Regions             : {master['Regional indicator'].nunique()}")
    print(f"  Features            : {len(FEATURE_COLS)} core + 6 engineered")
    print(f"  Targets             : Happiness score, Ladder score")
    print(f"  Missing values left : {master.isnull().sum().sum()}")
    print()
    print("  Happiness tier distribution:")
    tier_counts = master["happiness_tier"].value_counts()
    for tier, count in tier_counts.items():
        bar = "█" * (count // 30)
        print(f"    {tier:<12}: {count:>4}  {bar}")
    print()
    print("  Feature summary (mean across all years):")
    for col in FEATURE_COLS:
        print(f"    {col:<35}: {master[col].mean():.4f}")
    print("="*60)


# ─────────────────────────────────────────────
#  MAIN — RUN FULL PIPELINE
# ─────────────────────────────────────────────

def run_pipeline():
    print("🚀 Starting Global Happiness Decoder — Data Pipeline")
    print("="*60)

    # Load
    raw = load_all_raw()

    # Build master + individual year datasets
    master   = build_master_dataset(raw)
    year_dfs = build_year_datasets(raw)

    # Save
    save_processed(master, year_dfs)

    # Report
    print_report(master)

    print("\n✅ Pipeline complete! Check data/processed/ for clean files.\n")
    return master, year_dfs


if __name__ == "__main__":
    master, year_dfs = run_pipeline()
