"""
============================================================
 Dashboard Data Loader
============================================================
 Loads and caches all data needed by the dashboard.
 Import this in every layout file.
============================================================
"""

import pandas as pd
import pickle
import json
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
MOD_DIR  = ROOT / "models"

# ── Load all datasets ──────────────────────────────────────
master   = pd.read_csv(PROC_DIR / "happiness_master.csv")
features = pd.read_csv(PROC_DIR / "happiness_features.csv")
stats    = pd.read_csv(PROC_DIR / "yearly_summary_stats.csv")
findings = pd.read_csv(PROC_DIR / "research_findings.csv")
imp_df   = pd.read_csv(PROC_DIR / "importance_table_happiness_score.csv")
eval_df  = pd.read_csv(PROC_DIR / "model_evaluation_results.csv")

# ── Load models ────────────────────────────────────────────
with open(MOD_DIR / "happiness_score_model.pkl",    "rb") as f:
    happiness_model = pickle.load(f)
with open(MOD_DIR / "happiness_score_scaler.pkl",   "rb") as f:
    happiness_scaler = pickle.load(f)
with open(MOD_DIR / "happiness_score_features.json","r") as f:
    happiness_features = json.load(f)

with open(MOD_DIR / "ladder_score_model.pkl",    "rb") as f:
    ladder_model = pickle.load(f)
with open(MOD_DIR / "ladder_score_scaler.pkl",   "rb") as f:
    ladder_scaler = pickle.load(f)
with open(MOD_DIR / "ladder_score_features.json","r") as f:
    ladder_features = json.load(f)

# ── Convenient constants ───────────────────────────────────
YEARS    = sorted(master["Year"].unique().tolist())
REGIONS  = sorted(master["Regional indicator"].dropna().unique().tolist())
COUNTRIES= sorted(master["Country"].unique().tolist())

CORE_FEATURES = [
    "GDP per capita",
    "Social support",
    "Healthy life expectancy",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
]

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

TIER_COLORS = {
    "Very High": "#1a9641",
    "High":      "#a6d96a",
    "Medium":    "#fdae61",
    "Low":       "#d7191c",
}