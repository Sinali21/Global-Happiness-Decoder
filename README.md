# 🌍 Global Happiness Decoder
### A Research-Style Data Science Project | Python · Dash · Scikit-learn

> *"GDP isn't the #1 predictor of happiness. Social support is. Here's the data to prove it."*

---

## 📌 Project Purpose

This project is a full end-to-end data science research study analyzing **10 years of World Happiness Report data (2015–2024)** across **175 countries**. It goes beyond simple analysis — combining machine learning, statistical hypothesis testing, and an interactive dashboard to answer one fundamental question:

**What truly drives human happiness at a national level?**

---

## 🔬 Research Questions

- Is GDP really the strongest predictor of happiness?
- Which countries are happier (or sadder) than their wealth predicts?
- Did COVID-19 statistically change global happiness?
- Which countries improved or declined the most over a decade?
- Why does generosity barely correlate with happiness linearly — yet matters deeply?

---

## 🏗️ Project Architecture

```
global-happiness-decoder/
│
├── data/
│   ├── raw/                        # Original WHR datasets (2015–2024)
│   └── processed/                  # Cleaned & engineered datasets
│
├── src/
│   ├── data_pipeline.py            # Data loading, cleaning, preprocessing
│   ├── eda.py                      # 9 research-quality visualizations
│   ├── feature_engineering.py      # 20 new features across 4 groups
│   ├── train_models.py             # 4 models × 2 targets, cross-validation
│   ├── shap_explainer.py           # Feature importance & explainability
│   └── research_insights.py        # 5 key findings with statistical tests
│
├── models/                         # Saved trained models (.pkl)
│
├── notebooks/
│   ├── eda_outputs/                # EDA charts
│   ├── explainability_outputs/     # SHAP-style charts
│   └── research_outputs/           # Research summary charts
│
└── app/                            # Dash interactive dashboard (5 pages)
```

---

## 🔑 Key Findings

| # | Finding | Result |
|---|---------|--------|
| 1 | **GDP vs Social Support** | Social support (r=0.744) beats GDP (r=0.631) |
| 2 | **Happiness Anomalies** | GDP explains only 59.1% of happiness variance |
| 3 | **COVID-19 Impact** | Statistically significant shift (p=0.0003) |
| 4 | **Decade Shift** | Ivory Coast +1.425 · Lebanon -2.133 |
| 5 | **Generosity Paradox** | Weakest linear predictor (r=0.106) yet non-linear |

---

## 🤖 Machine Learning

| Model | CV R² | Test R² | MAE |
|-------|-------|---------|-----|
| Linear Regression | 0.9995 | 0.9995 | 0.0209 |
| Ridge Regression | 0.9995 | 0.9995 | 0.0209 |
| Random Forest | 0.9980 | 0.9990 | 0.0241 |
| **Gradient Boosting 🏆** | **0.9991** | **0.9996** | **0.0147** |

- **Dual targets:** Happiness Score + Ladder Score
- **Features:** 27 engineered features (time-series, ratios, relative comparisons, binary signals)

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.11 |
| Data | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn (GradientBoosting, RandomForest, Ridge) |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Dash, Dash Bootstrap Components |
| Statistics | SciPy (t-tests, Pearson correlation) |
| Data Source | World Happiness Report 2015–2024 (Kaggle) |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/global-happiness-decoder.git
cd global-happiness-decoder
```

### 2. Install dependencies
```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn plotly dash dash-bootstrap-components scipy statsmodels
```

### 3. Run the full pipeline
```bash
python src/data_pipeline.py
python src/feature_engineering.py
python src/train_models.py
python src/shap_explainer.py
python src/research_insights.py
```

### 4. Launch the dashboard
```bash
python app/dashboard.py
```

### 5. Open your browser
```
http://127.0.0.1:8050
```

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🌍 World Overview | Interactive choropleth map with year slider |
| 📊 Deep Dive | Trends, correlations, regional comparisons |
| 🤖 ML Predictor | Live happiness prediction with sliders |
| 🔍 Explainability | Feature importance & model performance |
| 🔬 Research Findings | All 5 research findings visualized |

---

## 📁 Data Source

- **World Happiness Report 2015–2024** — [Kaggle Dataset](https://www.kaggle.com/)
- Published annually by the UN Sustainable Development Solutions Network
- Based on Gallup World Poll data

---

## 👩‍💻 Author

**Sinali**
Data Science Student — SLIIT
[LinkedIn](https://www.linkedin.com/in/your-profile) · [GitHub](https://github.com/Sinali21)

---

## 📜 License

MIT License — feel free to use, share and build on this project.

---

*Built as a portfolio project to demonstrate end-to-end data science skills — from raw data to research insights to interactive dashboard.*
