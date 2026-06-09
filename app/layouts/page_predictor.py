"""
============================================================
 Page 3 — ML Predictor
============================================================
 - Input sliders for all 6 core features
 - Predict both Happiness Score & Ladder Score live
 - Gauge chart showing predicted score
 - Compare prediction to country average
============================================================
"""

import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, callback, State
import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "app"))
from dataloader import (
    master, features, happiness_model, happiness_scaler, happiness_features,
    ladder_model, ladder_scaler, ladder_features,
    COUNTRIES, CORE_FEATURES
)

# Feature ranges for sliders (from data)
RANGES = {f: (round(features[f].min(), 3), round(features[f].max(), 3))
          for f in CORE_FEATURES}
MEANS  = {f: round(features[f].mean(), 3) for f in CORE_FEATURES}

FEATURE_INFO = {
    "GDP per capita":              ("💰", "Economic wealth per person (log scale)"),
    "Social support":              ("🤝", "Having someone to count on in trouble"),
    "Healthy life expectancy":     ("❤️", "Average healthy years of life"),
    "Freedom to make life choices":("🕊️", "Satisfaction with freedom of choice"),
    "Generosity":                  ("🎁", "Charitable donations relative to GDP"),
    "Perceptions of corruption":   ("⚖️", "Perceived corruption in govt & business"),
}


def make_slider(feature):
    lo, hi = RANGES[feature]
    mean   = MEANS[feature]
    icon, desc = FEATURE_INFO[feature]
    step = round((hi - lo) / 100, 4)

    return dbc.Card([
        dbc.CardBody([
            html.Div([
                html.Span(icon, style={"fontSize": "1.3rem"}),
                html.Span(f" {feature}", className="fw-semibold ms-1"),
            ], className="mb-1"),
            html.P(desc, className="text-muted mb-2",
                   style={"fontSize": "0.78rem"}),
            dcc.Slider(
                id=f"slider-{feature.lower().replace(' ', '-').replace('(','').replace(',','')}",
                min=lo, max=hi,
                value=mean,
                step=step,
                marks=None,
                tooltip={"placement": "bottom",
                         "always_visible": True},
            ),
            html.Div([
                html.Small(f"Min: {lo}", className="text-muted"),
                html.Small(f"Max: {hi}", className="text-muted float-end"),
            ]),
        ])
    ], className="mb-3 shadow-sm border-0", style={"borderRadius": "10px"})


layout = dbc.Container([

    # Header
    dbc.Row([
        dbc.Col([
            html.H2("🤖 ML Happiness Predictor", className="fw-bold mb-1"),
            html.P("Adjust the sliders to predict happiness scores using our trained Gradient Boosting model",
                   className="text-muted"),
            html.Hr(),
        ])
    ]),

    dbc.Row([

        # ── Left: Input Sliders ──────────────────
        dbc.Col([
            html.H5("⚙️ Input Features", className="fw-bold mb-3"),

            # Country preset
            dbc.Card([
                dbc.CardBody([
                    html.Label("📌 Load a Country's Values (optional)",
                               className="fw-semibold small"),
                    dcc.Dropdown(
                        id="country-preset",
                        options=[{"label": c, "value": c} for c in COUNTRIES],
                        placeholder="Select a country to auto-fill...",
                        clearable=True,
                    ),
                    dcc.Dropdown(
                        id="preset-year",
                        options=[{"label": str(y), "value": y}
                                 for y in range(2015, 2025)],
                        value=2024,
                        clearable=False,
                        className="mt-2",
                    ),
                ])
            ], className="mb-3 shadow-sm border-0",
               style={"borderRadius": "10px"}),

            make_slider("GDP per capita"),
            make_slider("Social support"),
            make_slider("Healthy life expectancy"),
            make_slider("Freedom to make life choices"),
            make_slider("Generosity"),
            make_slider("Perceptions of corruption"),

        ], md=5),

        # ── Right: Prediction Output ─────────────
        dbc.Col([
            html.H5("📊 Prediction Results", className="fw-bold mb-3"),

            # Gauge charts
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(id="gauge-happiness",
                                      style={"height": "260px"},
                                      config={"displayModeBar": False}),
                        ])
                    ], className="shadow-sm border-0",
                       style={"borderRadius": "12px"})
                ], md=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(id="gauge-ladder",
                                      style={"height": "260px"},
                                      config={"displayModeBar": False}),
                        ])
                    ], className="shadow-sm border-0",
                       style={"borderRadius": "12px"})
                ], md=6),
            ], className="mb-3"),

            # Prediction summary card
            dbc.Card([
                dbc.CardBody([
                    html.H6("📋 Prediction Summary", className="fw-bold mb-3"),
                    html.Div(id="prediction-summary"),
                ])
            ], className="shadow-sm border-0 mb-3",
               style={"borderRadius": "12px"}),

            # Feature radar chart
            dbc.Card([
                dbc.CardBody([
                    html.H6("🕸️ Feature Profile vs Global Average",
                             className="fw-bold mb-2"),
                    dcc.Graph(id="radar-chart",
                              style={"height": "320px"},
                              config={"displayModeBar": False}),
                ])
            ], className="shadow-sm border-0",
               style={"borderRadius": "12px"}),

        ], md=7),
    ]),

], fluid=True, className="px-4 py-3")


# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────

# Slider IDs (must match make_slider IDs)
SLIDER_IDS = [
    "slider-gdp-per-capita",
    "slider-social-support",
    "slider-healthy-life-expectancy",
    "slider-freedom-to-make-life-choices",
    "slider-generosity",
    "slider-perceptions-of-corruption",
]


@callback(
    Output("slider-gdp-per-capita",                  "value"),
    Output("slider-social-support",                  "value"),
    Output("slider-healthy-life-expectancy",         "value"),
    Output("slider-freedom-to-make-life-choices",    "value"),
    Output("slider-generosity",                      "value"),
    Output("slider-perceptions-of-corruption",       "value"),
    Input("country-preset", "value"),
    Input("preset-year",    "value"),
    prevent_initial_call=True,
)
def load_country_preset(country, year):
    if not country:
        return [MEANS[f] for f in CORE_FEATURES]
    row = features[
        (features["Country"] == country) &
        (features["Year"] == year)
    ]
    if row.empty:
        row = features[features["Country"] == country].iloc[[-1]]
    vals = [round(row[f].values[0], 4) for f in CORE_FEATURES]
    return vals


@callback(
    Output("gauge-happiness",      "figure"),
    Output("gauge-ladder",         "figure"),
    Output("prediction-summary",   "children"),
    Output("radar-chart",          "figure"),
    Input("slider-gdp-per-capita",               "value"),
    Input("slider-social-support",               "value"),
    Input("slider-healthy-life-expectancy",      "value"),
    Input("slider-freedom-to-make-life-choices", "value"),
    Input("slider-generosity",                   "value"),
    Input("slider-perceptions-of-corruption",    "value"),
)
def update_prediction(gdp, social, health, freedom, generosity, corruption):
    values = [gdp, social, health, freedom, generosity, corruption]

    # Build full feature vector (27 features expected by model)
    feature_dict = dict(zip(CORE_FEATURES, values))

    # Engineered features from the values
    feature_dict["wealth_health_index"]  = gdp * (health / 100)
    feature_dict["social_freedom_index"] = social * freedom
    feature_dict["corruption_inv"]       = 1 - corruption
    feature_dict["year_normalized"]      = 1.0   # assume latest year
    feature_dict["log_gdp"]              = np.log1p(gdp)
    feature_dict["wellbeing_index"]      = (social + freedom + (1-corruption) + generosity) / 4
    feature_dict["freedom_corruption_gap"] = freedom - corruption
    feature_dict["gdp_social_ratio"]     = gdp / (social + 1e-9)

    # Relative features (use global averages as baseline)
    feature_dict["regional_happiness_gap"] = 0.0
    feature_dict["global_happiness_gap"]   = 0.0
    feature_dict["regional_gdp_gap"]       = gdp - master["GDP per capita"].mean()
    feature_dict["regional_rank"]          = 50
    feature_dict["is_improving"]           = 1
    feature_dict["is_top_quartile"]        = 0
    feature_dict["is_high_gdp"]            = 1 if gdp > master["GDP per capita"].median() else 0
    feature_dict["is_covid_year"]          = 0
    feature_dict["is_western"]             = 0
    feature_dict["happiness_momentum"]     = 0.0
    feature_dict["gdp_growth_yoy"]         = 0.0
    feature_dict["rank_trend_3yr"]         = 0.0
    feature_dict["region_encoded"]         = 5

    # Build input array
    X = pd.DataFrame([feature_dict])[happiness_features]
    X_scaled = happiness_scaler.transform(X)

    # Predict
    pred_happiness = round(float(happiness_model.predict(X_scaled)[0]), 3)
    pred_ladder    = round(float(ladder_model.predict(
        ladder_scaler.transform(X))[0]), 3)

    # Clamp to valid range
    pred_happiness = max(1.0, min(10.0, pred_happiness))
    pred_ladder    = max(1.0, min(10.0, pred_ladder))

    # ── Gauge: Happiness Score ───────────────────
    def make_gauge(value, title, color):
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=value,
            delta={"reference": 5.47, "valueformat": ".2f"},
            title={"text": title, "font": {"size": 13}},
            number={"font": {"size": 28, "color": color}},
            gauge={
                "axis": {"range": [0, 10], "tickwidth": 1},
                "bar":  {"color": color, "thickness": 0.25},
                "bgcolor": "white",
                "steps": [
                    {"range": [0,   4],   "color": "#ffebee"},
                    {"range": [4,   5.5], "color": "#fff9c4"},
                    {"range": [5.5, 6.5], "color": "#e8f5e9"},
                    {"range": [6.5, 10],  "color": "#c8e6c9"},
                ],
                "threshold": {
                    "line": {"color": "#333", "width": 2},
                    "thickness": 0.75,
                    "value": 5.47,
                },
            },
        ))
        fig.update_layout(
            margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor="white",
            height=240,
        )
        return fig

    color_h = "#4CAF50" if pred_happiness >= 5.5 else (
              "#FF9800" if pred_happiness >= 4.0 else "#f44336")
    color_l = "#2196F3" if pred_ladder >= 5.5 else (
              "#FF9800" if pred_ladder >= 4.0 else "#f44336")

    fig_h = make_gauge(pred_happiness, "Predicted Happiness Score", color_h)
    fig_l = make_gauge(pred_ladder,    "Predicted Ladder Score",    color_l)

    # ── Summary Cards ───────────────────────────
    global_avg = 5.47
    diff       = pred_happiness - global_avg
    diff_color = "success" if diff >= 0 else "danger"
    diff_text  = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"

    tier = ("Very High" if pred_happiness >= 6.5 else
            "High"      if pred_happiness >= 5.5 else
            "Medium"    if pred_happiness >= 4.0 else "Low")

    tier_colors = {"Very High": "success", "High": "info",
                   "Medium": "warning", "Low": "danger"}

    summary = dbc.Row([
        dbc.Col([
            html.Div([
                html.H4(f"{pred_happiness:.3f}", className="fw-bold mb-0 text-primary"),
                html.Small("Happiness Score", className="text-muted"),
            ], className="text-center")
        ], md=3),
        dbc.Col([
            html.Div([
                html.H4(f"{pred_ladder:.3f}", className="fw-bold mb-0 text-info"),
                html.Small("Ladder Score", className="text-muted"),
            ], className="text-center")
        ], md=3),
        dbc.Col([
            html.Div([
                html.H4(diff_text,
                        className=f"fw-bold mb-0 text-{diff_color}"),
                html.Small("vs Global Avg", className="text-muted"),
            ], className="text-center")
        ], md=3),
        dbc.Col([
            html.Div([
                dbc.Badge(tier, color=tier_colors[tier],
                          className="fs-6 px-3 py-2"),
                html.Br(),
                html.Small("Happiness Tier", className="text-muted"),
            ], className="text-center")
        ], md=3),
    ])

    # ── Radar Chart ─────────────────────────────
    global_means = [MEANS[f] for f in CORE_FEATURES]
    norm_vals    = [(v - RANGES[f][0]) / (RANGES[f][1] - RANGES[f][0] + 1e-9)
                    for f, v in zip(CORE_FEATURES, values)]
    norm_means   = [(m - RANGES[f][0]) / (RANGES[f][1] - RANGES[f][0] + 1e-9)
                    for f, m in zip(CORE_FEATURES, global_means)]

    labels = ["GDP", "Social", "Health", "Freedom", "Generosity", "Low Corruption"]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=norm_vals + [norm_vals[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name="Your Input",
        line_color="#2196F3",
        fillcolor="rgba(33,150,243,0.2)",
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=norm_means + [norm_means[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name="Global Average",
        line_color="#FF9800",
        fillcolor="rgba(255,152,0,0.15)",
        line_dash="dash",
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        legend=dict(orientation="h", y=-0.15),
        margin=dict(l=30, r=30, t=20, b=40),
        paper_bgcolor="white",
    )

    return fig_h, fig_l, summary, fig_radar
