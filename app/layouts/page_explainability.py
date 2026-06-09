"""
============================================================
 Page 4 — Model Explainability
============================================================
"""

import plotly.express as px
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, callback
import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "app"))
from dataloader import (
    master, features, imp_df, eval_df,
    happiness_model, happiness_scaler, happiness_features,
    CORE_FEATURES
)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import train_test_split


# Pre-compute test set once
df_clean  = features.dropna(subset=["Happiness score"]).copy()
X         = df_clean[happiness_features]
y         = df_clean["Happiness score"]
X_scaled  = pd.DataFrame(happiness_scaler.transform(X), columns=happiness_features)
_, X_test, _, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
y_pred_all = happiness_model.predict(X_scaled)


layout = dbc.Container([

    dbc.Row([
        dbc.Col([
            html.H2("🔍 Model Explainability", className="fw-bold mb-1"),
            html.P("Understand what drives our model's predictions",
                   className="text-muted"),
            html.Hr(),
        ])
    ]),

    # Model performance cards
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3("0.9996", className="fw-bold text-success text-center mb-0"),
                    html.P("Test R²", className="text-muted text-center small"),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3("0.0147", className="fw-bold text-primary text-center mb-0"),
                    html.P("Mean Abs Error", className="text-muted text-center small"),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3("0.0216", className="fw-bold text-info text-center mb-0"),
                    html.P("RMSE", className="text-muted text-center small"),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3("Gradient\nBoosting",
                            className="fw-bold text-warning text-center mb-0",
                            style={"fontSize": "1.1rem"}),
                    html.P("Best Model", className="text-muted text-center small"),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=3),
    ], className="mb-4 g-3"),

    # Feature importance + pred vs actual
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🏅 Feature Importance (Permutation)",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="feat-imp-chart", style={"height": "420px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=6),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🎯 Predicted vs Actual",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="pred-actual-chart", style={"height": "420px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=6),
    ], className="mb-4"),

    # Model comparison
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("📊 All Models Comparison",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="model-comparison", style={"height": "340px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ])
    ], className="mb-4"),

], fluid=True, className="px-4 py-3")


@callback(
    Output("feat-imp-chart",    "figure"),
    Output("pred-actual-chart", "figure"),
    Output("model-comparison",  "figure"),
    Input("feat-imp-chart",     "id"),   # dummy trigger on load
)
def update_explainability(_):

    # ── Feature Importance ───────────────────────
    top_imp = imp_df.sort_values("permutation_mean", ascending=True).tail(15)
    fig_imp = go.Figure(go.Bar(
        x=top_imp["permutation_mean"],
        y=top_imp["feature"],
        orientation="h",
        marker=dict(
            color=top_imp["permutation_mean"],
            colorscale="RdYlGn",
            showscale=False,
        ),
        error_x=dict(type="data", array=top_imp["permutation_std"].values,
                     visible=True),
        text=top_imp["permutation_mean"].round(4),
        textposition="outside",
    ))
    fig_imp.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=40, t=20, b=10),
        xaxis_title="Mean Permutation Importance",
        yaxis=dict(tickfont=dict(size=9)),
    )

    # ── Predicted vs Actual ──────────────────────
    residuals = np.abs(y.values - y_pred_all)
    fig_pa = go.Figure()
    fig_pa.add_trace(go.Scatter(
        x=y.values, y=y_pred_all,
        mode="markers",
        marker=dict(
            color=residuals,
            colorscale="RdYlGn_r",
            size=5, opacity=0.6,
            colorbar=dict(title="|Error|", thickness=12),
        ),
        hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
        name="Predictions",
    ))
    lims = [y.min() - 0.2, y.max() + 0.2]
    fig_pa.add_trace(go.Scatter(
        x=lims, y=lims,
        mode="lines",
        line=dict(color="#333", dash="dash", width=1.5),
        name="Perfect Prediction",
    ))
    fig_pa.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Actual Happiness Score",
        yaxis_title="Predicted Happiness Score",
        legend=dict(font=dict(size=9)),
    )

    # ── Model Comparison ────────────────────────
    target_filter = eval_df[eval_df["target"] == "Happiness score"]
    fig_comp = go.Figure()
    metrics  = ["cv_r2_mean", "test_r2"]
    colors   = ["#2196F3", "#4CAF50"]
    labels   = ["CV R²", "Test R²"]
    for metric, color, label in zip(metrics, colors, labels):
        fig_comp.add_trace(go.Bar(
            x=target_filter["model_name"],
            y=target_filter[metric],
            name=label,
            marker_color=color,
            opacity=0.85,
            text=target_filter[metric].round(4),
            textposition="outside",
        ))
    fig_comp.update_layout(
        barmode="group",
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis=dict(range=[0.98, 1.001], title="Score"),
        legend=dict(orientation="h", y=1.1),
    )

    return fig_imp, fig_pa, fig_comp
