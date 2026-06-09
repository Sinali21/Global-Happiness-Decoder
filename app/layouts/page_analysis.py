"""
============================================================
 Page 2 — Deep Dive Analysis
============================================================
 - Global trend over time
 - Correlation heatmap
 - Feature vs happiness scatter
 - Happiness tier distribution
============================================================
"""

import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, callback
import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "app"))
from dataloader import master, stats, YEARS, REGIONS, REGION_COLORS, CORE_FEATURES, TIER_COLORS


layout = dbc.Container([

    # Header
    dbc.Row([
        dbc.Col([
            html.H2("📊 Deep Dive Analysis", className="fw-bold mb-1"),
            html.P("Explore trends, correlations and feature relationships in depth",
                   className="text-muted"),
            html.Hr(),
        ])
    ]),

    # Controls
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.Label("🌍 Filter by Region", className="fw-semibold small"),
                            dcc.Dropdown(
                                id="region-filter",
                                options=[{"label": "All Regions", "value": "ALL"}] +
                                        [{"label": r, "value": r} for r in REGIONS],
                                value="ALL",
                                clearable=False,
                            ),
                        ], md=4),
                        dbc.Col([
                            html.Label("📌 Select Feature (X axis)", className="fw-semibold small"),
                            dcc.Dropdown(
                                id="feature-select",
                                options=[{"label": f, "value": f} for f in CORE_FEATURES],
                                value="GDP per capita",
                                clearable=False,
                            ),
                        ], md=4),
                        dbc.Col([
                            html.Label("📅 Year Range", className="fw-semibold small"),
                            dcc.RangeSlider(
                                id="year-range",
                                min=min(YEARS), max=max(YEARS),
                                value=[2015, 2024],
                                marks={y: str(y) for y in YEARS[::2]},
                                step=None,
                            ),
                        ], md=4),
                    ])
                ])
            ], className="shadow-sm border-0 mb-4", style={"borderRadius": "12px"})
        ])
    ]),

    # Trend chart
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("📈 Happiness Trend Over Time",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="trend-chart", style={"height": "380px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ])
    ], className="mb-4"),

    # Scatter + Heatmap
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🔍 Feature vs Happiness Scatter",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="scatter-chart", style={"height": "400px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=7),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🔥 Correlation Heatmap",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="corr-heatmap", style={"height": "400px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=5),
    ], className="mb-4"),

    # Tier distribution
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🎯 Happiness Tier Distribution by Year",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="tier-chart", style={"height": "340px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ])
    ], className="mb-4"),

], fluid=True, className="px-4 py-3")


# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────
@callback(
    Output("trend-chart",  "figure"),
    Output("scatter-chart","figure"),
    Output("corr-heatmap", "figure"),
    Output("tier-chart",   "figure"),
    Input("region-filter", "value"),
    Input("feature-select","value"),
    Input("year-range",    "value"),
)
def update_deep_dive(region, feature, year_range):
    # Filter data
    df = master[
        (master["Year"] >= year_range[0]) &
        (master["Year"] <= year_range[1])
    ].copy()

    if region != "ALL":
        df = df[df["Regional indicator"] == region]

    # ── Trend Chart ─────────────────────────────
    if region == "ALL":
        trend_data = stats[
            (stats["Year"] >= year_range[0]) &
            (stats["Year"] <= year_range[1])
        ]
        # Plot per region
        fig_trend = go.Figure()
        for reg, color in REGION_COLORS.items():
            rdf = master[
                (master["Regional indicator"] == reg) &
                (master["Year"] >= year_range[0]) &
                (master["Year"] <= year_range[1])
            ].groupby("Year")["Happiness score"].mean().reset_index()
            fig_trend.add_trace(go.Scatter(
                x=rdf["Year"], y=rdf["Happiness score"],
                name=reg, line=dict(color=color, width=1.5),
                mode="lines+markers", marker=dict(size=4),
            ))
        # Global average
        fig_trend.add_trace(go.Scatter(
            x=trend_data["Year"], y=trend_data["avg_happiness"],
            name="🌍 Global Average",
            line=dict(color="#000", width=3, dash="dash"),
            mode="lines+markers", marker=dict(size=6),
        ))
    else:
        rdf = df.groupby("Year")["Happiness score"].mean().reset_index()
        fig_trend = px.line(rdf, x="Year", y="Happiness score",
                            markers=True, title=f"Trend — {region}")

    # COVID band
    fig_trend.add_vrect(x0=2019.5, x1=2021.5,
                        fillcolor="#f44336", opacity=0.07,
                        annotation_text="COVID", annotation_position="top left")
    fig_trend.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(font=dict(size=9), orientation="v"),
        xaxis=dict(tickmode="linear", dtick=1),
    )

    # ── Scatter Chart ────────────────────────────
    df_scatter = df.dropna(subset=[feature, "Happiness score"])
    fig_scatter = px.scatter(
        df_scatter,
        x=feature, y="Happiness score",
        color="Regional indicator",
        color_discrete_map=REGION_COLORS,
        hover_name="Country",
        hover_data={"Year": True, feature: ":.3f",
                    "Happiness score": ":.2f"},
        trendline="ols",
        trendline_scope="overall",
        trendline_color_override="#333",
        opacity=0.65,
        size_max=8,
        title=f"{feature} vs Happiness Score",
    )
    fig_scatter.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(font=dict(size=8)),
    )

    # ── Correlation Heatmap ──────────────────────
    corr_cols = CORE_FEATURES + ["Happiness score", "Ladder score"]
    corr      = df[corr_cols].corr().round(2)
    fig_corr  = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=[c[:12] for c in corr.columns],
        y=[c[:12] for c in corr.index],
        colorscale="RdYlGn",
        zmin=-1, zmax=1,
        text=corr.values,
        texttemplate="%{text:.2f}",
        textfont={"size": 9},
        hoverongaps=False,
    ))
    fig_corr.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="white",
        xaxis=dict(tickfont=dict(size=8)),
        yaxis=dict(tickfont=dict(size=8)),
    )

    # ── Tier Distribution ────────────────────────
    tier_order = ["Very High", "High", "Medium", "Low"]
    tier_data  = (df.groupby(["Year", "happiness_tier"])
                  .size().reset_index(name="count"))

    fig_tier = go.Figure()
    for tier in tier_order:
        td = tier_data[tier_data["happiness_tier"] == tier]
        fig_tier.add_trace(go.Bar(
            x=td["Year"], y=td["count"],
            name=tier,
            marker_color=TIER_COLORS.get(tier, "#888"),
        ))
    fig_tier.update_layout(
        barmode="stack",
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.02, xanchor="right", x=1),
        xaxis=dict(tickmode="linear", dtick=1),
        yaxis_title="Number of Countries",
    )

    return fig_trend, fig_scatter, fig_corr, fig_tier
