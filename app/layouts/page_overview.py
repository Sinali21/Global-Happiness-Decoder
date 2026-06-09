"""
============================================================
 Page 1 — World Overview
============================================================
 - KPI cards (global stats)
 - Choropleth world map with year slider
 - Top 10 / Bottom 10 countries bar chart
 - Regional happiness distribution
============================================================
"""

import plotly.express as px
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, callback
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "app"))
from dataloader import master, stats, YEARS, REGIONS, REGION_COLORS, TIER_COLORS


# ─────────────────────────────────────────────
#  KPI CARDS
# ─────────────────────────────────────────────
def make_kpi_card(title, value, icon, color, subtitle=""):
    return dbc.Card([
        dbc.CardBody([
            html.Div([
                html.I(className=f"fa {icon} fa-2x mb-2", style={"color": color}),
                html.H3(value, className="fw-bold mb-0", style={"color": color}),
                html.P(title, className="text-muted mb-0 small fw-semibold"),
                html.P(subtitle, className="text-muted mb-0",
                       style={"fontSize": "0.75rem"}) if subtitle else html.Div(),
            ], className="text-center")
        ])
    ], className="shadow-sm border-0 h-100",
       style={"borderRadius": "12px"})


# ─────────────────────────────────────────────
#  LAYOUT
# ─────────────────────────────────────────────
layout = dbc.Container([

    # Header
    dbc.Row([
        dbc.Col([
            html.H2("🌍 World Overview", className="fw-bold mb-1"),
            html.P("Explore global happiness patterns across 175 countries (2015–2024)",
                   className="text-muted"),
            html.Hr(),
        ])
    ]),

    # KPI Cards
    dbc.Row([
        dbc.Col(make_kpi_card("Countries Tracked", "175",
                              "fa-globe", "#2196F3", "Across 10 regions"), md=3),
        dbc.Col(make_kpi_card("Years of Data", "2015–2024",
                              "fa-calendar", "#4CAF50", "10 years"), md=3),
        dbc.Col(make_kpi_card("Global Avg Score", "5.47",
                              "fa-smile", "#FF9800", "Out of 10"), md=3),
        dbc.Col(make_kpi_card("Model Accuracy", "R² = 0.9996",
                              "fa-brain", "#9C27B0", "Gradient Boosting"), md=3),
    ], className="mb-4 g-3"),

    # Year Slider
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("📅 Select Year", className="fw-bold mb-3"),
                    dcc.Slider(
                        id="year-slider",
                        min=min(YEARS), max=max(YEARS),
                        value=2024,
                        marks={y: str(y) for y in YEARS},
                        step=None,
                        tooltip={"placement": "bottom"},
                        className="mb-2",
                    ),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ])
    ], className="mb-4"),

    # Choropleth Map
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🗺️ Global Happiness Map",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="choropleth-map", style={"height": "480px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ])
    ], className="mb-4"),

    # Top/Bottom + Regional
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("🏆 Top 10 & Bottom 10 Countries",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="top-bottom-chart", style={"height": "420px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=6),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H6("📊 Regional Distribution",
                                       className="fw-bold mb-0")),
                dbc.CardBody([
                    dcc.Graph(id="regional-bar", style={"height": "420px"}),
                ])
            ], className="shadow-sm border-0", style={"borderRadius": "12px"})
        ], md=6),
    ], className="mb-4"),

], fluid=True, className="px-4 py-3")


# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────
@callback(
    Output("choropleth-map",  "figure"),
    Output("top-bottom-chart","figure"),
    Output("regional-bar",    "figure"),
    Input("year-slider",      "value"),
)
def update_overview(year):
    df = master[master["Year"] == year].copy()

    # ── Choropleth ──────────────────────────────
    fig_map = px.choropleth(
        df,
        locations="Country",
        locationmode="country names",
        color="Happiness score",
        hover_name="Country",
        hover_data={
            "Happiness score": ":.2f",
            "GDP per capita":  ":.3f",
            "Social support":  ":.3f",
            "Regional indicator": True,
        },
        color_continuous_scale="RdYlGn",
        range_color=[2, 8],
        title=f"Happiness Score by Country ({year})",
    )
    fig_map.update_layout(
        margin=dict(l=0, r=0, t=40, b=0),
        coloraxis_colorbar=dict(title="Score"),
        paper_bgcolor="white",
        geo=dict(showframe=False, showcoastlines=True,
                 projection_type="natural earth"),
    )

    # ── Top/Bottom ──────────────────────────────
    df_sorted = df.sort_values("Happiness score", ascending=False)
    top10     = df_sorted.head(10)
    bot10     = df_sorted.tail(10)
    combined  = pd.concat([
        top10.assign(group="Top 10"),
        bot10.assign(group="Bottom 10"),
    ])

    fig_tb = px.bar(
        combined.sort_values("Happiness score"),
        x="Happiness score", y="Country",
        color="group",
        color_discrete_map={"Top 10": "#4CAF50", "Bottom 10": "#f44336"},
        orientation="h",
        text="Happiness score",
        title=f"Top 10 & Bottom 10 Countries ({year})",
    )
    fig_tb.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig_tb.update_layout(
        margin=dict(l=0, r=20, t=40, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend_title="Group",
        xaxis=dict(range=[0, 10]),
        showlegend=True,
    )

    # ── Regional Bar ────────────────────────────
    reg_avg = (df.groupby("Regional indicator")["Happiness score"]
               .mean().reset_index()
               .sort_values("Happiness score", ascending=True))
    reg_avg.columns = ["Region", "Avg Happiness"]

    fig_reg = px.bar(
        reg_avg,
        x="Avg Happiness", y="Region",
        orientation="h",
        color="Avg Happiness",
        color_continuous_scale="RdYlGn",
        range_color=[3, 7.5],
        text="Avg Happiness",
        title=f"Average Happiness by Region ({year})",
    )
    fig_reg.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig_reg.update_layout(
        margin=dict(l=0, r=20, t=40, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=False,
        xaxis=dict(range=[0, 8.5]),
        coloraxis_showscale=False,
    )

    return fig_map, fig_tb, fig_reg
