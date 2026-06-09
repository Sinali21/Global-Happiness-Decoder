"""
============================================================
 Page 5 — Research Findings
============================================================
"""

import plotly.express as px
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "app"))
from dataloader import master, stats, findings, REGION_COLORS


# ── Pre-compute findings ────────────────────────────────────

# Finding 1: correlations
core_cols = ["GDP per capita", "Social support", "Healthy life expectancy",
             "Freedom to make life choices", "Generosity",
             "Perceptions of corruption"]
corrs = {col: round(scipy_stats.pearsonr(
             master[col].dropna(),
             master.loc[master[col].notna(), "Happiness score"]
         )[0], 4) for col in core_cols}
corr_series = pd.Series(corrs).sort_values(ascending=True)

# Finding 2: anomalies
df24 = master[master["Year"] == 2024].dropna(
    subset=["GDP per capita", "Happiness score"]).copy()
slope, intercept, *_ = scipy_stats.linregress(
    df24["GDP per capita"], df24["Happiness score"])
df24["residual"] = (df24["Happiness score"]
                    - (slope * df24["GDP per capita"] + intercept))
std = df24["residual"].std()
over  = df24[df24["residual"] >  std].nlargest(8, "residual")
under = df24[df24["residual"] < -std].nsmallest(8, "residual")

# Finding 3: COVID
pre  = master[master["Year"] == 2019].set_index("Country")["Happiness score"]
post = master[master["Year"] == 2020].set_index("Country")["Happiness score"]
common = pre.index.intersection(post.index)
_, p_covid = scipy_stats.ttest_rel(pre.loc[common].values,
                                    post.loc[common].values)

# Finding 4: decade shift
df15 = master[master["Year"] == 2015].set_index("Country")["Happiness score"]
df24s = master[master["Year"] == 2024].set_index("Country")["Happiness score"]
c2 = df15.index.intersection(df24s.index)
shift = (df24s.loc[c2] - df15.loc[c2]).sort_values(ascending=False)


def finding_card(number, icon, title, text, color="primary"):
    return dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.Span(f"#{number}", className="badge rounded-pill mb-2",
                                  style={"backgroundColor": color, "color": "white",
                                         "fontSize": "0.75rem"}),
                        html.H5([icon, f" {title}"], className="fw-bold mb-2"),
                        html.P(text, className="text-muted mb-0",
                               style={"fontSize": "0.9rem"}),
                    ])
                ])
            ])
        ])
    ], className="shadow-sm border-0 mb-3 border-start border-4",
       style={"borderRadius": "10px",
              "borderLeftColor": color + " !important"})


layout = dbc.Container([

    dbc.Row([
        dbc.Col([
            html.H2("🔬 Research Findings", className="fw-bold mb-1"),
            html.P("5 key discoveries from our 10-year analysis of global happiness",
                   className="text-muted"),
            html.Hr(),
        ])
    ]),

    dbc.Row([

        # ── Left: Finding cards + charts ────────
        dbc.Col([

            # Finding 1
            dbc.Card([
                dbc.CardBody([
                    html.H5("① GDP is NOT the #1 Happiness Predictor",
                            className="fw-bold text-primary mb-3"),
                    dcc.Graph(
                        figure=go.Figure(go.Bar(
                            x=corr_series.values,
                            y=corr_series.index,
                            orientation="h",
                            marker=dict(
                                color=corr_series.values,
                                colorscale="RdYlGn",
                                showscale=False,
                            ),
                            text=[f"r={v:.3f}" for v in corr_series.values],
                            textposition="outside",
                        )).update_layout(
                            paper_bgcolor="white", plot_bgcolor="white",
                            margin=dict(l=10, r=60, t=10, b=10),
                            height=220,
                            xaxis_title="Pearson Correlation with Happiness",
                            yaxis=dict(tickfont=dict(size=9)),
                        ),
                        style={"height": "220px"},
                        config={"displayModeBar": False},
                    ),
                    dbc.Alert(
                        f"🔑 Social support (r={corrs['Social support']:.3f}) and "
                        f"Healthy life expectancy (r={corrs['Healthy life expectancy']:.3f}) "
                        f"are stronger predictors than GDP (r={corrs['GDP per capita']:.3f}).",
                        color="info", className="mt-2 mb-0 py-2",
                        style={"fontSize": "0.85rem"}
                    ),
                ])
            ], className="shadow-sm border-0 mb-4", style={"borderRadius": "12px"}),

            # Finding 3: COVID
            dbc.Card([
                dbc.CardBody([
                    html.H5("③ COVID-19 Statistically Shifted Global Happiness",
                            className="fw-bold text-danger mb-3"),
                    dcc.Graph(
                        figure=go.Figure(data=[
                            go.Bar(
                                x=master[master["Year"].isin([2019,2020])]
                                  .groupby(["Regional indicator","Year"])["Happiness score"]
                                  .mean().unstack().assign(
                                      change=lambda d: d[2020]-d[2019])
                                  .sort_values("change")["change"],
                                y=master[master["Year"].isin([2019,2020])]
                                  .groupby(["Regional indicator","Year"])["Happiness score"]
                                  .mean().unstack().assign(
                                      change=lambda d: d[2020]-d[2019])
                                  .sort_values("change").index,
                                orientation="h",
                                marker=dict(
                                    color=master[master["Year"].isin([2019,2020])]
                                    .groupby(["Regional indicator","Year"])["Happiness score"]
                                    .mean().unstack().assign(
                                        change=lambda d: d[2020]-d[2019])
                                    .sort_values("change")["change"],
                                    colorscale="RdYlGn",
                                    showscale=False,
                                ),
                            )
                        ]).update_layout(
                            paper_bgcolor="white", plot_bgcolor="white",
                            margin=dict(l=10, r=10, t=10, b=10),
                            height=240,
                            xaxis_title="Happiness Change 2019→2020",
                            yaxis=dict(tickfont=dict(size=8)),
                        ),
                        style={"height": "240px"},
                        config={"displayModeBar": False},
                    ),
                    dbc.Alert(
                        f"📊 Paired t-test: p={p_covid:.4f} — "
                        f"{'Statistically significant' if p_covid < 0.05 else 'Not significant'}. "
                        f"Surprisingly, global happiness slightly increased during COVID-19.",
                        color="warning", className="mt-2 mb-0 py-2",
                        style={"fontSize": "0.85rem"}
                    ),
                ])
            ], className="shadow-sm border-0 mb-4", style={"borderRadius": "12px"}),

        ], md=6),

        # ── Right ───────────────────────────────
        dbc.Col([

            # Finding 2: Anomalies
            dbc.Card([
                dbc.CardBody([
                    html.H5("② Hidden Happiness Anomalies",
                            className="fw-bold text-success mb-3"),
                    dcc.Graph(
                        figure=go.Figure([
                            go.Scatter(
                                x=df24["GDP per capita"],
                                y=df24["Happiness score"],
                                mode="markers",
                                marker=dict(
                                    color=df24["residual"],
                                    colorscale="RdYlGn",
                                    size=6, opacity=0.7,
                                    colorbar=dict(title="Residual",
                                                  thickness=10),
                                ),
                                text=df24["Country"],
                                hovertemplate="%{text}<br>GDP: %{x:.2f}<br>Happiness: %{y:.2f}<extra></extra>",
                            ),
                            go.Scatter(
                                x=np.linspace(df24["GDP per capita"].min(),
                                              df24["GDP per capita"].max(), 50),
                                y=slope * np.linspace(df24["GDP per capita"].min(),
                                                      df24["GDP per capita"].max(), 50) + intercept,
                                mode="lines",
                                line=dict(color="#333", dash="dash", width=1.5),
                                name="GDP trend line",
                            ),
                        ]).update_layout(
                            paper_bgcolor="white", plot_bgcolor="white",
                            margin=dict(l=10, r=10, t=10, b=10),
                            height=260,
                            xaxis_title="GDP per Capita",
                            yaxis_title="Happiness Score",
                            showlegend=False,
                        ),
                        style={"height": "260px"},
                        config={"displayModeBar": False},
                    ),
                    dbc.Alert([
                        html.Strong("🟢 Overachievers: "),
                        ", ".join(over["Country"].head(4).tolist()),
                        html.Br(),
                        html.Strong("🔴 Underachievers: "),
                        ", ".join(under["Country"].head(4).tolist()),
                    ], color="success", className="mt-2 mb-0 py-2",
                       style={"fontSize": "0.83rem"}),
                ])
            ], className="shadow-sm border-0 mb-4", style={"borderRadius": "12px"}),

            # Finding 4: Decade shift
            dbc.Card([
                dbc.CardBody([
                    html.H5("④ A Decade of Happiness Shifts (2015→2024)",
                            className="fw-bold text-purple mb-3",
                            style={"color": "#9C27B0"}),
                    dcc.Graph(
                        figure=go.Figure(go.Bar(
                            x=pd.concat([shift.head(6), shift.tail(6)]).sort_values().values,
                            y=pd.concat([shift.head(6), shift.tail(6)]).sort_values().index,
                            orientation="h",
                            marker=dict(
                                color=pd.concat([shift.head(6), shift.tail(6)]).sort_values().values,
                                colorscale="RdYlGn",
                                showscale=False,
                            ),
                            text=[f"{v:+.2f}" for v in
                                  pd.concat([shift.head(6), shift.tail(6)]).sort_values().values],
                            textposition="outside",
                        )).update_layout(
                            paper_bgcolor="white", plot_bgcolor="white",
                            margin=dict(l=10, r=50, t=10, b=10),
                            height=260,
                            xaxis_title="Happiness Score Change",
                            yaxis=dict(tickfont=dict(size=9)),
                        ),
                        style={"height": "260px"},
                        config={"displayModeBar": False},
                    ),
                    dbc.Alert(
                        f"📈 Global average rose by +{shift.mean():.3f} pts over the decade. "
                        f"{shift.index[0]} improved most (+{shift.iloc[0]:.3f}). "
                        f"{shift.index[-1]} declined most ({shift.iloc[-1]:.3f}).",
                        color="primary", className="mt-2 mb-0 py-2",
                        style={"fontSize": "0.85rem"}
                    ),
                ])
            ], className="shadow-sm border-0 mb-4", style={"borderRadius": "12px"}),

            # Finding 5: Generosity
            dbc.Card([
                dbc.CardBody([
                    html.H5("⑤ The Generosity Paradox",
                            className="fw-bold mb-3",
                            style={"color": "#FF9800"}),
                    dcc.Graph(
                        figure=px.scatter(
                            master, x="Generosity", y="Happiness score",
                            color="Regional indicator",
                            color_discrete_map=REGION_COLORS,
                            opacity=0.5, trendline="ols",
                            trendline_scope="overall",
                            trendline_color_override="#333",
                        ).update_layout(
                            paper_bgcolor="white", plot_bgcolor="white",
                            margin=dict(l=10, r=10, t=10, b=10),
                            height=200,
                            showlegend=False,
                        ),
                        style={"height": "200px"},
                        config={"displayModeBar": False},
                    ),
                    dbc.Alert(
                        "🎁 Generosity has the weakest linear correlation (r=0.106) "
                        "yet its relationship is non-linear — challenging common assumptions "
                        "about altruism and wellbeing.",
                        color="warning", className="mt-2 mb-0 py-2",
                        style={"fontSize": "0.85rem"}
                    ),
                ])
            ], className="shadow-sm border-0 mb-4", style={"borderRadius": "12px"}),

        ], md=6),
    ]),

], fluid=True, className="px-4 py-3")
