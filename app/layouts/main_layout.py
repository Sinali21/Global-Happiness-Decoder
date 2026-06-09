"""
============================================================
 Main Layout — Navbar + Page Router
============================================================
"""

import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, callback

NAVBAR = dbc.Navbar(
    dbc.Container([
        # Brand
        dbc.NavbarBrand([
            html.Span("🌍", style={"fontSize": "1.4rem", "marginRight": "8px"}),
            html.Span("Global Happiness Decoder",
                      className="fw-bold", style={"fontSize": "1.1rem"}),
        ], href="/", className="d-flex align-items-center"),

        dbc.NavbarToggler(id="navbar-toggler"),

        dbc.Collapse([
            dbc.Nav([
                dbc.NavItem(dbc.NavLink(
                    [html.I(className="fa fa-globe me-1"), "World Overview"],
                    href="/", active="exact",
                    className="fw-semibold"
                )),
                dbc.NavItem(dbc.NavLink(
                    [html.I(className="fa fa-chart-bar me-1"), "Deep Dive"],
                    href="/analysis", active="exact",
                    className="fw-semibold"
                )),
                dbc.NavItem(dbc.NavLink(
                    [html.I(className="fa fa-robot me-1"), "ML Predictor"],
                    href="/predictor", active="exact",
                    className="fw-semibold"
                )),
                dbc.NavItem(dbc.NavLink(
                    [html.I(className="fa fa-search me-1"), "Explainability"],
                    href="/explainability", active="exact",
                    className="fw-semibold"
                )),
                dbc.NavItem(dbc.NavLink(
                    [html.I(className="fa fa-flask me-1"), "Research"],
                    href="/research", active="exact",
                    className="fw-semibold"
                )),
            ], navbar=True, className="ms-auto gap-1"),
        ], id="navbar-collapse", navbar=True),
    ], fluid=True),
    color="dark",
    dark=True,
    sticky="top",
    className="shadow-sm mb-0",
    style={"borderBottom": "3px solid #2196F3"},
)


def create_layout():
    return html.Div([
        dcc.Location(id="url", refresh=False),
        NAVBAR,
        html.Div(id="page-content", style={"minHeight": "100vh",
                                            "backgroundColor": "#f0f2f5"}),
        html.Footer([
            dbc.Container([
                html.Hr(className="my-2"),
                html.P([
                    "🌍 Global Happiness Decoder  •  ",
                    html.Span("Built with Python, Dash & scikit-learn  •  ",
                              className="text-muted"),
                    html.Span("Data: World Happiness Report 2015–2024",
                              className="text-muted"),
                ], className="text-center text-muted small mb-2"),
            ])
        ], className="bg-white mt-4 py-2"),
    ])
