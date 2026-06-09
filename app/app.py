"""
============================================================
 Global Happiness Decoder — Dash Dashboard
============================================================
 Step 8: Interactive Frontend Dashboard

 Run with:
   python app/app.py

 Then open: http://127.0.0.1:8050
============================================================
"""

import dash
import dash_bootstrap_components as dbc

# Initialize app with Bootstrap theme
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.FLATLY,
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css",
    ],
    suppress_callback_exceptions=True,
    title="Global Happiness Decoder",
)

server = app.server