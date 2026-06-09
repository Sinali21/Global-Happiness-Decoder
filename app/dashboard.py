"""
============================================================
 Global Happiness Decoder — Main Entry Point
============================================================

 HOW TO RUN:
   python app/run.py

 Then open your browser at:
   http://127.0.0.1:8050

============================================================
"""

import sys
from pathlib import Path

# Add app directory to path
APP_DIR = Path(__file__).resolve().parent
ROOT    = APP_DIR.parent
sys.path.append(str(APP_DIR))
sys.path.append(str(ROOT))

from app import app
import dash_bootstrap_components as dbc
from dash import Input, Output, html
from layouts.main_layout import create_layout
from layouts import (
    page_overview,
    page_analysis,
    page_predictor,
    page_explainability,
    page_research,
)

# Set the app layout
app.layout = create_layout()


# ─────────────────────────────────────────────
#  PAGE ROUTING
# ─────────────────────────────────────────────
@app.callback(
    Output("page-content", "children"),
    Input("url", "pathname"),
)
def display_page(pathname):
    routes = {
        "/":               page_overview.layout,
        "/analysis":       page_analysis.layout,
        "/predictor":      page_predictor.layout,
        "/explainability": page_explainability.layout,
        "/research":       page_research.layout,
    }
    return routes.get(pathname, page_overview.layout)


# ─────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  🌍 Global Happiness Decoder Dashboard")
    print("=" * 55)
    print("  🚀 Starting server...")
    print("  📊 Open your browser at: http://127.0.0.1:8050")
    print("  🛑 Press Ctrl+C to stop")
    print("=" * 55 + "\n")

    app.run(debug=True, host="127.0.0.1", port=8050)