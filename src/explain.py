"""
explain.py
----------
SHAP-based model explainability utilities.
Returns matplotlib figures that can be embedded directly in Streamlit.
"""

import pathlib
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

from src.predict import load_model, FEATURES

matplotlib.use("Agg")  # Non-interactive backend for Streamlit

ROOT      = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "student_dropout_data.csv"


def _get_explainer(model: XGBClassifier) -> shap.Explainer:
    """Build and return a SHAP TreeExplainer for the model."""
    return shap.TreeExplainer(model)


def get_shap_waterfall_figure(student: dict) -> plt.Figure:
    """Generate a SHAP waterfall plot for a single student prediction.

    Args:
        student: Dict of student feature values.

    Returns:
        A matplotlib Figure object ready for `st.pyplot()`.
    """
    model = load_model()
    explainer = _get_explainer(model)
    df = pd.DataFrame([student])[FEATURES]
    shap_values = explainer(df)

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap_values[0], max_display=10, show=False)
    fig = plt.gcf()
    return fig


def get_shap_summary_figure() -> plt.Figure:
    """Generate a SHAP summary (beeswarm) plot using the test split.

    Returns:
        A matplotlib Figure object.
    """
    model = load_model()
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    _, X_test = train_test_split(X, test_size=0.2, random_state=42)

    explainer = _get_explainer(model)
    shap_values = explainer(X_test)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    fig = plt.gcf()
    return fig
