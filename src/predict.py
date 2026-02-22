"""
predict.py
----------
Loads the pre-trained model and exposes a clean prediction API.
The app should use this module — never retrain the model at runtime.
"""

import pathlib
import functools
import pandas as pd
import joblib
from xgboost import XGBClassifier

ROOT       = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "dropout_model.pkl"

FEATURES = [
    "GPA", "Attendance", "Backlogs", "Stress_Level", "Sleep_Hours",
    "Family_Income", "Scholarship", "LMS_Logins", "Assignment_Delay", "Peer_Score",
]


@functools.lru_cache(maxsize=1)
def load_model() -> XGBClassifier:
    """Load and cache the trained model from disk.

    Raises:
        FileNotFoundError: If the model file doesn't exist yet.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run `python -m src.train` first to train and save the model."
        )
    return joblib.load(MODEL_PATH)


def predict_student(student: dict) -> tuple[str, float]:
    """Predict dropout risk for a single student.

    Args:
        student: A dict with keys matching FEATURES.

    Returns:
        (risk_label, probability) where risk_label is one of
        'LOW RISK', 'MEDIUM RISK', or 'HIGH RISK'.
    """
    model = load_model()
    df = pd.DataFrame([student])[FEATURES]
    probability = float(model.predict_proba(df)[0][1])

    if probability < 0.40:
        risk_label = "LOW RISK"
    elif probability < 0.70:
        risk_label = "MEDIUM RISK"
    else:
        risk_label = "HIGH RISK"

    return risk_label, probability


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Run predictions on a batch DataFrame.

    Args:
        df: DataFrame containing at least the FEATURES columns.

    Returns:
        Input DataFrame with added 'Dropout_Probability' and 'Risk_Level' columns.
    """
    model = load_model()
    probs = model.predict_proba(df[FEATURES])[:, 1]
    result = df.copy()
    result["Dropout_Probability"] = probs.round(3)
    result["Risk_Level"] = [
        "LOW RISK" if p < 0.40 else "MEDIUM RISK" if p < 0.70 else "HIGH RISK"
        for p in probs
    ]
    return result
