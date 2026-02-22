"""
train.py
--------
Trains an XGBoost classifier on the generated student dataset,
prints evaluation metrics, and saves the model to models/dropout_model.pkl.

Run:
    python -m src.train
"""

import pathlib
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

ROOT       = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH  = ROOT / "data" / "processed" / "student_dropout_data.csv"
MODEL_PATH = ROOT / "models" / "dropout_model.pkl"

FEATURES = [
    "GPA", "Attendance", "Backlogs", "Stress_Level", "Sleep_Hours",
    "Family_Income", "Scholarship", "LMS_Logins", "Assignment_Delay", "Peer_Score",
]
TARGET = "Dropout"


def train(data_path: pathlib.Path = DATA_PATH) -> XGBClassifier:
    """Train and return a fitted XGBoost model.

    Args:
        data_path: Path to the CSV dataset.

    Returns:
        A fitted XGBClassifier.
    """
    data = pd.read_csv(data_path)
    X, y = data[FEATURES], data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    print("=" * 50)
    print(f"Hold-out Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Dropout"]))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
    print(f"5-Fold CV F1      : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("=" * 50)

    return model


if __name__ == "__main__":
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    fitted_model = train()
    joblib.dump(fitted_model, MODEL_PATH)
    print(f"✅ Model saved → {MODEL_PATH}")
