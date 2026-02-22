"""
tests/test_predict.py
---------------------
Unit tests for the prediction and counselling modules.
Run: pytest tests/ -v
"""

import pytest
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ── Counselling tests (no model needed) ───────────────────────────────────────
from src.counselling import get_counselling_plan


def test_high_risk_student_gets_multiple_actions():
    student = {
        "GPA": 2.0,
        "Attendance": 45,
        "Stress_Level": 9,
        "Family_Income": 8_000,
        "Sleep_Hours": 4.0,
        "Backlogs": 5,
        "Assignment_Delay": 12,
        "LMS_Logins": 3,
        "Peer_Score": 2,
    }
    actions = get_counselling_plan(student)
    assert len(actions) > 1, "High-risk student should receive multiple counselling actions"


def test_stable_student_gets_stable_action():
    student = {
        "GPA": 8.5,
        "Attendance": 95,
        "Stress_Level": 3,
        "Family_Income": 40_000,
        "Sleep_Hours": 8.0,
        "Backlogs": 0,
        "Assignment_Delay": 1,
        "LMS_Logins": 80,
        "Peer_Score": 8,
    }
    actions = get_counselling_plan(student)
    assert any("stable" in str(a).lower() for a in actions), \
        "Stable student should receive the stable monitoring recommendation"


def test_low_gpa_triggers_mentorship():
    student = {"GPA": 3.0, "Attendance": 80, "Stress_Level": 4,
                "Family_Income": 25_000, "Sleep_Hours": 7.0,
                "Backlogs": 0, "Assignment_Delay": 2, "LMS_Logins": 60, "Peer_Score": 6}
    actions = get_counselling_plan(student)
    messages = [str(a) for a in actions]
    assert any("mentorship" in m.lower() for m in messages), \
        "Low GPA should trigger academic mentorship recommendation"


def test_high_stress_triggers_mental_health():
    student = {"GPA": 7.0, "Attendance": 85, "Stress_Level": 9,
                "Family_Income": 25_000, "Sleep_Hours": 7.0,
                "Backlogs": 0, "Assignment_Delay": 2, "LMS_Logins": 60, "Peer_Score": 6}
    actions = get_counselling_plan(student)
    messages = [str(a) for a in actions]
    assert any("mental health" in m.lower() for m in messages), \
        "High stress should trigger mental health counselling"


# ── Prediction tests (require trained model) ──────────────────────────────────
from src.predict import predict_student


@pytest.mark.skipif(
    not (ROOT / "models" / "dropout_model.pkl").exists(),
    reason="Model not trained yet — run `python -m src.train` first",
)
def test_predict_returns_valid_risk_label():
    student = {
        "GPA": 6.5, "Attendance": 80, "Backlogs": 0, "Stress_Level": 4,
        "Sleep_Hours": 7.0, "Family_Income": 25_000, "Scholarship": 1,
        "LMS_Logins": 60, "Assignment_Delay": 2, "Peer_Score": 7,
    }
    label, prob = predict_student(student)
    assert label in {"LOW RISK", "MEDIUM RISK", "HIGH RISK"}
    assert 0.0 <= prob <= 1.0


@pytest.mark.skipif(
    not (ROOT / "models" / "dropout_model.pkl").exists(),
    reason="Model not trained yet — run `python -m src.train` first",
)
def test_high_risk_student_flagged():
    student = {
        "GPA": 2.0, "Attendance": 40, "Backlogs": 5, "Stress_Level": 9,
        "Sleep_Hours": 3.5, "Family_Income": 6_000, "Scholarship": 0,
        "LMS_Logins": 2, "Assignment_Delay": 20, "Peer_Score": 1,
    }
    label, prob = predict_student(student)
    assert label == "HIGH RISK", f"Expected HIGH RISK but got {label} (prob={prob:.2f})"
