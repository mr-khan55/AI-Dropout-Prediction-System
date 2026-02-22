"""
counselling.py
--------------
Rule-based counselling engine.
Maps student risk factors to actionable recommendations.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class CounsellingAction:
    icon: str
    message: str

    def __str__(self) -> str:
        return f"{self.icon} {self.message}"


# ── Rule definitions ──────────────────────────────────────────────────────────
# Each rule is a (condition_fn, CounsellingAction) pair.
# Rules are evaluated in order; all matching rules are returned.

_RULES: list[tuple] = [
    (
        lambda s: s.get("GPA", 10) < 4,
        CounsellingAction("📘", "Academic mentorship & remedial classes"),
    ),
    (
        lambda s: s.get("Stress_Level", 0) > 7,
        CounsellingAction("🧠", "Mental health counselling & stress management"),
    ),
    (
        lambda s: s.get("Family_Income", 999_999) < 10_000,
        CounsellingAction("💰", "Financial aid & scholarship support"),
    ),
    (
        lambda s: s.get("Attendance", 100) < 60,
        CounsellingAction("📊", "Attendance monitoring & parental alert"),
    ),
    (
        lambda s: s.get("Sleep_Hours", 8) < 5,
        CounsellingAction("😴", "Sleep hygiene counselling"),
    ),
    (
        lambda s: s.get("Backlogs", 0) >= 4,
        CounsellingAction("📝", "Backlog clearance program & extra tutorials"),
    ),
    (
        lambda s: s.get("Assignment_Delay", 0) > 10,
        CounsellingAction("⏰", "Time management & assignment tracking support"),
    ),
    (
        lambda s: s.get("LMS_Logins", 100) < 10,
        CounsellingAction("💻", "LMS engagement program & digital skills support"),
    ),
    (
        lambda s: s.get("Peer_Score", 10) < 3,
        CounsellingAction("🤝", "Peer mentoring & social integration activities"),
    ),
]

_STABLE_ACTION = CounsellingAction("✅", "Student is stable — regular monitoring suggested")


def get_counselling_plan(student: dict) -> list[CounsellingAction]:
    """Return a list of counselling actions for a given student.

    Args:
        student: Dict of student feature values.

    Returns:
        List of CounsellingAction objects. Never empty.
    """
    actions = [action for condition, action in _RULES if condition(student)]
    return actions if actions else [_STABLE_ACTION]
