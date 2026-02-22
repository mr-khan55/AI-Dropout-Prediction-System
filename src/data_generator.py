"""
data_generator.py
-----------------
Generates a synthetic student dropout dataset and saves it to
data/processed/student_dropout_data.csv.

Run:
    python -m src.data_generator
"""

import pathlib
import pandas as pd
import numpy as np

# Path to the project root (two levels up from this file)
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "data" / "processed" / "student_dropout_data.csv"


def generate(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic student dataset.

    Args:
        n: Number of student records to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with student features and a binary Dropout label.
    """
    rng = np.random.default_rng(seed)

    data = pd.DataFrame({
        "GPA":              np.round(rng.uniform(2.0, 9.5, n), 2),
        "Attendance":       rng.integers(40, 100, n),
        "Backlogs":         rng.integers(0, 6, n),
        "Stress_Level":     rng.integers(1, 10, n),
        "Sleep_Hours":      np.round(rng.uniform(3.0, 9.0, n), 1),
        "Family_Income":    rng.integers(5_000, 50_000, n),
        "Scholarship":      rng.choice([0, 1], n),
        "LMS_Logins":       rng.integers(1, 120, n),
        "Assignment_Delay": rng.integers(0, 15, n),
        "Peer_Score":       rng.integers(1, 10, n),
    })

    # Deterministic dropout rule (mirrors original domain logic)
    data["Dropout"] = (
        (data["GPA"] < 4) |
        (data["Attendance"] < 60) |
        (data["Stress_Level"] > 7) |
        (data["Family_Income"] < 10_000)
    ).astype(int)

    return data


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Dataset saved → {OUTPUT_PATH}  ({len(df):,} rows)")
