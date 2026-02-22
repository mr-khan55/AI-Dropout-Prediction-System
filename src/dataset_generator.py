import pandas as pd
import numpy as np

np.random.seed(42)
n = 1200

data = pd.DataFrame({
    'GPA': np.round(np.random.uniform(2.0, 9.5, n), 2),
    'Attendance': np.random.randint(40, 100, n),
    'Backlogs': np.random.randint(0, 6, n),
    'Stress_Level': np.random.randint(1, 10, n),
    'Sleep_Hours': np.round(np.random.uniform(3, 9, n), 1),
    'Family_Income': np.random.randint(5000, 50000, n),
    'Scholarship': np.random.choice([0,1], n),
    'LMS_Logins': np.random.randint(1, 120, n),
    'Assignment_Delay': np.random.randint(0, 15, n),
    'Peer_Score': np.random.randint(1, 10, n)
})

data['Dropout'] = (
    (data['GPA'] < 4) |
    (data['Attendance'] < 60) |
    (data['Stress_Level'] > 7) |
    (data['Family_Income'] < 10000)
).astype(int)

data.to_csv("student_dropout_data.csv", index=False)
print("Dataset Created Successfully!")
