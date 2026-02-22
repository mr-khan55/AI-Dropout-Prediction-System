# AI-Based Dropout Prediction & Counselling System

An ML-powered web application that predicts student dropout risk using **XGBoost** and provides personalised counselling recommendations via a **Streamlit** dashboard.

---

## 📁 Project Structure

```
AI-Dropout-Prediction-System/
├── data/
│   ├── raw/                        # Raw source data (if any)
│   └── processed/
│       └── student_dropout_data.csv
├── models/
│   └── dropout_model.pkl           # Saved trained model
├── src/                            # Core logic
│   ├── __init__.py
│   ├── data_generator.py           # Synthetic dataset generator
│   ├── train.py                    # Model training & saving
│   ├── predict.py                  # Prediction API (single & batch)
│   ├── counselling.py              # Rule-based counselling engine
│   └── explain.py                  # SHAP explainability
├── app/
│   └── streamlit_app.py            # Streamlit web UI
├── tests/
│   └── test_predict.py             # pytest unit tests
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Create & activate virtual environment
```bash
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python -m src.data_generator
```

### 4. Train & save the model
```bash
python -m src.train
```

### 5. Launch the web app
```bash
streamlit run app/streamlit_app.py
```

### 6. (Optional) Run unit tests
```bash
pytest tests/ -v
```

---

## 🧠 Features

| Feature | Description |
|---|---|
| **Individual Prediction** | Adjust sliders → instant risk assessment |
| **Batch Prediction** | Upload a CSV → download results |
| **SHAP Explanations** | Per-student waterfall plots showing feature contributions |
| **Counselling Engine** | 9-rule engine covering academic, financial, and personal factors |
| **Pre-trained Model** | App loads saved model — no retraining on startup |

## 🛠️ Tech Stack

- **ML**: XGBoost, scikit-learn
- **Explainability**: SHAP
- **UI**: Streamlit
- **Data**: pandas, numpy
- **Testing**: pytest