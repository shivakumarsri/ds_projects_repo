# 30-Day Hospital Readmission Risk Prediction

## Overview
This project is a **modular, production-oriented Machine Learning system** that predicts whether a patient will be readmitted to the hospital within **30 days of discharge**.

The focus of this project is on **clean pipeline design, model comparison, evaluation, and explainability**, rather than notebook-based experimentation.

---

## Business Problem
Unplanned hospital readmissions increase:
- Hospital operational costs
- Clinical workload
- Risk of regulatory penalties

Predicting high-risk patients at discharge enables hospitals to take **preventive actions** and improve patient care outcomes.

---

## Implemented Features

This project includes the following **implemented components**:

### Data Loading & Ingestion
- Loads historical hospital admission data from CSV
- Handles basic schema consistency
- Separates features and target variable

File: `load_data.py`

---

### Data Preprocessing
- Handles missing values
- Encodes categorical features
- Scales numerical features
- Prepares train/test datasets

Implemented within:
- `load_data.py`
- Training scripts

---

### Model Training
Two models are trained and saved for comparison:

- **Logistic Regression**
  - Acts as a baseline model
  - Provides interpretability

- **Random Forest Classifier**
  - Captures non-linear relationships
  - Used as the primary predictive model

Files:
- `train_logistic.py`
- `train_random_forest.py`

---

### Model Evaluation
Models are evaluated using **business-relevant classification metrics**:

- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion Matrix

Evaluation results allow direct comparison between models.

File: `evaluate.py`

---

### Model Explainability
To ensure transparency and trust in predictions:

- Feature importance analysis
- SHAP-based explanations for the Random Forest model

File: `shap_explain.py`

---

### Pipeline Orchestration
- A single pipeline script runs the full workflow:
  - Data loading
  - Model training
  - Evaluation
  - Explainability

File: `run_pipeline.py`

---

## Models Implemented
| Model               | Purpose             |
|---------------------|---------------------|
| Logistic Regression | Baseline comparison |
| Random Forest       | Primary model       |

---

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- SHAP

---

## Project Structure
DIABETICS_ENTERPRISE_PROJ/
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   │   └── health_readmission_dataset.csv
│   └── processed/
│       └── processed_data.csv
│
├── models/
│   └── readmission_model.pkl
│
├── reports/
│   ├── eda_insights.txt
│   ├── hospital_stay_vs_readmission.png
│   ├── model_comparison.json
│   └── shap_summary.png
│
├── src/
│   ├── api/
│   ├── eda/
│   ├── evaluation/
│   ├── explainability/
│   ├── ingestion/
│   ├── modeling/
│   ├── preprocessing/
│   └── validation/
│
├── run_pipeline.py
├── requirements.txt
└── README.md
