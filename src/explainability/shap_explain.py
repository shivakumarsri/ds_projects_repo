import shap
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api.schema import FEATURE_COLUMNS

def get_explainer(model, X):
    
    if isinstance(model, Pipeline):
        estimator = model.steps[-1][1]
    else:
        estimator = model

    if isinstance(estimator, LogisticRegression):
        return shap.LinearExplainer(estimator, X)

    else:
        return shap.TreeExplainer(estimator)

def generate_shap_summary(model, X):
    explainer = get_explainer(model, X)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_to_plot = shap_values[1]
    else:
        shap_to_plot = shap_values

    shap.summary_plot(
        shap_to_plot,
        X,
        show=False
    )
    plt.savefig("reports/shap_summary.png")
    plt.close()

if __name__ == "__main__":
    df = pd.read_csv("data/processed/processed_data.csv")
    X = df[FEATURE_COLUMNS]

    model = joblib.load("models/readmission_model.pkl")

    generate_shap_summary(model, X)
