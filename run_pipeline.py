import yaml
import joblib
import json
from sklearn.model_selection import train_test_split

from src.ingestion.load_data import load_data_from_config
from src.validation.schema_validation import validate_schema
from src.preprocessing.clean_data import clean_data
from src.preprocessing.feature_engineering import add_features
from src.eda.eda import run_eda
from src.modeling.train_logistic import train_model as train_lr
from src.modeling.train_random_forest import train_model as train_rf
from src.evaluation.evaluate import evaluate

CONFIG = "config/config.yaml"

with open(CONFIG) as f:
    config = yaml.safe_load(f)

TARGET = config["target_column"]
DROP_COLS = config["drop_columns"]

df = load_data_from_config(CONFIG)
validate_schema(df)

df = clean_data(df)
df = add_features(df)

df.to_csv(config["processed_data_path"], index=False)

run_eda(df)

X = df.drop([TARGET] + DROP_COLS, axis=1)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


lr = train_lr(X_train, y_train)
rf = train_rf(X_train, y_train)

lr_metrics = evaluate(lr, X_test, y_test)
rf_metrics = evaluate(rf, X_test, y_test)

comparison = {
    "LogisticRegression": lr_metrics,
    "RandomForest": rf_metrics
}

with open("reports/model_comparison.json", "w") as f:
    json.dump(comparison, f, indent=4)

print(" Model comparison saved to reports/model_comparison.json")

best_model = rf if rf_metrics["roc_auc"] > lr_metrics["roc_auc"] else lr

joblib.dump(best_model, "models/readmission_model.pkl")
print("Best model saved")
