EXPECTED_COLUMNS = [
    "age",
    "bmi",
    "glucose_level",
    "blood_pressure",
    "insulin",
    "hospital_stay_days",
    "readmitted_30_days"
]

def validate_schema(df):
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
