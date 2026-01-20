def add_features(df):
    df = df.copy()
    df["metabolic_risk"] = df["bmi"] * df["glucose_level"]
    return df
