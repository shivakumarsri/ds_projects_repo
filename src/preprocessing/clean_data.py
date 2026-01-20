def clean_data(df):
    df = df.copy()
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df
