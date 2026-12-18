import pandas as pd

def clean_data(data):
    cleaned_data = data.copy()

    categorical_cols = cleaned_data.select_dtypes(
        include=['object', 'string']
    ).columns

    cleaned_data[categorical_cols] = (
        cleaned_data[categorical_cols]
        .apply(lambda col: col.str.strip())
        .replace('', pd.NA)
    )

    cleaned_data['TotalCharges'] = pd.to_numeric(
        cleaned_data['TotalCharges'],
        errors='coerce'
    )

    return cleaned_data