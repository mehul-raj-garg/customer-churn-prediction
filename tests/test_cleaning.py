
import pandas as pd

from churn_prediction.data.cleaning import clean_data


def test_clean_data_strips_categorical_whitespace():
    data = pd.DataFrame({
        'Contract': [' Month-to-month ', ' One year '],
        'PaymentMethod': [' Electronic check ', ' Mailed check '],
        'TotalCharges': ['100.5', '200.0']
    })

    cleaned = clean_data(data)

    assert cleaned['Contract'].tolist() == [
        'Month-to-month', 'One year'
    ]
    assert cleaned['PaymentMethod'].tolist() == [
        'Electronic check', 'Mailed check'
    ]


def test_clean_data_converts_total_charges_to_numeric():
    data = pd.DataFrame({
        'TotalCharges': ['100.5', '200', ' ']
    })

    cleaned = clean_data(data)

    assert pd.api.types.is_numeric_dtype(
        cleaned['TotalCharges']
    )
    assert cleaned['TotalCharges'].iloc[0] == 100.5
    assert cleaned['TotalCharges'].iloc[1] == 200.0
    assert pd.isna(cleaned['TotalCharges'].iloc[2])


def test_clean_data_preserves_original_dataframe():
    data = pd.DataFrame({
        'Contract': [' Month-to-month ', ' One year '],
        'TotalCharges': ['100.5', '200.0']
    })

    original = data.copy(deep=True)

    clean_data(data)

    pd.testing.assert_frame_equal(data, original)


def test_clean_data_preserves_dataframe_shape():
    data = pd.DataFrame({
        'Contract': [' Month-to-month ', ' One year '],
        'TotalCharges': ['100.5', '200.0']
    })

    cleaned = clean_data(data)

    assert cleaned.shape == data.shape
