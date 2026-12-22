
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from churn_prediction.data.splitting import split_data


def create_sample_data():
    return pd.DataFrame({
        'customerID': [f'C{i}' for i in range(100)],
        'tenure': list(range(100)),
        'MonthlyCharges': [50 + i for i in range(100)],
        'Contract': ['Month-to-month'] * 50 + ['One year'] * 50,
        'Churn': ['Yes'] * 25 + ['No'] * 75
    })


def test_split_data_returns_correct_dimensions():
    data = create_sample_data()

    X_train, X_test, y_train, y_test = split_data(data)

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_data_excludes_identifier_and_target_from_features():
    data = create_sample_data()

    X_train, X_test, y_train, y_test = split_data(data)

    assert 'customerID' not in X_train.columns
    assert 'Churn' not in X_train.columns
    assert 'customerID' not in X_test.columns
    assert 'Churn' not in X_test.columns

    assert list(X_train.columns) == ['tenure', 'MonthlyCharges', 'Contract']


def test_split_data_preserves_target_distribution():
    data = create_sample_data()

    X_train, X_test, y_train, y_test = split_data(data)

    original_distribution = data['Churn'].value_counts(normalize=True)
    train_distribution = y_train.value_counts(normalize=True)
    test_distribution = y_test.value_counts(normalize=True)

    pd.testing.assert_series_equal(
        original_distribution.sort_index(),
        train_distribution.sort_index(),
        check_names=False
    )

    pd.testing.assert_series_equal(
        original_distribution.sort_index(),
        test_distribution.sort_index(),
        check_names=False
    )


def test_split_data_is_reproducible():
    data = create_sample_data()

    first_split = split_data(data, random_state=42)
    second_split = split_data(data, random_state=42)

    for first, second in zip(first_split, second_split):
        if isinstance(first, pd.DataFrame):
            assert_frame_equal(first, second)
        else:
            assert_series_equal(first, second)


def test_split_data_has_no_overlapping_indices():
    data = create_sample_data()

    X_train, X_test, y_train, y_test = split_data(data)

    assert set(X_train.index).isdisjoint(set(X_test.index))
