
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from churn_prediction.features.preprocessing import (
    create_numerical_pipeline,
    create_categorical_pipeline,
    create_model_pipeline
)


def test_numerical_pipeline_imputes_missing_values():
    data = pd.DataFrame({
        'tenure': [1.0, 2.0, np.nan, 100.0]
    })

    pipeline = create_numerical_pipeline()
    transformed = pipeline.fit_transform(data)

    assert np.isfinite(transformed).all()
    assert pipeline.named_steps['imputer'].statistics_[0] == 2.0


def test_numerical_pipeline_scales_features():
    data = pd.DataFrame({
        'tenure': [1.0, 2.0, 3.0, 4.0]
    })

    pipeline = create_numerical_pipeline()
    transformed = pipeline.fit_transform(data)

    assert np.isclose(transformed.mean(), 0.0)
    assert np.isclose(transformed.std(), 1.0)


def test_categorical_pipeline_imputes_missing_values():
    data = pd.DataFrame({
        'Contract': ['Month-to-month', 'Month-to-month',
                     'One year', None]
    })

    pipeline = create_categorical_pipeline()
    transformed = pipeline.fit_transform(data)

    assert np.isfinite(transformed).all()
    assert (
        pipeline.named_steps['imputer'].statistics_[0]
        == 'Month-to-month'
    )


def test_categorical_pipeline_encodes_categories():
    data = pd.DataFrame({
        'Contract': ['Month-to-month', 'One year',
                     'Month-to-month', 'One year']
    })

    pipeline = create_categorical_pipeline()
    transformed = pipeline.fit_transform(data)

    # Binary encoding with drop='if_binary' produces one column.
    assert transformed.shape == (4, 1)
    assert set(np.unique(transformed)).issubset({0.0, 1.0})


def test_categorical_pipeline_handles_unknown_categories():
    train_data = pd.DataFrame({
        'Contract': ['Month-to-month', 'One year',
                     'Month-to-month', 'One year']
    })

    test_data = pd.DataFrame({
        'Contract': ['Two year']
    })

    pipeline = create_categorical_pipeline()
    pipeline.fit(train_data)

    transformed = pipeline.transform(test_data)

    assert transformed.shape == (1, 1)
    assert np.isfinite(transformed).all()


def test_combined_model_pipeline_fits_and_predicts():
    data = pd.DataFrame({
        'tenure': [1, 2, 3, 4, 5, 6, 7, 8],
        'Contract': [
            'Month-to-month', 'Month-to-month',
            'Month-to-month', 'Month-to-month',
            'One year', 'One year', 'One year', 'One year'
        ]
    })

    target = pd.Series([
        'Yes', 'Yes', 'Yes', 'No',
        'No', 'No', 'No', 'No'
    ])

    model_pipeline = create_model_pipeline(
        create_numerical_pipeline(),
        ['tenure'],
        create_categorical_pipeline(),
        ['Contract'],
        LogisticRegression(random_state=42)
    )

    model_pipeline.fit(data, target)

    predictions = model_pipeline.predict(data)
    probabilities = model_pipeline.predict_proba(data)

    assert len(predictions) == len(data)
    assert probabilities.shape == (len(data), 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
