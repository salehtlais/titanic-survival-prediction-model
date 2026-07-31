import pandas as pd
from sklearn.compose import ColumnTransformer

from src.preprocessing import build_preprocessor


def _sample_df():
    return pd.DataFrame(
        {
            "Age": [22, None, 26],
            "Sex": ["male", "female", "male"],
            "Embarked": ["S", "C", None],
            "Title": ["Mr", "Mrs", "Mr"],
            "AgeGroup": ["YoungAdult", "Adult", "YoungAdult"],
            "Fare": [7.25, 71.28, 8.05],
            "SibSp": [1, 1, 0],
            "Parch": [0, 0, 0],
        }
    )


def test_build_preprocessor_returns_column_transformer():
    preprocessor = build_preprocessor()
    assert isinstance(preprocessor, ColumnTransformer)


def test_preprocessor_fits_and_transforms_without_error():
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(_sample_df())
    # 3 rows in, 3 rows out, with missing values successfully imputed
    assert transformed.shape[0] == 3
