"""Preprocessing pipeline for the Titanic dataset.

Builds a scikit-learn ColumnTransformer that:
- Imputes missing Age with the median
- Imputes missing categorical values with the most frequent value, then one-hot encodes
- Passes numeric features through with median imputation
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

AGE_FEATURE = ["Age"]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title", "AgeGroup"]
NUMERIC_FEATURES = ["Fare", "SibSp", "Parch"]


def build_preprocessor() -> ColumnTransformer:
    """Return a fresh, unfitted ColumnTransformer for the Titanic feature set."""
    age_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    return ColumnTransformer(
        transformers=[
            ("age", age_transformer, AGE_FEATURE),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ]
    )
