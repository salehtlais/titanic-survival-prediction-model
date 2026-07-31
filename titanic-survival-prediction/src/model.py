"""Model building, training, and tuning for the Titanic dataset."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def get_models() -> dict:
    """Return the candidate models to compare."""
    return {
        "Logistic": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(random_state=42),
    }


def build_pipeline(model) -> Pipeline:
    """Wrap a model in the full preprocessing + model pipeline."""
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])


def cross_validate_models(X, y, cv: int = 5) -> dict:
    """Run cross-validation for each candidate model. Returns {name: scores array}."""
    results = {}
    for name, model in get_models().items():
        pipe = build_pipeline(model)
        results[name] = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    return results


def tune_logistic_regression(X_train, y_train, cv: int = 5) -> GridSearchCV:
    """Run GridSearchCV over Logistic Regression's C and solver."""
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    param_grid = {
        "model__C": np.logspace(-4, 4, 20),
        "model__solver": ["liblinear"],
    }
    grid = GridSearchCV(estimator=pipe, param_grid=param_grid, cv=cv, scoring="accuracy")
    grid.fit(X_train, y_train)
    return grid
