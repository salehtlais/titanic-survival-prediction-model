"""
Titanic Survival Prediction - main entry point.

Loads train/test data, engineers features, trains and cross-validates
Logistic Regression and Random Forest, tunes the best model with
GridSearchCV, and writes predictions on test.csv to submission.csv.

Usage:
    python main.py
"""

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import pandas as pd

from src.features import add_features
from src.model import build_pipeline, cross_validate_models, tune_logistic_regression

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_PATH = Path(__file__).parent / "submission.csv"


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    train = add_features(train)
    test = add_features(test)

    X = train.drop("Survived", axis=1)
    y = train["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Cross-validating models...")
    cv_results = cross_validate_models(X, y)
    for name, scores in cv_results.items():
        print(f"  {name}: mean accuracy = {scores.mean():.4f}")

    print("\nTuning Logistic Regression with GridSearchCV...")
    grid = tune_logistic_regression(X_train, y_train)
    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV score: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    print("\nFinal evaluation on held-out test split:")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"  Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"\n{classification_report(y_test, y_pred)}")

    print("Refitting best model on all labeled data and predicting on test.csv...")
    final_model = build_pipeline(best_model.named_steps["model"])
    final_model.fit(X, y)
    test_predictions = final_model.predict(test)

    submission = pd.DataFrame(
        {"PassengerId": test["PassengerId"], "Survived": test_predictions}
    )
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved predictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
