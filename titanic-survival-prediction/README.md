# Titanic Survival Prediction

A machine learning project predicting passenger survival on the Titanic using the classic Kaggle dataset. Explores which passenger attributes (class, sex, age, family size, fare, etc.) were most associated with survival, engineers features from raw data, and trains/evaluates classification models.

## Project structure

```
titanic-survival-prediction/
├── data/
│   ├── train.csv          # labeled training data
│   └── test.csv           # unlabeled data for final predictions
├── notebooks/
│   └── Predicting_Titanic_Survivors.ipynb   # full EDA + modeling walkthrough
├── src/
│   ├── __init__.py
│   ├── features.py        # feature engineering (Title, AgeGroup)
│   ├── preprocessing.py    # preprocessing pipeline (imputation, encoding)
│   └── model.py            # model building, cross-validation, tuning
├── tests/
│   ├── __init__.py
│   ├── test_features.py
│   └── test_preprocessing.py
├── main.py                 # end-to-end training + submission script
├── requirements.txt
├── Makefile
└── .gitignore
```

## Setup

```bash
make install
```

## Run

```bash
make run
```

This loads `data/train.csv` and `data/test.csv`, engineers features, cross-validates Logistic Regression and Random Forest, tunes the best model with `GridSearchCV`, evaluates it, and writes predictions to `submission.csv`.

## Test

```bash
make test
```

## Results

| Model | Test accuracy | 5-fold CV mean accuracy |
|---|---|---|
| Logistic Regression | 0.810 | 0.819 |
| Random Forest | 0.805 | 0.790 |
| Logistic Regression (tuned) | — | 0.826 |

**Key findings:**
- `Sex`, `Pclass`, `Title`, and `AgeGroup` are the strongest predictors of survival, consistent with the historical "women and children first" evacuation pattern.
- Cross-validation shows Logistic Regression is the more reliable model — a single train/test split can favor Random Forest by chance, but averaged over 5 folds Logistic Regression is both higher-scoring and more stable.
- Hyperparameter tuning via `GridSearchCV` improved Logistic Regression only marginally (0.819 → 0.826), suggesting the current feature set is close to fully exploited by a linear model.

**Possible next steps:**
- Tune Random Forest hyperparameters for a fair comparison against the tuned Logistic Regression
- Engineer `FamilySize` (`SibSp` + `Parch` + 1) and `IsAlone` features
- Try gradient boosting (XGBoost/LightGBM) as a stronger non-linear baseline

## Notebook

For the full exploratory analysis, visualizations, and step-by-step reasoning behind each modeling decision, see [`notebooks/Predicting_Titanic_Survivors.ipynb`](notebooks/Predicting_Titanic_Survivors.ipynb).
