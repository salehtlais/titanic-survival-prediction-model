# Titanic Survival Prediction

## Objective

The objective of this project is to build a Machine Learning model that predicts whether a passenger survived the Titanic disaster using passenger information such as age, gender, passenger class, fare, and family-related features.

The project demonstrates a complete Machine Learning workflow, including data exploration, preprocessing, feature engineering, model training, evaluation, and prediction.

---

## Problem Statement

The Titanic dataset contains information about passengers who were aboard the RMS Titanic. The goal is to build a classification model that predicts passenger survival.

This is a binary classification problem:

* 0: Passenger did not survive
* 1: Passenger survived

The challenge is to identify patterns in passenger data that influence survival probability.

---

## Tech Stack

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

### Machine Learning Techniques

* Exploratory Data Analysis (EDA)
* Data Cleaning
* Feature Engineering
* Data Preprocessing
* Logistic Regression
* Random Forest Classifier
* Support Vector Machine (SVM)
* Cross-validation
* Hyperparameter Tuning
* Model Evaluation

---

## Project Structure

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

Project workflow:

1. Data Collection
2. Exploratory Data Analysis
3. Data Cleaning
4. Feature Engineering
5. Data Preprocessing
6. Model Training
7. Model Comparison
8. Hyperparameter Optimization
9. Model Evaluation
10. Saving the Final Model

---

## How to Run

### Clone the repository

```bash
git clone https://github.com/your-username/Predicting-Titanic-Survivors.git
```

### Navigate to the project folder

```bash
cd Predicting-Titanic-Survivors
```

### Create a virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

```bash
jupyter notebook
```

Open:

```
notebooks/Predicting_Titanic_Survivors.ipynb
```

---

## Example

Example input:

| Feature         | Value  |
| --------------- | ------ |
| Passenger Class | 1      |
| Sex             | Female |
| Age             | 25     |
| Fare            | 80     |
| Family Size     | 2      |

Example output:

```
Prediction: Survived
Survival Probability: 92%
```

---

## Pattern Placeholder

The project follows a standard Machine Learning pipeline:

```
Dataset
   |
   ↓
Exploratory Data Analysis
   |
   ↓
Data Cleaning
   |
   ↓
Feature Engineering
   |
   ↓
Data Preprocessing
   |
   ↓
Model Training
   |
   ↓
Model Evaluation
   |
   ↓
Prediction
```

---

## Tests

The model was evaluated using:

* Accuracy Score
* Precision
* Recall
* F1-score
* Confusion Matrix
* Cross-validation

Example:

```
Accuracy: 84%

Classification Report:

              precision    recall    f1-score

Not Survived      0.85      0.88       0.86
Survived          0.82      0.78       0.80
```

---

## Key Takeaways

Through this project, I learned:

* How to perform Exploratory Data Analysis on real-world datasets
* How to handle missing values and categorical features
* How to perform feature engineering
* How classification algorithms work in practice
* How to compare multiple Machine Learning models
* How to tune hyperparameters
* How to evaluate model performance
* How to structure a professional Machine Learning project

---

## Authentication and Push to GitHub

Configure Git:

```bash
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

Initialize repository:

```bash
git init
```

Add files:

```bash
git add .
```

Commit:

```bash
git commit -m "Initial commit - Titanic survival prediction project"
```

Connect GitHub repository:

```bash
git remote add origin https://github.com/your-username/Predicting-Titanic-Survivors.git
```

Push:

```bash
git branch -M main
git push -u origin main
```

---

## License

This project is licensed under the MIT License.

You are free to use, modify, and distribute this project with proper attribution.
