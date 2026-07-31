"""Feature engineering for the Titanic dataset.

Adds two engineered columns to a raw Titanic dataframe:
- Title: extracted from the passenger's Name (Mr / Mrs / Miss / Master / Rare)
- AgeGroup: Age binned into life-stage buckets (Child / Teen / YoungAdult / Adult / Senior)
"""

import pandas as pd

TITLE_MAP = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mrs": "Mrs",
    "Master": "Master",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}

AGE_BINS = [0, 12, 18, 35, 60, 100]
AGE_LABELS = ["Child", "Teen", "YoungAdult", "Adult", "Senior"]


def add_title(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a Title column extracted from Name."""
    df = df.copy()
    df["Title"] = df["Name"].str.extract(r",\s*([^.]+)\.")
    df["Title"] = df["Title"].map(TITLE_MAP).fillna("Rare")
    return df


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with an AgeGroup column binned from Age."""
    df = df.copy()
    df["AgeGroup"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps to a raw Titanic dataframe."""
    df = add_title(df)
    df = add_age_group(df)
    return df
