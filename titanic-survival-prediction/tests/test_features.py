import pandas as pd

from src.features import add_age_group, add_features, add_title


def _sample_df():
    return pd.DataFrame(
        {
            "Name": [
                "Braund, Mr. Owen Harris",
                "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
                "Heikkinen, Miss. Laina",
            ],
            "Age": [22, 38, 5],
        }
    )


def test_add_title_extracts_known_titles():
    df = add_title(_sample_df())
    assert list(df["Title"]) == ["Mr", "Mrs", "Miss"]


def test_add_title_maps_unknown_titles_to_rare():
    df = pd.DataFrame({"Name": ["Somebody, Dr. Jane Doe"]})
    df = add_title(df)
    assert df["Title"].iloc[0] == "Rare"


def test_add_age_group_bins_correctly():
    df = add_age_group(_sample_df())
    assert df["AgeGroup"].iloc[0] == "YoungAdult"  # 22
    assert df["AgeGroup"].iloc[1] == "Adult"  # 38
    assert df["AgeGroup"].iloc[2] == "Child"  # 5


def test_add_features_adds_both_columns_without_mutating_input():
    original = _sample_df()
    result = add_features(original)
    assert "Title" in result.columns
    assert "AgeGroup" in result.columns
    # original dataframe should be untouched (no in-place mutation)
    assert "Title" not in original.columns
