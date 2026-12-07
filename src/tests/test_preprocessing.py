import numpy as np
import pandas as pd

from src.preprocessing import prepare_data

def test_data_split_sizes():
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_names = prepare_data()

    assert len(X_train) == 2792
    assert len(X_val) == 931
    assert len(X_test) == 931


def test_feature_selection():
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_names = prepare_data()

    # Check that we have 11 input features
    assert len(feature_names) == 11
    assert X_train.shape[1] == 11

    # Make sure the target is not an input feature
    assert "good_quality" not in feature_names

def test_standard_scaler():
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_names = prepare_data()

    # Training features should have a mean close to 0
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-10)

    # Check that the scaler was fitted on training data
    assert scaler.n_samples_seen_ == len(X_train)

    # Check that validation and test data have 11 features
    assert X_val.shape[1] == 11
    assert X_test.shape[1] == 11

def test_stratified_splitting():
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_names = prepare_data()

    # Calculate the overall ratio of good quality wines
    all_labels = pd.concat([y_train, y_val, y_test])
    overall_ratio = all_labels.mean()

    # Check the class ratio in each split
    for labels in [y_train, y_val, y_test]:
        assert abs(labels.mean() - overall_ratio) < 0.02

    # Check that the splits do not overlap
    assert set(y_train.index).isdisjoint(y_val.index)
    assert set(y_train.index).isdisjoint(y_test.index)
    assert set(y_val.index).isdisjoint(y_test.index)


def test_duplicate_removal():
    # Load the original dataset
    df = pd.read_csv("data/10_wine_quality_train.csv")
    cleaned_df = df.drop_duplicates()

    # Check the number of duplicates removed
    assert len(df) - len(cleaned_df) == 868

    # Check which rows were used after preprocessing
    _, _, _, y_train, y_val, y_test, _, _ = prepare_data()

    used_indices = (
        list(y_train.index)
        + list(y_val.index)
        + list(y_test.index)
    )

    assert len(used_indices) == len(cleaned_df)
    assert set(used_indices) == set(cleaned_df.index)


def test_missing_values():
    # Load and clean the dataset
    df = pd.read_csv("data/10_wine_quality_train.csv")
    cleaned_df = df.drop_duplicates()

    # Check that no values are missing
    assert cleaned_df.isnull().sum().sum() == 0
