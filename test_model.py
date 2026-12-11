"""
Denny Nguyen, Gia-Hao Mai, Jacob So
CSE 163
Final Project: NFL WR Combine ANlysis

Test the data preparation and model functions created in
model.py using small datasets where the expected answers
can be worked out by hand
"""

import math
import pandas as pd
from model import prepare_data, baseline_mse, decision_tree, random_forest


def make_wr():
    """
    Creates a small sample merged WR dataset, including one player
    missing a 40 yard dash and one missing a vertical.
    """
    wr = pd.DataFrame({
        'player_name': ['Tyreek Hill', 'Davante Adams', 'Jaxon-Smith-Njigba',
                        'Puka Nacua', 'CeeDee Lamb'],
        'draft_ovr': [5, 40, 100, 150, 200],
        'forty': [4.3, 4.4, None, 4.5, 4.6],
        'vertical': [38, 36, 35, None, 33],
        'bench': [10, None, 12, 14, None],
        'fantasy_points_ppr': [200.0, 150.0, 80.0, 40.0, 10.0]
    })
    return wr


def make_split():
    """
    Creates a small train/test split where rookie PPR goes down exactly as
    draft overall goes up, so a model using draft_ovr can predict it well.
    """
    features_train = pd.DataFrame({
        'draft_ovr': [1, 10, 50, 100, 150, 200, 250, 30],
        'forty': [4.4, 4.5, 4.3, 4.6, 4.4, 4.5, 4.6, 4.3],
        'vertical': [36, 35, 37, 34, 36, 35, 33, 38]
    })
    labels_train = pd.Series([250.0, 240.0, 200.0, 150.0, 100.0, 50.0,
                              0.0, 220.0])
    features_test = pd.DataFrame({
        'draft_ovr': [20, 120],
        'forty': [4.4, 4.5],
        'vertical': [36, 35]
    })
    labels_test = pd.Series([230.0, 130.0])
    return features_train, features_test, labels_train, labels_test


def test_prepare_data():
    """
    Tests that players missing a 40 yard dash or vertical are dropped, that
    missing values in unused columns (bench) do not drop players, and that
    the features and labels line up.
    """
    features, labels = prepare_data(make_wr())

    assert list(features.columns) == ['draft_ovr', 'forty', 'vertical']
    assert len(features) == 3
    assert len(labels) == 3
    assert list(labels) == [200.0, 150.0, 10.0]
    assert features.isna().sum().sum() == 0


def test_baseline_mse():
    """
    Tests the baseline against a value worked out by hand: the training
    mean is 20, so the errors on [10, 30] are -10 and 10 and the MSE is 100.
    """
    labels_train = pd.Series([10.0, 20.0, 30.0])
    labels_test = pd.Series([10.0, 30.0])

    assert math.isclose(baseline_mse(labels_train, labels_test), 100.0)


def test_decision_tree():
    """
    Tests that the decision tree returns valid errors, that a deeper tree
    fits the training data at least as well as a shallow one, and that a
    tree using draft_ovr beats the predict-the-average baseline here.
    """
    split = make_split()
    features_train, features_test, labels_train, labels_test = split

    shallow_train, shallow_test = decision_tree(*split, 1)
    deep_train, deep_test = decision_tree(*split, 10)

    assert shallow_train >= 0 and shallow_test >= 0
    assert deep_train >= 0 and deep_test >= 0
    assert deep_train <= shallow_train
    assert math.isclose(deep_train, 0.0)

    baseline = baseline_mse(labels_train, labels_test)
    assert deep_test < baseline


def test_random_forest():
    """
    Tests that the random forest returns valid errors and beats the
    predict-the-average baseline when draft_ovr predicts rookie PPR well.
    """
    split = make_split()
    features_train, features_test, labels_train, labels_test = split

    train_mse, test_mse = random_forest(*split)

    assert train_mse >= 0 and test_mse >= 0
    assert test_mse < baseline_mse(labels_train, labels_test)


def main():
    test_prepare_data()
    test_baseline_mse()
    test_decision_tree()
    test_random_forest()
    print('All model tests passed!')


if __name__ == '__main__':
    main()
