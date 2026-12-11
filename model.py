"""
Name: Denny Nguyen, Gia-Hao Mai, Jacob So
CSE 163
NFL WR Combine Analysus

Trains decision tree and random forest regressors to predict a drafted WR
rookie PPR fantasy points, with and without combine metrics. Comparing them
to a baseline that predicts the avearage, saves the plots of the results
in th eplots folder.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from eda import load_stats, filter_combine, add_gsis_id, add_rookie_stats
sns.set_theme()


def prepare_data(wr):
    """
    Returns features and labels to predict rookie PPR, also removes missing
    values
    """
    columns = ['draft_ovr', 'forty', 'vertical', 'fantasy_points_ppr']
    wr = wr[columns].dropna()

    features = wr[['draft_ovr', 'forty', 'vertical']]
    labels = wr['fantasy_points_ppr']

    return features, labels


def decision_tree(features_train, features_test, labels_train, labels_test,
                  depth):
    """
    Trains a decision tree and returns the training and testing mean squared
    error
    """
    model = DecisionTreeRegressor(max_depth=depth, random_state=1)
    model.fit(features_train, labels_train)

    train_predictions = model.predict(features_train)
    test_predictions = model.predict(features_test)

    train_mse = mean_squared_error(labels_train, train_predictions)
    test_mse = mean_squared_error(labels_test, test_predictions)

    return train_mse, test_mse


def random_forest(features_train, features_test, labels_train, labels_test):
    """
    Trains a random forest model and returns the training and testing mean
    squared error
    """
    model = RandomForestRegressor(n_estimators=100, random_state=1)
    model.fit(features_train, labels_train)

    train_predictions = model.predict(features_train)
    test_predictions = model.predict(features_test)

    train_mse = mean_squared_error(labels_train, train_predictions)
    test_mse = mean_squared_error(labels_test, test_predictions)

    return train_mse, test_mse


def baseline_mse(labels_train, labels_test):
    """
    Returns testing mean squared error of a baseline that predicts
    the average rookie PPR from training set
    """
    predictions = [labels_train.mean()] * len(labels_test)
    return mean_squared_error(labels_test, predictions)


def plot_depth_errors(features_train, features_test, labels_train,
                      labels_test, baseline):
    """
    Plots the training and testing mean squared errors for decision trees
    of depths 1-10, along with the baseline mean squared error
    """
    train_errors = []
    test_errors = []
    depths = list(range(1, 11))

    for depth in depths:
        train_mse, test_mse = decision_tree(features_train, features_test,
                                            labels_train, labels_test, depth)
        train_errors.append(train_mse)
        test_errors.append(test_mse)

    plt.plot(depths, train_errors, label='Train MSE')
    plt.plot(depths, test_errors, label='Test MSE')
    plt.axhline(y=baseline, color='r', linestyle='--', label='Baseline MSE')
    plt.title('Decision Tree Depth vs. Mean Squared Error')
    plt.xlabel('Depth')
    plt.ylabel('Mean Squared Error')
    plt.legend()
    plt.savefig('plots/depth_vs_mse.png', bbox_inches='tight')
    plt.close()


def plot_feature_importance(features_train, labels_train):
    """
    Trains a random forest on the draft plus combine features
    and plots hoow much each feature contributes to its predictions.
    saves the plot and returns the importances.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=1)
    model.fit(features_train, labels_train)
    importance = model.feature_importances_
    importance = pd.Series(importance, index=features_train.columns)
    importance = importance.sort_values(ascending=False)

    names = {'draft_ovr': 'Draft Overall', 'forty': '40 Yard Dash',
             'vertical': 'Vertical Jump'}
    plt.figure()
    sns.barplot(x=importance.values,
                y=[names[column] for column in importance.index])
    plt.title('Feature Importance in Random Forest Model')
    plt.xlabel('Importance (share of error reduction)')
    plt.ylabel('Feature')
    plt.savefig('plots/feature_importance.png', bbox_inches='tight')
    plt.close()
    return importance


def main():
    """
    Loads and merges the combine, draft, and player stats datasets. Trains
    decision trees and random forest models and compares the training and
    testing mean squared errors with and without combine stats against a
    predict the average baseline, while saves plots of the results.
    """
    combine = pd.read_csv('data/combine.csv')
    draft = pd.read_csv('data/draft_picks.csv')
    stats = load_stats(2010, 2025)

    wr = filter_combine(combine)
    wr = add_gsis_id(wr, draft)
    wr = add_rookie_stats(wr, stats)

    features, labels = prepare_data(wr)

    features_train, features_test, labels_train, labels_test = \
        train_test_split(features, labels, test_size=0.2, random_state=1)

    baseline = baseline_mse(labels_train, labels_test)

    print('Baseline (predict the avearge) MSE: ', baseline)
    print()
    print('Draft + Combine Decision Trees')

    for depth in [2, 5, 10]:
        train_mse, test_mse = decision_tree(features_train, features_test,
                                            labels_train, labels_test, depth)
        print('Depth: ', depth)
        print('Train MSE: ', train_mse)
        print('Test MSE: ', test_mse)
        print()

    print('Draft Only Decision Trees')

    draft_train = features_train[['draft_ovr']]
    draft_test = features_test[['draft_ovr']]

    for depth in [2, 5, 10]:
        train_mse, test_mse = decision_tree(draft_train, draft_test,
                                            labels_train, labels_test, depth)
        print('Depth: ', depth)
        print('Train MSE: ', train_mse)
        print('Test MSE: ', test_mse)
        print()

    print('Draft + Combine Random Forest')

    train_mse, test_mse = random_forest(features_train, features_test,
                                        labels_train, labels_test)
    print('Train MSE: ', train_mse)
    print('Test MSE: ', test_mse)
    print()

    print('Draft Only Random Forest')

    train_mse, test_mse = random_forest(draft_train, draft_test,
                                        labels_train, labels_test)
    print('Train MSE: ', train_mse)
    print('Test MSE: ', test_mse)
    print()

    plot_depth_errors(features_train, features_test,
                      labels_train, labels_test, baseline)

    importance = plot_feature_importance(features_train, labels_train)
    print('Random Forest Feature Improtance:')
    print(importance)


if __name__ == "__main__":
    main()
