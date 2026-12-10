import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from eda import load_stats, filter_combine, add_gsis_id, add_rookie_stats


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


def main():
    """
    Loads and merges the combine, draft, and player stats datasets. Trains
    decision trees and random forest models and compares the training and
    testing mean squared errors with and without combine stats.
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


if __name__ == "__main__":
    main()
