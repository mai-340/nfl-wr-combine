# nfl-wr-combine

**Do NFL Combine results predict rookie WR success?**
CSE 163 Final Project: Denny Nguyen, Gia-Hao Mai, Jacob So

In this project we merged nflverse combine results, draft picks, and regular
season player stats for wide receivers drafted from 2010–2025. Then we used
decision trees and random forests to test whether combine results like the
40 yard dash or the vertical jump improve predictions of rookie PPR fantasy
points beyond draft position alone.

## Setup

1. Install Python 3.9 or newer.
2. Install the required libraries:

   ```
   pip install pandas matplotlib seaborn scikit-learn
   ```

   Tests use plain `assert` statements, so no testing library is needed.

3. Clone this repository and move into it:

   ```
   git clone https://github.com/mai-340/nfl-wr-combine.git
   cd nfl-wr-combine
   ```

## Data

All data needed is included in the `data/` folder, so no download is needed.
The files come from the nflverse
- Combine: https://github.com/nflverse/nflverse-data/releases/tag/combine
- Draft Picks: https://github.com/nflverse/nflverse-data/releases/tag/draft_picks
- Player Stats: https://github.com/nflverse/nflverse-data/releases/tag/stats_player 


- `data/combine.csv`: combine results for every prospect
- `data/draft_picks.csv`: every draft pick, including both the
  `pfr_player_id` and `gsis_id` we use to link the other two datasets
- `data/stats_player_reg_2010.csv` to `data/stats_player_reg_2025.csv`:
  regular-season player stats, one file per season

## Files

- `eda.py` Loads the three datasets, filters to WRs drafted 2010–2025, merges them into one row per player with their combine results and rookie PPR fantasy points, prints the exploratory data analysis, and saves the 4 EDA scatter plots. Its loading and merging functions are imported by `model.py`.
- `model.py` Trains decision trees (max depths 2, 5, 10) and random forests on draft pick + combine features and on draft pick only, and prints their train/test MSE next to a predict-the-average baseline. Saves a plot of tree depth vs. MSE and a random forest feature importance plot.
- `test_eda.py` Tests the filtering and merging functions in `eda.py` on small hand-made datasets.
- `test_model.py` Tests `prepare_data`, `baseline_mse`, `decision_tree`, and `random_forest` in `model.py` on small hand-made datasets with known answers.
- `plots/` Output folder for all plots (regenerated each run).
- `presentation slides` Link to our presentation slides.

## How to Run

Run every command from the root of the repository (the folder containing
this README), because the code uses relative paths like `data/combine.csv`.

1. Run the tests:

   ```
   python test_eda.py
   python test_model.py
   ```

2. Run the exploratory data analysis:

   ```
   python eda.py
   ```

   Saves to `plots/`: `draft_ovr_vs_fantasy_points.png`,
   `forty_vs_fantasy_points.png`, `forty_vs_draft_ovr.png`, and
   `vertical_vs_fantasy_points.png`.

3. Run the machine learning analysis:

   ```
   python model.py
   ```

   Prints the baseline, the train/test MSE of each model, and the random
   forest feature importances. Saves to `plots/`: `depth_vs_mse.png` and
   `feature_importance.png`.

## Notes

- Players who skipped the 40 yard dash or vertical jump are dropped from the
  models, but are kept in the eda.
- WRs with no stats in their rookie season are not in the merged data, so
  results describe drafted WRs who played as rookies.