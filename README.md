# T20 Cricket Match Score Predictor

## Overview
The T20 Run Predictor is a machine learning project designed to forecast the final score of a T20 International cricket match based on the current match situation. By analyzing historical ball-by-ball data, the model takes into account the venue, playing teams, current innings, overs bowled, runs scored, and wickets fallen to generate an accurate projected score.

## Dataset
This project uses the **Ball-by-Ball IT20** dataset sourced from Kaggle (`jamiewelsh2/ball-by-ball-it20`). It contains extensive ball-by-ball records of International T20 matches, providing the granular data necessary for over-by-over score prediction.

## Data Preprocessing & Feature Engineering
To prepare the raw data for machine learning, the following data processing steps were implemented:
* **Overs and Balls Formatting:** Combined the `Over` and `Ball` columns into a single continuous float variable (e.g., Over 1, Ball 5 becomes 1.5).
* **Team Filtering:** Filtered the dataset to only include matches between the top 11 major international cricket teams (Australia, India, Bangladesh, New Zealand, South Africa, England, West Indies, Afghanistan, Pakistan, Sri Lanka) to ensure consistency and model reliability.
* **Target Variable Creation (`Run Score`):** * For the first innings, the final total of that innings is used as the target variable.
  * For the second innings, the first innings' final score is mapped as the target/chase score.
* **Feature Selection:** Dropped irrelevant columns to reduce noise, isolating key predictors: `Venue`, `Bat First`, `Bat Second`, `Innings`, `Ball`, `Innings Runs`, and `Innings Wickets`.

## Machine Learning Pipeline
The modeling process is encapsulated in a robust Scikit-Learn `Pipeline`:
1. **Column Transformer (Encoding):** Applies `OneHotEncoder` to categorical features (`Venue`, `Bat First`, `Bat Second`), dropping the first category to prevent the dummy variable trap.
2. **Feature Scaling:** Uses `StandardScaler` to normalize the numerical features.
3. **Model Training:** Utilizes the **XGBoost Regressor** (`XGBRegressor`) as the core predictive model, configured with:
   * `n_estimators`: 500
   * `learning_rate`: 0.1
   * `max_depth`: 10

## Model Performance
The XGBoost pipeline achieved highly accurate results on the test dataset (30% split):
* **R-squared (R2) Score:** ~0.931 (Explains 93.1% of the variance in the target variable)
* **Mean Absolute Error (MAE):** ~5.73 Runs (Predictions are off by an average of just under 6 runs)

## Interactive User Interface
The notebook includes an interactive UI built directly within Jupyter using `ipywidgets`. This allows users to test the model dynamically without writing code.
* **Inputs:** Dropdowns for Venue and Teams, and number inputs for Innings, Current Over/Ball, Current Runs, and Wickets.
* **Validation Logic:** The UI includes custom validation to prevent impossible scenarios (e.g., a team playing against itself, overs exceeding 20, or wickets exceeding 9).
* **Output:** Instantly displays the projected final score for the batting team.

## Prerequisites
To run this notebook locally, ensure you have Python 3.x installed along with the following libraries:

```bash
pip install numpy pandas scikit-learn xgboost ipywidgets kagglehub
