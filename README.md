# EPL Match Outcome Prediction & Analytics

A machine learning project focused on predicting English Premier League match outcomes using historical match data, team performance statistics, and time-aware model evaluation.

The goal is to develop a reproducible prediction pipeline that estimates the probability of a **Home Win, Draw, or Away Win**, while investigating class imbalance, feature engineering, and the challenges of forecasting football results.

## Project Overview

Football match prediction is a multiclass classification problem with inherently uncertain outcomes and an imbalanced target distribution. Home wins, draws, and away wins do not occur equally often, making accuracy alone an insufficient measure of model performance.

This project explores how historical team performance can be transformed into pre-match features and used to train and evaluate machine learning models.

## Objectives

- Develop a complete machine learning pipeline for football match outcome prediction.
- Perform exploratory data analysis (EDA) on historical Premier League results.
- Engineer rolling team performance features using past matches.
- Prevent data leakage by ensuring features use information available before kickoff.
- Evaluate models using chronological train/test splits.
- Investigate class imbalance and performance across all three outcome classes.
- Compare baseline and machine learning models using appropriate evaluation metrics.
- Build an interactive application for exploring predictions and model performance.

## Current Status

**In progress — baseline development and evaluation.**

Implemented so far:

- Historical match data loading and initial inspection.
- Target variable creation for Home Win, Draw, and Away Win.
- Chronological sorting of matches.
- Rolling averages for goals scored and conceded.
- Attack and defense difference features.
- Initial team and target label encoding.
- A chronological train/test split using January 2022 as the cutoff.
- A class-weighted Logistic Regression baseline.
- Classification report and confusion matrix evaluation.

Further validation and refinement are required before drawing conclusions about predictive performance.

## Dataset

The project uses a historical Premier League match dataset stored locally as `premier-league-matches.csv`.

The dataset includes match dates, home and away teams, goals, and full-time results.

The target variable is derived from the full-time result:

| Original label | Prediction target |
|---|---|
| H | Home Win |
| D | Draw |
| A | Away Win |

The dataset's original source, coverage period, licensing, and redistribution permissions will be documented once verified.

The raw dataset is not included in this repository by default.

## Methodology

### 1. Exploratory Data Analysis

- Inspect dataset dimensions, data types, and missing values.
- Examine the distribution of match outcomes.
- Investigate class imbalance.
- Explore historical scoring and team performance patterns.

### 2. Feature Engineering

The initial feature set includes:

- Home team identity.
- Away team identity.
- Home team's recent average goals scored.
- Away team's recent average goals scored.
- Home team's recent average goals conceded.
- Away team's recent average goals conceded.
- Relative attacking performance.
- Relative defensive performance.

Rolling features are calculated using previous matches, excluding the match being predicted.

The feature pipeline will be refined to ensure that every feature is available at prediction time and that categorical variables are encoded appropriately.

### 3. Temporal Validation

Matches are ordered chronologically, with older matches used for training and later matches reserved for testing.

This is designed to approximate the real forecasting scenario in which a model is trained on historical data and evaluated on future matches.

The final evaluation strategy will also account for validation data used during model selection, keeping the test period separate from tuning decisions.

### 4. Model Development

The initial model is Logistic Regression with class weighting.

Planned experiments include:

- Majority-class baseline.
- Logistic Regression.
- Random Forest.
- Gradient boosting models, including LightGBM where appropriate.
- Alternative feature sets and class-imbalance strategies.

Each experiment will be compared under consistent evaluation conditions.

### 5. Evaluation

The evaluation framework includes:

- Accuracy.
- Per-class precision and recall.
- Per-class F1-score.
- Macro F1-score.
- Confusion matrix.
- Multiclass log loss and probability calibration.

Special attention will be given to draw prediction and whether improvements in one outcome class come at the expense of others.

## Planned Features

- More comprehensive team form and points-based features.
- Goal difference and home/away performance analysis.
- Improved categorical encoding and reusable preprocessing pipelines.
- Systematic model comparison and experiment tracking.
- Feature importance and model error analysis.
- Season-by-season performance evaluation.
- An interactive Streamlit dashboard.
- Reproducible training and prediction scripts.

## Tech Stack

- **Language:** Python
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn
- **Additional modeling:** LightGBM
- **Visualization:** Matplotlib, Seaborn
- **Planned deployment:** Streamlit
- **Version control:** Git and GitHub

## Project Structure

The repository will gradually evolve toward the following structure:

```text
epl-match-outcome-prediction/
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_evaluation.ipynb
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py
│   └── evaluate.py
├── app.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

This is the target structure, not a claim that every file has already been implemented.

## Reproducibility

The project is being developed incrementally. Setup instructions, dependency versions, dataset acquisition details, and commands for training and running the application will be added as the pipeline becomes reproducible.

## Limitations

Football results are inherently uncertain and depend on many factors that may not be present in historical match datasets, including injuries, lineups, tactical changes, and other pre-match information.

Historical predictive performance does not guarantee future performance. Any reported metrics must be interpreted in the context of the dataset, evaluation period, class distribution, and validation methodology.

## Author
**Kamran Huseynli**

Developed as a portfolio project to strengthen practical skills in data science, machine learning, feature engineering, model evaluation, and deployment
