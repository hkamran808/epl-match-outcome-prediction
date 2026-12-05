# Premier League Match Outcome Prediction

An end-to-end machine learning project that predicts English Premier League match outcomes: Home Win, Draw, or Away Win.

The project uses historical Premier League match results and recent team performance to investigate multiclass classification, feature engineering, chronological validation, and model evaluation.

## Project Overview

- **Matches:** 13,166
- **Seasons:** 34 (1992–93 to 2025–26)
- **Prediction target:** Home Win, Draw, Away Win
- **Best validation model:** Logistic Regression
- **Final test season:** 2025–26

## Dataset

The dataset combines historical Premier League results with match data from the 2023–24, 2024–25, and 2025–26 seasons.

The data contains:
- Match date
- Home and away teams
- Home and away goals
- Full-time result

The final processed dataset is stored in `data/processed/premier-league-matches.csv`.

## Feature Engineering

The model uses six rolling team-form features based on each team's previous five matches:

- Average goals scored
- Average goals conceded
- Average points earned

Home and away team identities are also included as categorical features.

Rolling statistics use shifted historical values to ensure that the match being predicted does not contribute to its own features.

## Modeling Methodology

Three classification algorithms were compared:

1. Logistic Regression
2. Random Forest
3. HistGradientBoosting

The preprocessing pipeline includes:
- Median imputation and standardization for numerical features
- Most-frequent imputation and one-hot encoding for categorical features

### Chronological Data Split

| Dataset | Seasons | Matches |
|---|---|---:|
| Training | 1992–93 to 2022–23 | 12,026 |
| Validation | 2023–24 and 2024–25 | 760 |
| Final test | 2025–26 | 380 |

Models were selected using validation macro F1-score. The selected model was then refitted using the training and validation data before final evaluation on the held-out test season.

## Final Evaluation

The Logistic Regression model achieved the following results on the 2025–26 test set:

| Metric | Model | Majority baseline |
|---|---:|---:|
| Accuracy | 42.89% | 42.63% |
| Macro F1 | 0.4103 | 0.1993 |

### Per-Class Performance

| Outcome | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Away Win | 0.39 | 0.55 | 0.45 |
| Draw | 0.28 | 0.24 | 0.26 |
| Home Win | 0.58 | 0.46 | 0.52 |

The model improves substantially over the majority-class baseline in macro F1, indicating better performance across all three outcome classes.

However, accuracy is only marginally higher than the baseline. Draw prediction remains the most challenging task.

### Confusion Matrix

The final confusion matrix is available in `confusion_matrix.png`.

## Limitations

- Football match outcomes are inherently uncertain.
- The feature set focuses on recent team form and team identity.
- Injuries, lineups, tactical changes, and other pre-match factors are not included.
- The test evaluation covers one held-out season and does not guarantee future performance.

The project is intended as a practical machine learning portfolio project, not a production betting system.

## Project Structure

```text
epl-match-outcome-prediction/
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── premier-league-matches.csv
│   └── premier-league-matches.csv
├── data_preparation.py
├── preprocessing.py
├── modeling.py
├── best_model.pkl
├── confusion_matrix.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/hkamran808/epl-match-outcome-prediction.git
cd epl-match-outcome-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the combined dataset:

```bash
python data_preparation.py
```

Train and evaluate the models:

```bash
python modeling.py
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Git and GitHub

## Author

**Kamran Huseynli**

Developed as a machine learning portfolio project to strengthen practical skills in data preparation, feature engineering, classification, model validation, and evaluation.