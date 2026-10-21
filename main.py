"""
day 1: about ML mindset, saved to 5days_free_course folder as png
"""

#day2: exploring data
from re import split
from turtle import home

from lightgbm import train
import pandas as pd
import sklearn.metrics

df = pd.read_csv("premier-league-matches.csv")

print(df.shape)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())

#day3&4: EDA - exploratory data analysis  &  feature engineering/modeling
df["result"] = df["FTR"].map({"H": "Home Win", "D": "Draw", "A": "Away Win"})
print(df["result"].value_counts())
print(df["result"].value_counts(normalize=True).round(3))

df.describe() # summary statistics for numeric columns

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

"""
df["home_goals_avg"] = df.groupby("Home")["HomeGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
df["away_goals_avg"] = df.groupby("Away")["AwayGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
df["home_conceded_avg"] = df.groupby("Home")["AwayGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
df["away_conceded_avg"] = df.groupby("Away")["HomeGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

df = df.dropna()
"""

# feature engineering: rolling averages for each team, both home and away, for goals scored and conceded
df["match_id"] = df.index

# A. Venue-specific rolling averages
# Home team's previous home matches
df["venue_home_goals_avg"] = (
    df.groupby("Home")["HomeGoals"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

df["venue_home_conceded_avg"] = (
    df.groupby("Home")["AwayGoals"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

# Away team's previous away matches
df["venue_away_goals_avg"] = (
    df.groupby("Away")["AwayGoals"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

df["venue_away_conceded_avg"] = (
    df.groupby("Away")["HomeGoals"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

# B. Overall-form rolling averages
# Represent each match from each team's perspective
home_matches = df[
    ["match_id", "Date", "Home", "HomeGoals", "AwayGoals"]
].copy()

home_matches.columns = [
    "match_id", "Date", "Team", "goals_for", "goals_against"
]
home_matches["side"] = "home"

away_matches = df[
    ["match_id", "Date", "Away", "AwayGoals", "HomeGoals"]
].copy()

away_matches.columns = [
    "match_id", "Date", "Team", "goals_for", "goals_against"
]
away_matches["side"] = "away"

team_matches = pd.concat(
    [home_matches, away_matches],
    ignore_index=True
)

team_matches = team_matches.sort_values(
    ["Team", "Date", "match_id"]
).copy()

team_matches["goals_scored_avg"] = (
    team_matches.groupby("Team")["goals_for"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

team_matches["goals_conceded_avg"] = (
    team_matches.groupby("Team")["goals_against"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

home_stats = team_matches[
    team_matches["side"] == "home"
].set_index("match_id")

away_stats = team_matches[
    team_matches["side"] == "away"
].set_index("match_id")

df["home_goals_avg"] = df["match_id"].map(
    home_stats["goals_scored_avg"]
)
df["home_conceded_avg"] = df["match_id"].map(
    home_stats["goals_conceded_avg"]
)
df["away_goals_avg"] = df["match_id"].map(
    away_stats["goals_scored_avg"]
)
df["away_conceded_avg"] = df["match_id"].map(
    away_stats["goals_conceded_avg"]
)

# C. Difference features for each feature set
df["venue_attack_diff"] = (
    df["venue_home_goals_avg"] - df["venue_away_goals_avg"]
)

df["venue_defense_diff"] = (
    df["venue_away_conceded_avg"] - df["venue_home_conceded_avg"]
)

df["attack_diff"] = (
    df["home_goals_avg"] - df["away_goals_avg"]
)

df["defense_diff"] = (
    df["away_conceded_avg"] - df["home_conceded_avg"]
)

# Keep a common dataset for all three experiments
required_features = [
    "venue_home_goals_avg",
    "venue_home_conceded_avg",
    "venue_away_goals_avg",
    "venue_away_conceded_avg",
    "home_goals_avg",
    "home_conceded_avg",
    "away_goals_avg",
    "away_conceded_avg",
]

rows_before = len(df)
df = df.dropna(subset=required_features).copy()

print(f"Rows before feature filtering: {rows_before}")
print(f"Rows after feature filtering: {len(df)}")
print(f"Rows removed: {rows_before - len(df)}")

"""
# unique identifier for each match
df["match_id"] = df.index

home_matches = df[["match_id", "Date", "Home", "HomeGoals", "AwayGoals"]].copy()
home_matches.columns = ["match_id", "Date", "Team", "goals_for", "goals_against"]
home_matches["side"] = "home"

away_matches = df[["match_id", "Date", "Away", "AwayGoals", "HomeGoals"]].copy()
away_matches.columns = ["match_id", "Date", "Team", "goals_for", "goals_against"]
away_matches["side"] = "away"

team_matches = pd.concat([home_matches, away_matches],ignore_index=True)

team_matches = team_matches.sort_values(["Team", "Date", "match_id"]).copy()

team_matches["goals_scored_avg"] = (
    team_matches.groupby("Team")["goals_for"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

team_matches["goals_conceded_avg"] = (
    team_matches.groupby("Team")["goals_against"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

# Restore the statistics to each match's home and away teams
home_stats = (team_matches[team_matches["side"] == "home"].set_index("match_id"))
away_stats = (team_matches[team_matches["side"] == "away"].set_index("match_id"))

df["home_goals_avg"] = df["match_id"].map(home_stats["goals_scored_avg"])
df["home_conceded_avg"] = df["match_id"].map(home_stats["goals_conceded_avg"])

df["away_goals_avg"] = df["match_id"].map(away_stats["goals_scored_avg"])
df["away_conceded_avg"] = df["match_id"].map(away_stats["goals_conceded_avg"])

df = df.dropna(
    subset=[
        "home_goals_avg",
        "home_conceded_avg",
        "away_goals_avg",
        "away_conceded_avg",
    ]
)

import sklearn
from sklearn.preprocessing import LabelEncoder  # encoding categoricals to numeric for correlation analysis

le_home = LabelEncoder()
le_away = LabelEncoder()
le_result = LabelEncoder()

df["home_encoded"] = le_home.fit_transform(df["Home"])
df["away_encoded"] = le_away.fit_transform(df["Away"])
df["result_encoded"] = le_result.fit_transform(df["result"])
#df.corr(numeric_only=True)["result_encoded"].sort_values()

df["attack_diff"] = (df["home_goals_avg"] - df["away_goals_avg"])
df["defense_diff"] = (df["away_conceded_avg"] -df["home_conceded_avg"])

# to make it more of forecasting-like, we can use past off a date as training and rest as test instead of random split like below:
from sklearn.model_selection import train_test_split
features = ["home_encoded", "away_encoded", 
            "home_goals_avg", "away_goals_avg", 
            "home_conceded_avg", "away_conceded_avg",
            "attack_diff", "defense_diff"]
X = df[features]
y = df["result_encoded"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
"""
split_date = "2022-01-01"
train_df = df[df["Date"] < split_date]
test_df = df[df["Date"] >= split_date]

categorical_features = ["Home", "Away"]
"""
numeric_features = [
    "home_goals_avg",
    "away_goals_avg",
    "home_conceded_avg",
    "away_conceded_avg",
    "attack_diff",
    "defense_diff",
]
"""
# Experiment A: venue-specific features
venue_features = [
    "venue_home_goals_avg",
    "venue_home_conceded_avg",
    "venue_away_goals_avg",
    "venue_away_conceded_avg",
    "venue_attack_diff",
    "venue_defense_diff",
]
# Experiment B: overall-form features
overall_features = [
    "home_goals_avg",
    "home_conceded_avg",
    "away_goals_avg",
    "away_conceded_avg",
    "attack_diff",
    "defense_diff",
]

# Experiment C: combine both feature sets
combined_features = venue_features + overall_features

experiments = {
    "A - Venue-specific": venue_features,
    "B - Overall form": overall_features,
    "C - Combined": combined_features,
}
"""
features = categorical_features + numeric_features

X_train = train_df[features]
y_train = train_df["result"]
X_test = test_df[features]
y_test = test_df["result"]
"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

class_order = ["Away Win", "Draw", "Home Win"]
results = {}

print("Training matches:", len(train_df))
print("Testing matches:", len(test_df))
print("Training period:", train_df["Date"].min(), "to", train_df["Date"].max())
print("Testing period:", test_df["Date"].min(), "to", test_df["Date"].max())

for experiment_name, numeric_features in experiments.items():

    features = categorical_features + numeric_features

    X_train = train_df[features]
    y_train = train_df["result"]

    X_test = test_df[features]
    y_test = test_df["result"]

    preprocessor = ColumnTransformer(
        transformers=[("teams", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                      ("numbers", StandardScaler(), numeric_features)]
    )

    model = make_pipeline(preprocessor, LogisticRegression(max_iter=3000, class_weight="balanced"))
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)

    if experiment_name == "A - Venue-specific":
        error_analysis = test_df[
            ["Date", "Season_End_Year", "Home", "Away", "HomeGoals",
            "AwayGoals", "FTR", "result"]].copy()
        error_analysis["predicted"] = prediction
        error_analysis["correct"] = (error_analysis["result"] == error_analysis["predicted"])

    print("\nERROR ANALYSIS — VENUE-SPECIFIC MODEL")

    print("\nCorrect vs incorrect predictions:")
    print(error_analysis["correct"].value_counts())

    print("\nError rate:")
    print(round((~error_analysis["correct"]).mean(), 3))

    print("\nActual outcome vs predicted outcome (row percentages):")
    print(pd.crosstab(error_analysis["result"], error_analysis["predicted"], normalize="index").round(3))

    print("\nFirst 15 incorrect predictions:")
    errors = error_analysis[~error_analysis["correct"]]

    print(errors[
            ["Date", "Season_End_Year", "Home", "Away", "HomeGoals",
            "AwayGoals", "result", "predicted"]
        ].head(15).to_string(index=False)
    )

    error_analysis["Season"] = (pd.to_datetime(error_analysis["Date"]).dt.year)

    season_analysis = (
        error_analysis.groupby("Season_End_Year")
        .agg(matches=("correct", "size"),accuracy=("correct", "mean")).round(3)
    )

    print("\nAccuracy by EPL season:")
    print(season_analysis)

    accuracy = accuracy_score(y_test, prediction)
    macro_f1 = f1_score(
        y_test,
        prediction,
        labels=class_order,
        average="macro",
        zero_division=0,
    )

    results[experiment_name] = {
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
    }

    print("\n" + "=" * 50)
    print(experiment_name)
    print("=" * 50)
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            prediction,
            labels=class_order,
            target_names=class_order,
            zero_division=0,
        )
    )

    print("Confusion matrix (rows=actual, columns=predicted):")
    print(
        confusion_matrix(
            y_test,
            prediction,
            labels=class_order,
        )
    )

majority_class = train_df["result"].mode()[0]
baseline_accuracy = (test_df["result"] == majority_class).mean()

print("\n" + "=" * 50)
print("MAJORITY-CLASS BASELINE")
print("Always predict:", majority_class)
print(f"Accuracy: {baseline_accuracy:.3f}")

results_df = pd.DataFrame(results).T
print("\nEXPERIMENT COMPARISON")
print(results_df.round(3))

"""
preprocessor = ColumnTransformer(
    transformers=[
        ("teams", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numbers", StandardScaler(), numeric_features)
    ]
)

model = make_pipeline(preprocessor, LogisticRegression(max_iter=3000, class_weight="balanced"))
model.fit(X_train, y_train)
prediction = model.predict(X_test)

print("Test accuracy:", round(accuracy_score(y_test, prediction), 3))
print("=" * 30)

print("\nClassification report:")
print(classification_report(y_test, prediction, zero_division=0))
print("=" * 30)

print("Confusion matrix:")
print(confusion_matrix(y_test, prediction, labels=["Away Win", "Draw", "Home Win"]))

from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

prediction = model.predict(X_test)
accuracy = model.score(X_test, y_test)
#print(f"Test set accuracy: {accuracy:.3f}")

from sklearn.metrics import classification_report, confusion_matrix
print("Classification Report:", classification_report(y_test, prediction, target_names=le_result.classes_))
print("=" * 30)
print("Confusion Matrix:", confusion_matrix(y_test, prediction))
"""


"""
# visualization example
import matplotlib.pyplot as plt
df["HomeGoals"].hist(bins=10)
plt.xlabel("Home Goals")
plt.ylabel("Frequency")
plt.title("Distribution of Home Goals")
plt.show()
"""


# auditing chronological split

print("TRAINING PERIOD")
print(f"Start: {train_df['Date'].min()}")
print(f"End:   {train_df['Date'].max()}")
print(f"Matches: {len(train_df)}")

print("\nTEST PERIOD")
print(f"Start: {test_df['Date'].min()}")
print(f"End:   {test_df['Date'].max()}")
print(f"Matches: {len(test_df)}")

print("\nTRAINING CLASS DISTRIBUTION")
print(train_df["result"].value_counts(normalize=True).reindex(["Home Win", "Draw", "Away Win"]).round(3))

print("\nTEST CLASS DISTRIBUTION")
print(test_df["result"].value_counts(normalize=True).reindex(["Home Win", "Draw", "Away Win"]).round(3))

print("\nMAJORITY-CLASS BASELINE")
majority_class = train_df["result"].mode()[0]
baseline_accuracy = (test_df["result"] == majority_class).mean()

print(f"Always predict: {majority_class}")
print(f"Test accuracy: {baseline_accuracy:.3f}")