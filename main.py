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

df["home_goals_avg"] = df.groupby("Home")["HomeGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
df["away_goals_avg"] = df.groupby("Away")["AwayGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
df["home_conceded_avg"] = df.groupby("Home")["AwayGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
df["away_conceded_avg"] = df.groupby("Away")["HomeGoals"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

df = df.dropna()

import sklearn
from sklearn.preprocessing import LabelEncoder  # encoding categoricals to numeric for correlation analysis
le_home = LabelEncoder()
le_away = LabelEncoder()
le_result = LabelEncoder()

df["home_encoded"] = le_home.fit_transform(df["Home"])
df["away_encoded"] = le_away.fit_transform(df["Away"])
df["result_encoded"] = le_result.fit_transform(df["result"])
#df.corr(numeric_only=True)["result_encoded"].sort_values()

df["attack_diff"] = (
    df["home_goals_avg"] -
    df["away_goals_avg"])

df["defense_diff"] = (
    df["away_conceded_avg"] -
    df["home_conceded_avg"])

"""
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

features = [
    "home_encoded",
    "away_encoded",

    "home_goals_avg",
    "away_goals_avg",

    "home_conceded_avg",
    "away_conceded_avg",

    "attack_diff",
    "defense_diff"]

X_train = train_df[features]
y_train = train_df["result_encoded"]
X_test = test_df[features]
y_test = test_df["result_encoded"]

from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

prediction = model.predict(X_test)
prediction_proba = model.predict_proba(X_test)
pred_labels = le_result.inverse_transform(prediction)
print(pred_labels[:10])

accuracy = model.score(X_test, y_test)
#print(f"Test set accuracy: {accuracy:.3f}")

from sklearn.metrics import classification_report, confusion_matrix
print("Classification Report:", classification_report(y_test, prediction, target_names=le_result.classes_))
print("=" * 30)
print("Confusion Matrix:", confusion_matrix(y_test, prediction))


"""
# visualization example
import matplotlib.pyplot as plt
df["HomeGoals"].hist(bins=10)
plt.xlabel("Home Goals")
plt.ylabel("Frequency")
plt.title("Distribution of Home Goals")
plt.show()
"""



# Experiment 0: Audit our chronological split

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