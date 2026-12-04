import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "8"

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.base import clone

from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/premier-league-matches.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df["match_id"] = np.arange(len(df))

print("Dataset shape:", df.shape)

home_history = pd.DataFrame({
    "match_id": df["match_id"],
    "Date": df["Date"],
    "team": df["Home"],
    "side": "home",
    "goals_for": df["HomeGoals"],
    "goals_against": df["AwayGoals"],
    "points": np.select(
        [
            df["HomeGoals"] > df["AwayGoals"],
            df["HomeGoals"] == df["AwayGoals"]
        ],
        [3, 1],
        default=0
    )
})

away_history = pd.DataFrame({
    "match_id": df["match_id"],
    "Date": df["Date"],
    "team": df["Away"],
    "side": "away",
    "goals_for": df["AwayGoals"],
    "goals_against": df["HomeGoals"],
    "points": np.select(
        [
            df["AwayGoals"] > df["HomeGoals"],
            df["AwayGoals"] == df["HomeGoals"]
        ],
        [3, 1],
        default=0
    )
})

history = pd.concat([home_history, away_history]).reset_index(drop=True)
history_features = ["goals_for", "goals_against", "points"]

for column in history_features:
    history[f"{column}_last_5"] = (history.groupby("team")[column].transform(lambda x: x.shift(1)
                                              .rolling(window=5, min_periods=1)
                                              .mean()))

form_columns = [
    f"{col}_last_5" for col in history_features
]

home_form = history[history["side"] == "home"][["match_id"] + form_columns].copy()
home_form = home_form.rename(columns={col: f"home_{col}" for col in form_columns})

away_form = history[history["side"] == "away"][["match_id"] + form_columns].copy()
away_form = away_form.rename(columns={col: f"away_{col}" for col in form_columns})

df = df.merge(home_form, on="match_id", how="left")
df = df.merge(away_form, on="match_id", how="left")

print("features added:", df.shape, "\n===========\n")


numeric_features = [
    "home_goals_for_last_5",
    "home_goals_against_last_5",
    "home_points_last_5",
    "away_goals_for_last_5",
    "away_goals_against_last_5",
    "away_points_last_5"
]
categorical_features = ["Home", "Away"]

X = df[numeric_features + categorical_features]
y = df["FTR"].map({
    "H": "Home Win",
    "D": "Draw",
    "A": "Away Win"
})

if y.isna().any():
    raise ValueError("Unexpected or missing target values found!")

train_mask = df["Season_End_Year"] <= 2023
validation_mask = df["Season_End_Year"].isin([2024, 2025])
test_mask = df["Season_End_Year"] == 2026

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[validation_mask], y[validation_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("\nSplit sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))


numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ], sparse_threshold=0)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}

results = {}
trained_models = {}
for name, model in models.items():
    print("\n" + "=" * 50)
    print(f"Training {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)

    results[name] = macro_f1
    trained_models[name] = pipeline

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

best_model_name = max(results, key=results.get)
print("\nBest validation model:", best_model_name)
print("Validation macro F1:", round(results[best_model_name], 5))

X_train_full = pd.concat([X_train, X_val])
y_train_full = pd.concat([y_train, y_val])

best_model = trained_models[best_model_name]
best_model.fit(X_train_full, y_train_full)
test_predictions = best_model.predict(X_test)

print("\n" + "=" * 50)
print("\nFinal results on test set:")

print("Test accuracy:", round(accuracy_score(y_test, test_predictions), 5))
print("Test macro F1:", round(f1_score(y_test, test_predictions, average="macro"), 5))
print("\nClassification report:", classification_report(y_test, test_predictions, 
                                                        labels=["Away Win", "Draw", "Home Win"], 
                                                        zero_division=0))


# comparing to baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_full, y_train_full)
baseline_predictions = baseline.predict(X_test)

print("\n========== BASELINE COMPARISON ==========")
print("Baseline accuracy:", round(accuracy_score(y_test, baseline_predictions), 5))
print("Baseline macro F1:", round(f1_score(y_test, baseline_predictions, average="macro"), 5))


classes = ["Away Win", "Draw", "Home Win"]
cm = confusion_matrix(y_test, test_predictions, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

disp.plot(cmap="Blues", values_format="d")
plt.title("Logistic Regression - Test Season (2025-26)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

print("\nConfusion matrix saved (.png)")

import joblib
joblib.dump(best_model, "best_model.pkl")
print("Best model saved (.pkl)")