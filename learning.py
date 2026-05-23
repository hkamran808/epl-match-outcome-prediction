"""
day 1: about ML mindset, saved to 5days_free_course folder as png
"""

#day2: exploring data
import pandas as pd
from torch import norm

df = pd.read_csv("premier-league-matches.csv")

print(df.shape)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())

#day3: EDA - exploratory data analysis
df["result"] = df["FTR"].map({"H": "Home Win", "D": "Draw", "A": "Away Win"})
print(df["result"].value_counts())
print(df["result"].value_counts(normalize=True).round(3))

df.describe() # summary statistics for numeric columns

from sklearn.preprocessing import LabelEncoder  # encoding categoricals to numeric for correlation analysis
le = LabelEncoder()
df["result_encoded"] = le.fit_transform(df["result"])
df.corr(numeric_only=True)["result_encoded"].sort_values()

import matplotlib.pyplot as plt
df["HomeGoals"].hist(bins=10)
plt.xlabel("Home Goals")
plt.ylabel("Frequency")
plt.title("Distribution of Home Goals")
plt.show()