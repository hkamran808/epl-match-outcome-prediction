import pandas as pd

df_2324 = pd.read_csv("data\\raw\\E0_2324.csv")
columns_to_keep = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

df_2324 = df_2324[columns_to_keep].copy()

df_2324.rename(columns={
    "HomeTeam": "Home",
    "AwayTeam": "Away",
    "FTHG": "HomeGoals",
    "FTAG": "AwayGoals"},
    inplace=True)

df_2324["Season_End_Year"] = 2024
df_2324["Date"] = pd.to_datetime(df_2324["Date"], dayfirst=True)
df_2324 = df_2324[["Season_End_Year", "Date", "Home", "HomeGoals", "AwayGoals", "Away", "FTR"]]

print(df_2324.head())
print(df_2324.shape)
print(df_2324.isnull().sum())
print(df_2324["FTR"].value_counts())