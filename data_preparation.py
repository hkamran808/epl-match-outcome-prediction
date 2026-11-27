import pandas as pd

df_2324 = pd.read_csv("data\\raw\\E0_2324.csv")
df2425 = pd.read_csv("data\\raw\\E0_2425.csv")
df2526 = pd.read_csv("data\\raw\\E0_2526.csv")

dfs = [df_2324, df2425, df2526]
columns_to_keep = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

for df in dfs:
    print(f"===============\n")
    df = df[columns_to_keep].copy()

    df.rename(columns={
        "HomeTeam": "Home",
        "AwayTeam": "Away",
        "FTHG": "HomeGoals",
        "FTAG": "AwayGoals"},
        inplace=True)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["Season_End_Year"] = df["Date"].dt.year.iloc[-1]

    df = df[["Season_End_Year", "Date", "Home", "HomeGoals", "AwayGoals", "Away", "FTR"]]

    print(df.head())
    print(df.shape)
    print(df.isnull().sum())
    print(df["FTR"].value_counts())