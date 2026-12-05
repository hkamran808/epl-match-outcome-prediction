import pandas as pd

df_2324 = pd.read_csv("data\\raw\\E0_2324.csv")
df2425 = pd.read_csv("data\\raw\\E0_2425.csv")
df2526 = pd.read_csv("data\\raw\\E0_2526.csv")

dfs = [df_2324, df2425, df2526]
columns_to_keep = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

processed_dfs = []

for df in dfs:
    #print(f"===============\n")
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
    """
    print(df.head())
    print(df.shape)
    print(df.isnull().sum())
    print(df["FTR"].value_counts())
    """

    processed_dfs.append(df)

from preprocessing import standardize_teams

combined_df = pd.concat(processed_dfs, ignore_index=True)
combined_df = combined_df.sort_values("Date").reset_index(drop=True)

combined_df = standardize_teams(combined_df)

print(combined_df.head())
print(combined_df.tail())
print("Combined_df's shape:", combined_df.shape)

print("\nMissing values:")
print(combined_df.isnull().sum())

print("\nSeason distribution:")
print(combined_df["Season_End_Year"].value_counts().sort_index())

print("\nteam mapping check: (mapping is done)")
df_old = pd.read_csv("data\\premier-league-matches.csv")
old_teams = set(df_old["Home"].unique()) | set(df_old["Away"].unique())
new_teams = set(combined_df["Home"].unique()) | set(combined_df["Away"].unique())

print("OLD DATASET TEAMS:")
print(sorted(old_teams))
print("\nNEW DATASET TEAMS:")
print(sorted(new_teams))

print("\nTEAMS ONLY IN OLD DATASET:")
print(sorted(old_teams - new_teams))
print("\nTEAMS ONLY IN NEW DATASET:")
print(sorted(new_teams - old_teams))


df_old = df_old[["Season_End_Year", "Date", "Home", 
                 "HomeGoals", "AwayGoals", "Away", "FTR"]].copy()
df_old["Date"] = pd.to_datetime(df_old["Date"])

df_final = pd.concat([df_old, combined_df], ignore_index=True)
df_final = df_final.sort_values("Date").reset_index(drop=True)
print("\nfinal dataset shape:", df_final.shape)
print(df_final.head())
print(df_final.tail())
print(df_final.isnull().sum())

print("\nfinal dataset season distribution:")
print(df_final["Season_End_Year"].value_counts().sort_index())

duplicate_matches = df_final.duplicated(subset=["Date", "Home", "Away"])
print("\nDuplicate matches:", duplicate_matches.sum())

if duplicate_matches.sum() > 0:
    print(f"Duplicate matches found: {duplicate_matches.sum()}")
    print(f"Duplicate matches played: {df_final[duplicate_matches]}")

expected_season_year = df_final["Date"].dt.year + (df_final["Date"].dt.month > 7).astype(int)
season_mismatches = df_final["Season_End_Year"] != expected_season_year
print(f"\nSeason mismatches found: {season_mismatches.sum()}")

expected_result = (df_final["HomeGoals"].gt(df_final["AwayGoals"]).map({True: "H", False: "A"}))
expected_result = expected_result.where(df_final["HomeGoals"] != df_final["AwayGoals"], "D")

result_mismatches = df_final["FTR"] != expected_result
print("\nResult mismatches:", result_mismatches.sum())

if result_mismatches.sum() > 0:
    print(df_final[result_mismatches])


from pathlib import Path

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "premier-league-matches.csv"
df_final.to_csv(
    output_path,
    index=False
)
print(f"\nMaster dataset saved successfully!: {output_path}")
print(f"Total matches: {len(df_final)}")
