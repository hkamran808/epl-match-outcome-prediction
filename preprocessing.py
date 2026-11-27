import pandas as pd
df = pd.read_csv("data\\premier-league-matches.csv")

TEAM_MAPPING = {
    "Man City": "Manchester City",
    "Man United": "Manchester Utd",
    "Newcastle": "Newcastle Utd",
    "Nott'm Forest": "Nott'ham Forest",
    "Sheffield United": "Sheffield Utd",
    "Ipswich": "Ipswich Town",
    "Leeds": "Leeds United",
    "Leicester": "Leicester City"
}

def standardize_teams(df):
    df = df.copy()
    df["Home"] = df["Home"].replace(TEAM_MAPPING)
    df["Away"] = df["Away"].replace(TEAM_MAPPING)

    return df