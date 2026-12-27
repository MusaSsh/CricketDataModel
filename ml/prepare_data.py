"""Step 1: turn the source match table into a clean results file.

Input : data/raw/source_odi_matches.csv  (one row per men's ODI with a winner,
        built from Cricsheet by github.com/linganilibang/cricket-odi-prediction)
Output: data/processed/odi_results.csv   (date, team1, team2, winner, venue,
        city, country, toss_winner)

Only raw facts are kept (who played, where, when, who won, who won the toss).
Every engineered feature is rebuilt from scratch in ml/features.py.
"""
from __future__ import annotations

import pandas as pd

from ml.paths import PROCESSED, RAW

# Cities with no missing data but never marked as anyone's home ground.
EXTRA_CITY_COUNTRY = {
    "Ayr": "Scotland",
    "Bangi": "Malaysia",
    "Canterbury": "England",
    "Chelmsford": "England",
    "Dharmasala": "India",
    "Kathmandu": "Nepal",
    "Kuala Lumpur": "Malaysia",
    "Lincoln": "New Zealand",
    "Pietermaritzburg": "South Africa",
    "Taunton": "England",
}

# A few rows have a venue but no city.
VENUE_CITY = {
    "Harare Sports Club": "Harare",
    "Rangiri Dambulla International Stadium": "Dambulla",
    "Sydney Cricket Ground": "Sydney",
    "Melbourne Cricket Ground": "Melbourne",
    "Adelaide Oval": "Adelaide",
    "Dubai International Cricket Stadium": "Dubai",
    "Pallekele International Cricket Stadium": "Pallekele",
    "Sharjah Cricket Stadium": "Sharjah",
    "Multan Cricket Stadium": "Multan",
    "Rawalpindi Cricket Stadium": "Rawalpindi",
    "Queenstown Events Centre": "Queenstown",
    "Chittagong Divisional Stadium": "Chattogram",
    "Dubai Sports City Cricket Stadium": "Dubai",
    "Mombasa Sports Club Ground": "Mombasa",
    "Galle International Stadium": "Galle",
    "Perth Stadium": "Perth",
    "Sheikhupura Stadium": "Sheikhupura",
    "Bulawayo Athletic Club": "Bulawayo",
}

# Cities whose ground is used as a neutral venue by default; a team only counts
# as "home" there if it is the country itself (e.g. UAE in Dubai).
NEUTRAL_HUB_COUNTRY = {"Dubai": "United Arab Emirates", "Sharjah": "United Arab Emirates",
                       "Abu Dhabi": "United Arab Emirates", "Chattogram": "Bangladesh",
                       "Mombasa": "Kenya", "Sheikhupura": "Pakistan"}

NON_NATIONAL = {"Asia XI", "Africa XI", "ICC World XI"}


def build() -> pd.DataFrame:
    src = pd.read_csv(RAW / "source_odi_matches.csv")
    src = src[~src.team_a.isin(NON_NATIONAL) & ~src.team_b.isin(NON_NATIONAL)].copy()

    src["city"] = src["city"].fillna("")
    missing = src.city == ""
    src.loc[missing, "city"] = src.loc[missing, "venue"].map(VENUE_CITY).fillna("")

    # City -> country, learned from the matches where the source marked a home side.
    home = src[src.home_a != 0]
    host = home.apply(lambda r: r.team_a if r.home_a == 1 else r.team_b, axis=1)
    city_country = host.groupby(home.city).agg(lambda s: s.value_counts().index[0]).to_dict()
    city_country.update(EXTRA_CITY_COUNTRY)
    for c, ctry in NEUTRAL_HUB_COUNTRY.items():
        city_country.setdefault(c, ctry)
    src["country"] = src.city.map(city_country).fillna("Unknown")

    winner = src.apply(lambda r: r.team_a if r.a_won == 1 else r.team_b, axis=1)
    toss = src.apply(lambda r: r.team_a if r.toss_a == 1 else (r.team_b if r.toss_a == -1 else ""), axis=1)
    out = pd.DataFrame({
        "match_id": src.match_id,
        "date": pd.to_datetime(src.date),
        "team1": src.team_a,
        "team2": src.team_b,
        "winner": winner,
        "venue": src.venue,
        "city": src.city,
        "country": src.country,
        "toss_winner": toss,
    }).sort_values(["date", "match_id"]).reset_index(drop=True)
    return out


def main() -> None:
    df = build()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "odi_results.csv", index=False)
    unknown = (df.country == "Unknown").sum()
    print(f"{len(df)} matches {df.date.min().date()} -> {df.date.max().date()}, "
          f"{df.team1.nunique()} teams, {unknown} with unknown country")


if __name__ == "__main__":
    main()
