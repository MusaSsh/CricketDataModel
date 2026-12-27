"""Chronological feature engine.

`FeatureEngine` walks through matches in date order. For each match it first
records features using only what happened BEFORE that match, then updates its
state with the result. The same state, after the last match, is what the API
uses to describe each team today.

Features (all "team1 minus team2", so swapping the teams flips the sign):
    elo_diff   Elo rating difference (home advantage NOT included; see `home`)
    home       +1 team1 at home, -1 team2 at home, 0 neutral
    form_diff  recent over/under-performance against Elo expectation (EWMA)
    win10_diff share of the last 10 matches won (shrunk towards 0.5)
    cond_diff  how much better/worse than Elo the team does in this region
    h2h_diff   how much better/worse than Elo the team does against this opponent
    exp_diff   log of ODIs played (experience)
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

FEATURES = ["elo_diff", "home", "form_diff", "win10_diff", "cond_diff", "h2h_diff", "exp_diff"]

FULL_MEMBERS_2002 = {"Australia", "Bangladesh", "England", "India", "New Zealand", "Pakistan",
                     "South Africa", "Sri Lanka", "West Indies", "Zimbabwe"}

REGION = {
    "India": "subcontinent", "Pakistan": "subcontinent", "Sri Lanka": "subcontinent",
    "Bangladesh": "subcontinent", "United Arab Emirates": "subcontinent", "Nepal": "subcontinent",
    "Malaysia": "subcontinent", "Oman": "subcontinent", "Hong Kong": "subcontinent",
    "South Africa": "southern_africa", "Zimbabwe": "southern_africa", "Namibia": "southern_africa",
    "Kenya": "southern_africa",
    "Australia": "oceania", "New Zealand": "oceania", "Papua New Guinea": "oceania",
    "England": "europe", "Ireland": "europe", "Scotland": "europe", "Netherlands": "europe",
    "West Indies": "americas", "United States of America": "americas", "Canada": "americas",
}


@dataclass
class EloParams:
    k: float = 24.0             # update speed
    home_adv: float = 60.0      # Elo points added to the home side's expectation
    start_full: float = 1500.0  # starting rating, 2002 Full Members
    start_assoc: float = 1300.0 # starting rating, everyone else
    form_alpha: float = 0.15    # EWMA weight of the newest result
    cond_prior: float = 15.0    # pseudo-matches pulling region effect to 0
    h2h_prior: float = 8.0      # pseudo-matches pulling head-to-head effect to 0


def expected(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


@dataclass
class FeatureEngine:
    p: EloParams = field(default_factory=EloParams)

    def __post_init__(self):
        self.elo: dict[str, float] = {}
        self.form: dict[str, float] = defaultdict(float)
        self.last10: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
        self.played: dict[str, int] = defaultdict(int)
        self.cond_sum: dict[tuple, float] = defaultdict(float)
        self.cond_n: dict[tuple, int] = defaultdict(int)
        self.h2h: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=10))
        self.last_date: dict[str, str] = {}

    # ---------- state readers ----------
    def rating(self, team: str) -> float:
        if team not in self.elo:
            self.elo[team] = self.p.start_full if team in FULL_MEMBERS_2002 else self.p.start_assoc
        return self.elo[team]

    def win10(self, team: str) -> float:
        h = self.last10[team]
        return (sum(h) + 2.5) / (len(h) + 5)

    def cond(self, team: str, region: str) -> float:
        key = (team, region)
        return self.cond_sum[key] / (self.cond_n[key] + self.p.cond_prior)

    def h2h_effect(self, team: str, opp: str) -> float:
        h = self.h2h[(team, opp)]
        return sum(h) / (len(h) + self.p.h2h_prior)

    def features(self, t1: str, t2: str, country: str | None) -> dict:
        region = REGION.get(country or "", "other")
        home = 0
        if country:
            home = 1 if country == t1 else (-1 if country == t2 else 0)
        return {
            "elo_diff": self.rating(t1) - self.rating(t2),
            "home": home,
            "form_diff": self.form[t1] - self.form[t2],
            "win10_diff": self.win10(t1) - self.win10(t2),
            "cond_diff": self.cond(t1, region) - self.cond(t2, region),
            "h2h_diff": self.h2h_effect(t1, t2) - self.h2h_effect(t2, t1),
            "exp_diff": math.log1p(self.played[t1]) - math.log1p(self.played[t2]),
        }

    # ---------- state update ----------
    def update(self, t1: str, t2: str, t1_won: int, country: str | None, date: str) -> float:
        """Apply one result; returns the Elo expectation for team1 (with home)."""
        region = REGION.get(country or "", "other")
        home = 1 if country == t1 else (-1 if country == t2 else 0)
        diff = self.rating(t1) - self.rating(t2) + home * self.p.home_adv
        e1 = expected(diff)
        r1 = t1_won - e1
        self.elo[t1] += self.p.k * r1
        self.elo[t2] -= self.p.k * r1
        a = self.p.form_alpha
        for team, opp, res, won in ((t1, t2, r1, t1_won), (t2, t1, -r1, 1 - t1_won)):
            self.form[team] = (1 - a) * self.form[team] + a * res
            self.last10[team].append(won)
            self.played[team] += 1
            self.cond_sum[(team, region)] += res
            self.cond_n[(team, region)] += 1
            self.h2h[(team, opp)].append(res)
            self.last_date[team] = date
        return e1

    # ---------- bulk ----------
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Walk all matches; return one feature row per match (pre-match values)."""
        rows = []
        for r in df.itertuples(index=False):
            f = self.features(r.team1, r.team2, r.country)
            won = int(r.winner == r.team1)
            date = str(r.date)[:10]
            f["elo_expected"] = self.update(r.team1, r.team2, won, r.country, date)
            f.update(date=r.date, team1=r.team1, team2=r.team2, country=r.country, y=won)
            rows.append(f)
        return pd.DataFrame(rows)

    def snapshot(self) -> dict:
        """Everything the API needs to build features for future matches."""
        teams = sorted(self.elo)
        return {
            "params": self.p.__dict__,
            "teams": {
                t: {
                    "elo": round(self.elo[t], 4),
                    "form": round(self.form[t], 8),
                    "last10": list(self.last10[t]),
                    "played": self.played[t],
                    "last_match": self.last_date.get(t),
                    "cond": {reg: [round(self.cond_sum[(t, reg)], 8), self.cond_n[(t, reg)]]
                             for reg in set(REGION.values()) | {"other"} if self.cond_n[(t, reg)]},
                }
                for t in teams
            },
            "h2h": {f"{a}|{b}": [round(x, 8) for x in v] for (a, b), v in self.h2h.items() if v},
        }

    @classmethod
    def from_snapshot(cls, snap: dict) -> "FeatureEngine":
        eng = cls(EloParams(**snap["params"]))
        for t, s in snap["teams"].items():
            eng.elo[t] = s["elo"]
            eng.form[t] = s["form"]
            eng.last10[t].extend(s["last10"])
            eng.played[t] = s["played"]
            eng.last_date[t] = s["last_match"]
            for reg, (total, n) in s["cond"].items():
                eng.cond_sum[(t, reg)] = total
                eng.cond_n[(t, reg)] = n
        for key, v in snap["h2h"].items():
            a, b = key.split("|")
            eng.h2h[(a, b)].extend(v)
        return eng
