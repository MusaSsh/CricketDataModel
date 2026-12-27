"""Backtest: would this method have rated past World Cup winners sensibly?

For each past tournament the model is retrained on matches played before it
started, team states are frozen at that date, and the tournament is simulated
10,000 times. Hosts get home advantage in all their matches (approximation).
Afghanistan (absent from Cricsheet) gets the Elo of the weakest other Full
Member in the field.

Run:  python -m ml.backtest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.features import FEATURES, FeatureEngine, EloParams
from ml.model import LogitModel
from ml.paths import ARTIFACTS
from ml.train import TRAIN_START, load

TOURNAMENTS = {
    2011: {"start": "2011-02-19", "hosts": ["India", "Sri Lanka", "Bangladesh"], "winner": "India",
           "format": "groups_qf",
           "groups": [["Australia", "Pakistan", "New Zealand", "Sri Lanka", "Zimbabwe", "Canada", "Kenya"],
                      ["India", "South Africa", "England", "West Indies", "Bangladesh", "Ireland", "Netherlands"]]},
    2015: {"start": "2015-02-14", "hosts": ["Australia", "New Zealand"], "winner": "Australia",
           "format": "groups_qf",
           "groups": [["New Zealand", "Australia", "Sri Lanka", "Bangladesh", "England", "Afghanistan", "Scotland"],
                      ["India", "South Africa", "Pakistan", "West Indies", "Ireland", "Zimbabwe", "United Arab Emirates"]]},
    2019: {"start": "2019-05-30", "hosts": ["England"], "winner": "England", "format": "round_robin",
           "groups": [["England", "India", "Australia", "New Zealand", "Pakistan", "South Africa",
                       "Sri Lanka", "Bangladesh", "West Indies", "Afghanistan"]]},
    2023: {"start": "2023-10-05", "hosts": ["India"], "winner": "Australia", "format": "round_robin",
           "groups": [["India", "Australia", "South Africa", "New Zealand", "Pakistan", "Afghanistan",
                       "England", "Bangladesh", "Sri Lanka", "Netherlands"]]},
}
FULL = {"Australia", "Bangladesh", "England", "India", "New Zealand", "Pakistan", "South Africa",
        "Sri Lanka", "West Indies", "Zimbabwe", "Ireland"}


def prob_matrix(teams, hosts, model, eng):
    n = len(teams)
    P = np.zeros((n, n))
    rows = []
    for a in teams:
        for b in teams:
            country = a if a in hosts else (b if b in hosts else None)
            if a in hosts and b in hosts:
                country = None
            rows.append(eng.features(a, b, country))
    p = model.predict_proba(pd.DataFrame(rows)[FEATURES])
    return p.reshape(n, n)


def simulate(cfg, P, idx, rng, sims=10000):
    wins = np.zeros(len(idx))

    def play(a, b):
        return a if rng.random() < P[a, b] else b

    def rr(members):
        pts = {m: 0.0 for m in members}
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                pts[play(a, b)] += 2
        return sorted(members, key=lambda m: -(pts[m] + rng.random() * 0.5))

    for _ in range(sims):
        if cfg["format"] == "round_robin":
            t = rr([idx[x] for x in cfg["groups"][0]])
            champ = play(play(t[0], t[3]), play(t[1], t[2]))
        else:
            a = rr([idx[x] for x in cfg["groups"][0]])
            b = rr([idx[x] for x in cfg["groups"][1]])
            q1, q2, q3, q4 = play(a[0], b[3]), play(b[1], a[2]), play(b[0], a[3]), play(a[1], b[2])
            champ = play(play(q1, q2), play(q3, q4))
        wins[champ] += 1
    return wins / sims


def main():
    df = load()
    p = EloParams(**json.loads((ARTIFACTS / "model_info.json").read_text())["elo_params"])
    rng = np.random.default_rng(7)
    results = {}
    for year, cfg in TOURNAMENTS.items():
        before = df[df.date < cfg["start"]]
        eng = FeatureEngine(p)
        feats = eng.run(before)
        tr = feats[feats.date >= TRAIN_START]
        model = LogitModel().fit(tr[FEATURES], tr.y.values)
        teams = [t for g in cfg["groups"] for t in g]
        if "Afghanistan" in teams:
            eng.elo["Afghanistan"] = min(eng.rating(t) for t in teams if t in FULL)
            eng.played["Afghanistan"] = 50
        idx = {t: i for i, t in enumerate(teams)}
        P = prob_matrix(teams, cfg["hosts"], model, eng)
        champ = simulate(cfg, P, idx, rng)
        table = sorted(zip(teams, champ), key=lambda x: -x[1])
        rank = [t for t, _ in table].index(cfg["winner"]) + 1
        results[year] = {"actual_winner": cfg["winner"],
                         "winner_probability": round(float(champ[idx[cfg["winner"]]]), 3),
                         "winner_rank": rank,
                         "uniform_baseline": round(1 / len(teams), 3),
                         "top5": [(t, round(float(x), 3)) for t, x in table[:5]]}
        print(year, results[year])
    (ARTIFACTS / "backtest.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
