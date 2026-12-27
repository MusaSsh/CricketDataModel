"""Monte Carlo simulation of the 2027 World Cup, Qualifier included.

Every simulated tournament:
  1. Draws each team's strength for October 2027: today's Elo plus a random
     offset (sd = how much Elo typically moves in 11 months).
  2. Plays the Qualifier (two groups of five, semis, final) on neutral ground.
  3. Plays the Super Series in Windhoek, the Group Stage, the Super 7 and the
     knockouts with the real fixture list and venues, so host teams get home
     advantage exactly where they play at home.
All simulations in a batch run side by side as numpy arrays.

Group-stage ties on points are broken at random (net run rate is not modelled).
A league match can be washed out (1 point each) with probability
`no_result_rate`; knockouts have reserve days and always produce a winner.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from app.predictor import Predictor
from ml.paths import CONFIG

STAGES = ["world_cup", "group_stage", "super7", "semi_final", "final", "champion"]


def load_config() -> dict:
    return json.loads((CONFIG / "tournament_2027.json").read_text())


@dataclass
class SimSettings:
    simulations: int = 20000
    seed: int | None = 2027
    no_result_rate: float = 0.03
    strength_uncertainty: bool = True
    qualifier_groups: dict | None = None  # override the assumed Qualifier groups
    batch: int = 2000


@dataclass
class Simulator:
    predictor: Predictor
    config: dict = field(default_factory=load_config)

    def __post_init__(self):
        cfg = self.config
        self.vc = cfg["venue_country"]
        self.countries = [None, "South Africa", "Zimbabwe", "Namibia"]
        self.cidx = {c: i for i, c in enumerate(self.countries)}

    def _country(self, city: str) -> int:
        return self.cidx[self.vc.get(city)]

    def run(self, s: SimSettings) -> dict:
        cfg = self.config
        qgroups = s.qualifier_groups or cfg["qualifier"]["groups"]
        qa, qb = list(qgroups.values())
        direct = [t for g in cfg["groups"].values() for t in g if not t.startswith("Qualifier")]
        teams = direct + qa + qb
        if len(set(teams)) != len(teams):
            raise ValueError("a team appears twice")
        idx = {t: i for i, t in enumerate(teams)}
        L, w_elo = self.predictor.base_logits(teams, self.countries)
        sd = np.array([self.predictor.team_sd(t) if s.strength_uncertainty else 0.0 for t in teams])
        rng = np.random.default_rng(s.seed)

        N = len(teams)
        counts = {st: np.zeros(N) for st in STAGES}
        points_total = np.zeros(N)
        done = 0
        while done < s.simulations:
            S = min(s.batch, s.simulations - done)
            res = self._batch(S, rng, L, w_elo, sd, idx, qa, qb, s.no_result_rate)
            for st in STAGES:
                counts[st] += res[st]
            done += S

        rows = []
        for t, i in idx.items():
            row = {"team": t, "elo": round(self.predictor.engine.elo[t], 1)}
            for st in STAGES:
                row[st] = round(counts[st][i] / s.simulations, 4)
            rows.append(row)
        rows.sort(key=lambda r: (-r["champion"], -r["final"], -r["semi_final"], -r["world_cup"]))
        return {"simulations": s.simulations, "seed": s.seed, "no_result_rate": s.no_result_rate,
                "strength_uncertainty": s.strength_uncertainty, "qualifier_groups": qgroups,
                "teams": rows}

    # ------------------------------------------------------------------
    def _batch(self, S, rng, L, w_elo, sd, idx, qa, qb, nr_rate):
        cfg = self.config
        N = L.shape[1]
        delta = rng.normal(0, 1, (S, N)) * sd
        logit = L[None] + w_elo * (delta[:, None, :, None] - delta[:, None, None, :])
        P = 1 / (1 + np.exp(-logit))  # P[s, c, i, j] = P(i beats j) in country c
        ar = np.arange(S)
        out = {st: np.zeros(N) for st in STAGES}

        def full(x):
            return np.full(S, idx[x]) if isinstance(x, str) else x

        def play(t1, t2, c, league=True):
            t1, t2 = full(t1), full(t2)
            p = P[ar, c, t1, t2]
            win1 = rng.random(S) < p
            winner = np.where(win1, t1, t2)
            loser = np.where(win1, t2, t1)
            nr = (rng.random(S) < nr_rate) if league else np.zeros(S, bool)
            return winner, loser, nr, t1, t2

        def score(pts, result):
            winner, loser, nr, t1, t2 = result
            np.add.at(pts, (ar, winner), np.where(nr, 0, 2))
            np.add.at(pts, (ar, t1), np.where(nr, 1, 0))
            np.add.at(pts, (ar, t2), np.where(nr, 1, 0))

        def rank(pts, members):
            """members: (S, k) team indices -> (S, k) sorted best first."""
            key = pts[ar[:, None], members] + rng.random(members.shape) * 0.5
            order = np.argsort(-key, axis=1)
            return np.take_along_axis(members, order, axis=1)

        def round_robin(members, pts, c):
            k = members.shape[1]
            for a in range(k):
                for b in range(a + 1, k):
                    score(pts, play(members[:, a], members[:, b], c))

        # ---- Qualifier (neutral) ----
        pts = np.zeros((S, N))
        ga = np.tile([idx[t] for t in qa], (S, 1))
        gb = np.tile([idx[t] for t in qb], (S, 1))
        round_robin(ga, pts, 0)
        round_robin(gb, pts, 0)
        ra, rb = rank(pts, ga), rank(pts, gb)
        sf1 = play(ra[:, 0], rb[:, 1], 0, league=False)
        sf2 = play(rb[:, 0], ra[:, 1], 0, league=False)
        fin = play(sf1[0], sf2[0], 0, league=False)
        q_champ, q_second = fin[0], fin[1]
        third, fourth = sf1[1], sf2[1]
        for arr in (q_champ, q_second, third, fourth):
            np.add.at(out["world_cup"], arr, 1)

        # ---- Super Series (Windhoek): QF1=2nd, QF2=3rd, QF3=4th ----
        slot = {"QF1": q_second, "QF2": third, "QF3": fourth}
        pts = np.zeros((S, N))
        for fx in cfg["super_series"]:
            score(pts, play(slot[fx["t1"]], slot[fx["t2"]], self._country(fx["city"])))
        ss_winner = rank(pts, np.stack([q_second, third, fourth], axis=1))[:, 0]
        placeholders = {"Qualifier A": q_champ, "Qualifier B": ss_winner}

        # ---- Group stage ----
        def team_arr(name):
            return placeholders[name] if name in placeholders else np.full(S, idx[name])

        group_members = {g: np.stack([team_arr(t) for t in ts], axis=1) for g, ts in cfg["groups"].items()}
        for g, m in group_members.items():
            for j, name in enumerate(cfg["groups"][g]):
                if name not in placeholders:  # qualifiers were counted above
                    np.add.at(out["world_cup"], m[:, j], 1)
                np.add.at(out["group_stage"], m[:, j], 1)
        pts = np.zeros((S, N))
        for fx in cfg["group_fixtures"]:
            score(pts, play(team_arr(fx["t1"]), team_arr(fx["t2"]), self._country(fx["city"])))
        ranked = {g: rank(pts, m) for g, m in group_members.items()}
        fourth_a, fourth_b = ranked["A"][:, 3], ranked["B"][:, 3]
        key_a = pts[ar, fourth_a] + rng.random(S) * 0.5
        key_b = pts[ar, fourth_b] + rng.random(S) * 0.5
        best4 = np.where(key_a > key_b, fourth_a, fourth_b)
        best4_group = np.where(key_a > key_b, "A", "B")

        # ---- Super 7 slot assignment ----
        seeds = cfg["super7_slots"]
        slot_names = list(seeds)
        seeded_idx = {name: idx[t] for name, t in seeds.items()}
        assign = np.zeros((S, 7), dtype=int)
        topA, topB = ranked["A"][:, :3], ranked["B"][:, :3]
        for s_ in range(S):
            qualified = {"A": list(topA[s_]), "B": list(topB[s_])}
            qualified[best4_group[s_]].append(best4[s_])
            q_all = set(qualified["A"]) | set(qualified["B"])
            filled, free = {}, []
            for k, name in enumerate(slot_names):
                if seeded_idx[name] in q_all:
                    filled[k] = seeded_idx[name]
                else:
                    free.append(k)
            spare_a = [t for t in qualified["A"] if t not in filled.values()]
            spare_b = [t for t in qualified["B"] if t not in filled.values()]
            for k in free:  # same-group replacement first
                grp = "A" if slot_names[k].startswith("A") and slot_names[k] != "AB4" else (
                    "B" if slot_names[k].startswith("B") else None)
                pool = spare_a if grp == "A" else spare_b if grp == "B" else None
                if not pool:
                    pool = spare_a if spare_a else spare_b
                filled[k] = pool.pop(0)
            assign[s_] = [filled[k] for k in range(7)]
        for j in range(7):
            np.add.at(out["super7"], assign[:, j], 1)
        sl = {name: assign[:, k] for k, name in enumerate(slot_names)}

        pts = np.zeros((S, N))
        for fx in cfg["super7_fixtures"]:
            score(pts, play(sl[fx["t1"]], sl[fx["t2"]], self._country(fx["city"])))
        table = rank(pts, assign)
        for j in range(4):
            np.add.at(out["semi_final"], table[:, j], 1)

        ko = {f"S7-{k+1}": table[:, k] for k in range(4)}
        sf1 = play(ko["S7-1"], ko["S7-4"], self._country("Cape Town"), league=False)
        sf2 = play(ko["S7-2"], ko["S7-3"], self._country("Tshwane"), league=False)
        for w in (sf1[0], sf2[0]):
            np.add.at(out["final"], w, 1)
        final = play(sf1[0], sf2[0], self._country("Johannesburg"), league=False)
        np.add.at(out["champion"], final[0], 1)
        return out
