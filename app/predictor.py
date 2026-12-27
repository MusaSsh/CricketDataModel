"""Loads the trained artifacts and answers match-level questions."""
from __future__ import annotations

import json
import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ml.features import FEATURES, FeatureEngine
from ml.model import LogitModel
from ml.paths import ARTIFACTS

# Afghanistan has no Cricsheet matches. Their Elo comes from the ICC-rating
# mapping in training; experience is set to roughly their real ODI count.
AFGHANISTAN_ODIS_APPROX = 180

ALIASES = {"usa": "United States of America", "us": "United States of America",
           "uae": "United Arab Emirates", "nz": "New Zealand", "sa": "South Africa",
           "sl": "Sri Lanka", "wi": "West Indies", "aus": "Australia", "ind": "India",
           "pak": "Pakistan", "eng": "England", "ban": "Bangladesh", "afg": "Afghanistan",
           "zim": "Zimbabwe", "ire": "Ireland", "ned": "Netherlands", "nam": "Namibia"}


class Predictor:
    def __init__(self):
        self.model = joblib.load(ARTIFACTS / "match_model.joblib")
        self.info = json.loads((ARTIFACTS / "model_info.json").read_text())
        state = json.loads((ARTIFACTS / "team_state.json").read_text())
        self.engine = FeatureEngine.from_snapshot(state)
        self.drift_sd = float(state["strength_drift_sd"])
        self.imputed = state.get("imputed", {})
        if "Afghanistan" in self.imputed:
            self.engine.elo["Afghanistan"] = self.imputed["Afghanistan"]["elo"]
            self.engine.played["Afghanistan"] = AFGHANISTAN_ODIS_APPROX
        self.teams = sorted(self.engine.elo)

    # ---------- helpers ----------
    def resolve(self, name: str) -> str:
        key = name.strip().lower()
        if key in ALIASES:
            return ALIASES[key]
        for t in self.teams:
            if t.lower() == key:
                return t
        raise KeyError(name)

    def team_sd(self, team: str) -> float:
        """Uncertainty (Elo points) about a team's strength at the 2027 event."""
        extra = self.imputed.get(team, {}).get("fit", {}).get("resid_sd", 0.0)
        return math.sqrt(self.drift_sd ** 2 + extra ** 2)

    def ratings(self) -> list[dict]:
        rows = []
        for t in self.teams:
            last10 = list(self.engine.last10[t])
            rows.append({
                "team": t,
                "elo": round(self.engine.elo[t], 1),
                "recent_form": round(self.engine.form[t], 4),
                "last10_wins": sum(last10) if last10 else None,
                "last10_played": len(last10),
                "odis_in_dataset": 0 if t in self.imputed else self.engine.played[t],
                "last_match": self.engine.last_date.get(t),
                "imputed_from_icc_rating": t in self.imputed,
            })
        return sorted(rows, key=lambda r: -r["elo"])

    # ---------- match prediction ----------
    def features(self, t1: str, t2: str, country: str | None) -> pd.DataFrame:
        return pd.DataFrame([self.engine.features(t1, t2, country)])[FEATURES]

    def predict_match(self, t1: str, t2: str, country: str | None = None) -> dict:
        X = self.features(t1, t2, country)
        p = float(self.model.predict_proba(X)[0])
        out = {"team1": t1, "team2": t2, "venue_country": country,
               "team1_win_probability": round(p, 4), "team2_win_probability": round(1 - p, 4),
               "favourite": t1 if p >= 0.5 else t2,
               "features": {k: round(float(v), 4) for k, v in X.iloc[0].items()}}
        contrib = self.contributions(X)
        if contrib:
            out["logit_contributions"] = contrib
        return out

    def _linear(self):
        """(weights per raw feature) if the model is a plain logistic regression."""
        if not isinstance(self.model, LogitModel):
            return None
        scaler, lr = self.model.pipe.named_steps.values()
        return lr.coef_[0] / scaler.scale_

    def contributions(self, X: pd.DataFrame) -> dict | None:
        w = self._linear()
        if w is None:
            return None
        return {f: round(float(w[i] * X.iloc[0][f]), 4) for i, f in enumerate(FEATURES)}

    # ---------- tensors for the simulator ----------
    def base_logits(self, teams: list[str], countries: list[str | None]) -> tuple[np.ndarray, float]:
        """Logit of P(i beats j) at each venue country, plus the Elo weight.

        Returns (L[c, i, j], w_elo) so the simulator can add Elo perturbations:
        logit = L[c,i,j] + w_elo * (delta_i - delta_j).
        """
        rows = []
        for c in countries:
            for a in teams:
                for b in teams:
                    rows.append(self.engine.features(a, b, c))
        X = pd.DataFrame(rows)[FEATURES]
        n, k = len(teams), len(countries)
        w = self._linear()
        if w is not None:
            L = X.values @ w
            w_elo = float(w[FEATURES.index("elo_diff")])
        else:  # generic model: logit of its probability; approximate Elo weight
            p = np.clip(self.model.predict_proba(X), 1e-6, 1 - 1e-6)
            L = np.log(p / (1 - p))
            w_elo = math.log(10) / 400
        return L.reshape(k, n, n), w_elo


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()
