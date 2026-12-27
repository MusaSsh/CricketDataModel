"""Match-outcome model: P(team1 beats team2).

Two learners are blended:
  * Logistic regression, no intercept, on antisymmetric features. Swapping the
    teams flips every feature's sign, so P(A beats B) = 1 - P(B beats A) exactly.
  * Histogram gradient boosting, trained on every match twice (as played and
    with the teams swapped) and averaged over both orientations at prediction
    time, which gives the same symmetry.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import FEATURES


def _flip(X: pd.DataFrame) -> pd.DataFrame:
    return -X[FEATURES]  # every feature is "team1 minus team2"


class LogitModel:
    name = "logistic"

    def __init__(self, C: float = 1.0):
        self.pipe = make_pipeline(StandardScaler(with_mean=False),
                                  LogisticRegression(C=C, fit_intercept=False, max_iter=2000))

    def fit(self, X, y):
        Xa = pd.concat([X, _flip(X)])
        ya = np.concatenate([y, 1 - y])
        self.pipe.fit(Xa[FEATURES], ya)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.pipe.predict_proba(X[FEATURES])[:, 1]

    def coefficients(self) -> dict:
        scaler, lr = self.pipe.named_steps.values()
        return {f: round(float(c), 4) for f, c in zip(FEATURES, lr.coef_[0])}


class BoostModel:
    name = "gradient_boosting"

    def __init__(self, **kw):
        params = dict(max_iter=250, learning_rate=0.04, max_depth=3, min_samples_leaf=40,
                      l2_regularization=1.0, random_state=7)
        params.update(kw)
        self.clf = HistGradientBoostingClassifier(**params)

    def fit(self, X, y):
        Xa = pd.concat([X, _flip(X)])
        ya = np.concatenate([y, 1 - y])
        self.clf.fit(Xa[FEATURES], ya)
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self.clf.predict_proba(X[FEATURES])[:, 1]
        q = self.clf.predict_proba(_flip(X)[FEATURES])[:, 1]
        return (p + (1 - q)) / 2


class BlendModel:
    name = "blend"

    def __init__(self, weight_logit: float = 0.5, C: float = 1.0, **boost_kw):
        self.w = weight_logit
        self.logit = LogitModel(C=C)
        self.boost = BoostModel(**boost_kw)

    def fit(self, X, y):
        self.logit.fit(X, y)
        self.boost.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.w * self.logit.predict_proba(X) + (1 - self.w) * self.boost.predict_proba(X)
