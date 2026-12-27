"""Step 2: tune, evaluate and fit the match model, then save artifacts.

Time-based split (no shuffling, the future never trains the past):
    burn-in    2002-06 .. 2004-12   ratings warm up, not used for training
    train      2005-01 .. 2021-12
    validate   2022-01 .. 2023-12   used to pick Elo settings and the model
    test       2024-01 .. latest    touched once, for the reported numbers

Run:  python -m ml.train
"""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from ml.features import FEATURES, EloParams, FeatureEngine
from ml.model import BlendModel, BoostModel, LogitModel
from ml.paths import ARTIFACTS, PROCESSED, RAW

TRAIN_START, VAL_START, TEST_START = "2005-01-01", "2022-01-01", "2024-01-01"


def load() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "odi_results.csv", parse_dates=["date"])
    return df.sort_values(["date", "match_id"]).reset_index(drop=True)


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "log_loss": round(float(log_loss(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "accuracy": round(float(accuracy_score(y, p > 0.5)), 4),
        "auc": round(float(roc_auc_score(y, p)), 4),
    }


def calibration(y, p, bins=(0, .2, .35, .5, .65, .8, 1.0)) -> list:
    # Fold onto the favourite's side so each bin is "favourite given X%".
    fav_p = np.where(p >= .5, p, 1 - p)
    fav_won = np.where(p >= .5, y, 1 - y)
    out = []
    edges = [.5, .6, .7, .8, .9, 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (fav_p >= lo) & (fav_p < hi if hi < 1 else fav_p <= hi)
        if m.sum():
            out.append({"bin": f"{int(lo*100)}-{int(hi*100)}%", "n": int(m.sum()),
                        "predicted": round(float(fav_p[m].mean()), 3),
                        "actual": round(float(fav_won[m].mean()), 3)})
    return out


def tune_elo(df: pd.DataFrame) -> EloParams:
    """Grid search on the pure-Elo forecast's log loss over train+validation years."""
    mask = (df.date >= TRAIN_START) & (df.date < TEST_START)
    best, best_ll = None, 9.0
    grid = itertools.product([16, 20, 24, 28, 32, 40], [0, 40, 60, 80, 100, 120], [1000, 1100, 1200, 1300])
    for k, h, sa in grid:
        p = EloParams(k=k, home_adv=h, start_assoc=sa)
        feats = FeatureEngine(p).run(df)
        ll = log_loss(feats.y[mask], feats.elo_expected[mask])
        if ll < best_ll:
            best, best_ll = p, ll
    print(f"best Elo: k={best.k} home={best.home_adv} start_assoc={best.start_assoc} ll={best_ll:.4f}")
    return best


def strength_drift(df: pd.DataFrame, p: EloParams, days: int = 330) -> float:
    """Std-dev of a team's Elo change over ~11 months (Dec 2026 -> Nov 2027).

    Used by the simulator: a team's strength next October is not its strength
    today, so each simulated tournament draws a fresh offset per team.
    """
    eng = FeatureEngine(p)
    hist = []
    for r in df.itertuples(index=False):
        eng.update(r.team1, r.team2, int(r.winner == r.team1), r.country, str(r.date)[:10])
        for t in (r.team1, r.team2):
            hist.append((t, r.date, eng.elo[t]))
    h = pd.DataFrame(hist, columns=["team", "date", "elo"])
    h = h[h.date >= "2008-01-01"]
    changes = []
    for team, g in h.groupby("team"):
        if len(g) < 100:
            continue
        g = g.set_index("date").elo
        g = g[~g.index.duplicated(keep="last")]
        monthly = g.resample("30D").last().dropna()
        step = max(1, round(days / 30))
        d = (monthly.shift(-step) - monthly).dropna()
        changes.extend(d.tolist())
    return float(np.std(changes))


def afghanistan_rating(snapshot: dict) -> dict:
    """Cricsheet has no Afghanistan matches, so map their ICC rating onto the Elo scale.

    Fit Elo ~ a + b * ICC rating on every other team in the ICC table, then read
    off Afghanistan's value.
    """
    icc = pd.read_csv(RAW / "icc_odi_rankings_2026.csv")
    icc["elo"] = icc.team.map(lambda t: snapshot["teams"].get(t, {}).get("elo"))
    fit = icc.dropna(subset=["elo"])
    b, a = np.polyfit(fit.rating, fit.elo, 1)
    resid = fit.elo - (a + b * fit.rating)
    afg_icc = float(icc.loc[icc.team == "Afghanistan", "rating"].iloc[0])
    return {
        "elo": round(float(a + b * afg_icc), 1),
        "icc_rating": afg_icc,
        "fit": {"intercept": round(float(a), 2), "slope": round(float(b), 3),
                "r2": round(float(1 - resid.var() / fit.elo.var()), 3),
                "resid_sd": round(float(resid.std()), 1), "teams": int(len(fit))},
    }


def main() -> None:
    df = load()
    params = tune_elo(df)
    feats = FeatureEngine(params).run(df)

    tr = feats[(feats.date >= TRAIN_START) & (feats.date < VAL_START)]
    va = feats[(feats.date >= VAL_START) & (feats.date < TEST_START)]
    te = feats[feats.date >= TEST_START]
    print(f"train {len(tr)}  validate {len(va)}  test {len(te)}")

    candidates = {
        "logistic": lambda: LogitModel(C=1.0),
        "gradient_boosting": lambda: BoostModel(),
        "blend_50_50": lambda: BlendModel(0.5),
        "blend_70_30": lambda: BlendModel(0.7),
    }
    report = {"elo_only": {"validate": metrics(va.y, va.elo_expected),
                           "test": metrics(te.y, te.elo_expected)}}
    for name, make in candidates.items():
        m = make().fit(tr[FEATURES], tr.y.values)
        report[name] = {"validate": metrics(va.y, m.predict_proba(va))}
    chosen = min(candidates, key=lambda n: report[n]["validate"]["log_loss"])
    print("validation log loss:", {k: v["validate"]["log_loss"] for k, v in report.items()})
    print("chosen:", chosen)

    # Refit chosen on train+validate, score the untouched test years once.
    trva = pd.concat([tr, va])
    for name, make in candidates.items():
        m = make().fit(trva[FEATURES], trva.y.values)
        report[name]["test"] = metrics(te.y, m.predict_proba(te))
        if name == chosen:
            test_pred = m.predict_proba(te)
    print("test:", json.dumps({k: v["test"] for k, v in report.items()}, indent=1))

    # Final model: every match from 2005 on.
    full = feats[feats.date >= TRAIN_START]
    final = candidates[chosen]().fit(full[FEATURES], full.y.values)

    eng = FeatureEngine(params)
    eng.run(df)
    snap = eng.snapshot()
    afg = afghanistan_rating(snap)
    drift = strength_drift(df, params)
    print(f"Afghanistan Elo from ICC rating: {afg}")
    print(f"11-month strength drift (Elo sd): {drift:.1f}")

    logit_coefs = final.logit.coefficients() if hasattr(final, "logit") else (
        final.coefficients() if hasattr(final, "coefficients") else {})

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(final, ARTIFACTS / "match_model.joblib")
    snap["imputed"] = {"Afghanistan": afg}
    snap["strength_drift_sd"] = round(drift, 1)
    (ARTIFACTS / "team_state.json").write_text(json.dumps(snap, indent=1))
    info = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"matches": int(len(df)), "first": str(df.date.min().date()),
                 "last": str(df.date.max().date()), "teams": int(df.team1.nunique())},
        "split": {"train": [TRAIN_START, VAL_START], "validate": [VAL_START, TEST_START],
                  "test": [TEST_START, str(df.date.max().date())],
                  "sizes": {"train": len(tr), "validate": len(va), "test": len(te)}},
        "elo_params": params.__dict__,
        "features": FEATURES,
        "chosen_model": chosen,
        "metrics": report,
        "test_calibration": calibration(te.y.values, test_pred),
        "logistic_coefficients": logit_coefs,
        "afghanistan": afg,
        "strength_drift_sd": round(drift, 1),
    }
    (ARTIFACTS / "model_info.json").write_text(json.dumps(info, indent=1))
    print("saved artifacts to", ARTIFACTS)


if __name__ == "__main__":
    main()
