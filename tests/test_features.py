import pandas as pd
import pytest

from ml.features import FeatureEngine


def _matches():
    return pd.DataFrame([
        {"date": "2020-01-01", "team1": "India", "team2": "Australia", "winner": "India", "country": "India"},
        {"date": "2020-01-03", "team1": "Australia", "team2": "India", "winner": "Australia", "country": "India"},
    ])


def test_first_match_has_no_information():
    rows = FeatureEngine().run(_matches())
    first = rows.iloc[0]
    assert first.elo_diff == 0 and first.form_diff == 0 and first.h2h_diff == 0


def test_features_use_only_past_results():
    eng = FeatureEngine()
    rows = eng.run(_matches())
    # Second row reflects India's earlier win but not its own result.
    assert rows.iloc[1].elo_diff < 0  # Australia (team1) now rated below India
    assert rows.iloc[1].home == -1   # India at home


def test_snapshot_round_trip():
    eng = FeatureEngine()
    eng.run(_matches())
    clone = FeatureEngine.from_snapshot(eng.snapshot())
    assert clone.features("India", "Australia", None) == pytest.approx(eng.features("India", "Australia", None), abs=1e-3)
