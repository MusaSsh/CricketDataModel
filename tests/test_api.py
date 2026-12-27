import itertools

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.simulator import load_config


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_teams_include_all_14_contenders(client):
    names = {t["team"] for t in client.get("/teams").json()}
    cfg = load_config()
    direct = {t for g in cfg["groups"].values() for t in g if not t.startswith("Qualifier")}
    qual = {t for g in cfg["qualifier"]["groups"].values() for t in g}
    assert direct | qual <= names


def test_match_probabilities_are_symmetric(client):
    a = client.post("/predict/match", json={"team1": "India", "team2": "Australia", "venue_city": "Cape Town"}).json()
    b = client.post("/predict/match", json={"team1": "Australia", "team2": "India", "venue_city": "Cape Town"}).json()
    assert a["team1_win_probability"] == pytest.approx(b["team2_win_probability"], abs=1e-4)


def test_home_advantage_helps_host(client):
    home = client.post("/predict/match", json={"team1": "South Africa", "team2": "England", "venue_city": "Durban"}).json()
    neutral = client.post("/predict/match", json={"team1": "South Africa", "team2": "England"}).json()
    assert home["team1_win_probability"] > neutral["team1_win_probability"]


def test_aliases_and_errors(client):
    assert client.post("/predict/match", json={"team1": "PAK", "team2": "afg"}).status_code == 200
    assert client.post("/predict/match", json={"team1": "Narnia", "team2": "India"}).status_code == 404
    assert client.post("/predict/match", json={"team1": "India", "team2": "India"}).status_code == 422
    assert client.post("/predict/match", json={"team1": "India", "team2": "Pakistan",
                                               "venue_city": "Lahore"}).status_code == 404


def test_stage_probabilities_add_up(client):
    r = client.post("/simulate", json={"simulations": 2000, "seed": 1}).json()
    tot = {k: sum(t[k] for t in r["teams"]) for k in
           ["world_cup", "group_stage", "super7", "semi_final", "final", "champion"]}
    assert tot == pytest.approx({"world_cup": 14, "group_stage": 12, "super7": 7,
                                 "semi_final": 4, "final": 2, "champion": 1}, abs=1e-6)


def test_seed_reproducible(client):
    a = client.post("/simulate", json={"simulations": 1000, "seed": 5}).json()
    b = client.post("/simulate", json={"simulations": 1000, "seed": 5}).json()
    assert a["teams"] == b["teams"]


def test_qualifier_override_and_validation(client):
    groups = {"X": ["West Indies", "Ireland", "Scotland", "Netherlands", "Nepal"],
              "Y": ["USA", "Oman", "Namibia", "UAE", "Canada"]}
    r = client.post("/simulate", json={"simulations": 1000, "qualifier_groups": groups})
    assert r.status_code == 200
    bad = client.post("/simulate", json={"simulations": 1000, "qualifier_groups": {"X": ["India"]}})
    assert bad.status_code == 422
    dup = dict(groups, Y=["West Indies", "Oman", "Namibia", "UAE", "Canada"])
    assert client.post("/simulate", json={"simulations": 1000, "qualifier_groups": dup}).status_code == 422


def test_winner_endpoint(client):
    r = client.get("/predict/winner?top=5").json()
    assert len(r["teams"]) == 5 and r["predicted_winner"] == r["teams"][0]["team"]


def test_fixture_list_is_complete():
    cfg = load_config()
    for g, teams in cfg["groups"].items():
        pairs = {frozenset((f["t1"], f["t2"])) for f in cfg["group_fixtures"] if f["t1"] in teams}
        assert pairs == {frozenset(p) for p in itertools.combinations(teams, 2)}, g
    s7 = {frozenset((f["t1"], f["t2"])) for f in cfg["super7_fixtures"]}
    assert s7 == {frozenset(p) for p in itertools.combinations(cfg["super7_slots"], 2)}
    for f in cfg["group_fixtures"] + cfg["super7_fixtures"] + cfg["super_series"] + cfg["knockouts"]:
        assert f["city"] in cfg["venue_country"]
