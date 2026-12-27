"""FastAPI service: 2027 Cricket World Cup winner prediction.

Run:  uvicorn app.main:app --reload    then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from app.predictor import get_predictor
from app.schemas import MatchRequest, MatchResponse, SimulationRequest, SimulationResponse
from app.simulator import SimSettings, Simulator, load_config
from ml.paths import ARTIFACTS

_cache: dict = {}


def _simulate(req: SimulationRequest) -> dict:
    pred = get_predictor()
    groups = None
    if req.qualifier_groups:
        try:
            groups = {g: [pred.resolve(t) for t in ts] for g, ts in req.qualifier_groups.items()}
        except KeyError as e:
            raise HTTPException(404, f"Unknown team: {e.args[0]}")
    try:
        res = Simulator(pred).run(SimSettings(
            simulations=req.simulations, seed=req.seed, no_result_rate=req.no_result_rate,
            strength_uncertainty=req.strength_uncertainty, qualifier_groups=groups))
    except ValueError as e:
        raise HTTPException(422, str(e))
    res["predicted_winner"] = res["teams"][0]["team"]
    return res


def default_forecast() -> dict:
    if "default" not in _cache:
        _cache["default"] = _simulate(SimulationRequest())
    return _cache["default"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()
    default_forecast()  # warm the cache so the first request is instant
    yield


app = FastAPI(
    title="CWC 2027 Winner Predictor",
    version="1.0.0",
    description="Machine-learning forecast of the ICC Men's Cricket World Cup 2027: a match model "
                "trained on 2,400+ men's ODIs plus a Monte Carlo simulation of the real format and fixtures.",
    lifespan=lifespan,
)


@app.get("/", tags=["meta"])
def root():
    f = default_forecast()
    top = f["teams"][0]
    return {"service": app.title, "predicted_winner": top["team"],
            "win_probability": top["champion"], "docs": "/docs"}


@app.get("/health", tags=["meta"])
def health():
    p = get_predictor()
    return {"status": "ok", "model": p.info["chosen_model"], "teams_rated": len(p.teams),
            "data_through": p.info["data"]["last"]}


@app.get("/predict/winner", response_model=SimulationResponse, tags=["prediction"])
def predict_winner(top: int = Query(20, ge=1, le=20, description="How many teams to return")):
    """Headline forecast: 20,000 simulated tournaments with default settings (cached)."""
    f = dict(default_forecast())
    f["teams"] = f["teams"][:top]
    return f


@app.post("/simulate", response_model=SimulationResponse, tags=["prediction"])
def simulate(req: SimulationRequest):
    """Run your own simulation: change the run count, seed, washout rate, strength drift or Qualifier groups."""
    return _simulate(req)


@app.post("/predict/match", response_model=MatchResponse, tags=["prediction"])
def predict_match(req: MatchRequest):
    """Probability that team1 beats team2, with each feature's push on the log-odds."""
    p = get_predictor()
    try:
        t1, t2 = p.resolve(req.team1), p.resolve(req.team2)
    except KeyError as e:
        raise HTTPException(404, f"Unknown team: {e.args[0]}. See GET /teams.")
    if t1 == t2:
        raise HTTPException(422, "team1 and team2 must differ")
    country = req.venue_country
    if req.venue_city:
        vc = load_config()["venue_country"]
        if req.venue_city not in vc:
            raise HTTPException(404, f"Unknown 2027 venue. Options: {sorted(k for k in vc if k != 'Neutral')}")
        country = vc[req.venue_city]
    return p.predict_match(t1, t2, country)


@app.get("/teams", tags=["data"])
def teams():
    """Current team ratings (Elo), recent form and data coverage."""
    return get_predictor().ratings()


@app.get("/tournament", tags=["data"])
def tournament():
    """Format, groups, venues and the fixture list used by the simulator."""
    return load_config()


@app.get("/model", tags=["data"])
def model_info():
    """Training data range, validation and test metrics, coefficients and World Cup backtests."""
    info = dict(get_predictor().info)
    bt = ARTIFACTS / "backtest.json"
    if bt.exists():
        info["world_cup_backtests"] = json.loads(bt.read_text())
    return info
