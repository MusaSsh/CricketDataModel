# CWC 2027 Winner Predictor

A FastAPI service that forecasts the ICC Men's Cricket World Cup 2027 (South Africa, Zimbabwe, Namibia; 2 Oct – 21 Nov 2027).

It does this in two steps. A machine-learning model gives the probability that one team beats another. A Monte Carlo simulator then plays the whole event 20,000 times, Qualifier included, using the real format, groups, fixtures and venues.

**Current forecast** (20,000 simulations, seed 2027, data to 25 Oct 2026):

| Team | Win the Cup | Reach final | Reach semis |
|---|---|---|---|
| South Africa | 25.3% | 44.1% | 71.9% |
| India | 18.9% | 35.4% | 63.1% |
| New Zealand | 16.1% | 31.0% | 58.5% |
| Australia | 14.9% | 29.3% | 56.2% |
| Pakistan | 11.1% | 23.3% | 48.2% |

South Africa leads only because the whole tournament is at home for them. On neutral grounds India would be the favourite (22.2%) and South Africa would drop to 12.0%.

## Quick start

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

Trained artifacts are included. To rebuild everything from the raw data, first save the source match table as `data/raw/source_odi_matches.csv` (it is not redistributed here; get it from the repo linked under Data, or rebuild it from Cricsheet), then:

```bash
python -m ml.prepare_data   # clean results file
python -m ml.train          # tune Elo, compare models, fit, save artifacts
python -m ml.backtest       # replay the 2011/2015/2019/2023 World Cups
pytest -q                   # 13 tests
```

With Docker: `docker build -t cwc2027 . && docker run -p 8000:8000 cwc2027`

## Deploy to Vercel

Vercel detects the FastAPI `app` in `app/main.py` automatically. Import the repo in Vercel (no build settings needed) or run `vercel deploy`. `.vercelignore` keeps tests and raw data out of the function bundle.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Headline winner and probability |
| GET | `/predict/winner?top=N` | Stage-by-stage odds for every team (cached default run) |
| POST | `/simulate` | Your own run: `simulations`, `seed`, `no_result_rate`, `strength_uncertainty`, `qualifier_groups` |
| POST | `/predict/match` | `{"team1","team2","venue_city"}` → win probability plus each feature's contribution |
| GET | `/teams` | Elo ratings, form, data coverage |
| GET | `/tournament` | Format, groups, venues and fixtures used |
| GET | `/model` | Data range, metrics, coefficients, backtests |
| GET | `/health` | Liveness |

Example:

```bash
curl -X POST localhost:8000/predict/match -H 'content-type: application/json' \
  -d '{"team1":"Pakistan","team2":"India","venue_city":"Johannesburg"}'
```

Once the Qualifier Play-off (Nepal, Dec 2026) is decided, post the real Qualifier groups to `/simulate`:

```json
{"qualifier_groups": {"A": ["West Indies","Scotland","Netherlands","Namibia","UAE"],
                      "B": ["Ireland","USA","Oman","Nepal","Canada"]}}
```

## Layout

```
app/   FastAPI app, predictor, simulator, tournament config (fixtures)
ml/    data prep, feature engine, models, training, backtest
data/  raw source table, ICC rankings, processed results
artifacts/  trained model, team state, metrics, backtests, sensitivity
tests/ pytest suite
```

## Data

- Match results: men's ODIs from [Cricsheet](https://cricsheet.org) (ODC-By licence; credit Cricsheet when you share them), June 2002 – 25 Oct 2026, taken from the match table in [linganilibang/cricket-odi-prediction](https://github.com/linganilibang/cricket-odi-prediction). Only raw facts are used (teams, date, venue, winner); all features are rebuilt here.
- Cricsheet has no Afghanistan matches. Afghanistan's Elo is mapped from the ICC ODI rating (May 2026 annual update) using a fit across the other 19 ranked teams (R² 0.98).
- Format, groups and fixtures: ICC announcements (see `app/config/tournament_2027.json`).

## Limitations

- No player-level data (squads, injuries, form of individuals), no pitch or weather data.
- Group-stage ties on points are broken at random (net run rate isn't modelled).
- Assumed: Qualifier groups (seeded by ICC rank), Play-off qualifiers, and that "Qualifier A" is the Qualifier champion and "Qualifier B" the Super Series winner.
- ODIs played after 25 Oct 2026 are not in the data yet.
