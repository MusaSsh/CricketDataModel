from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class MatchRequest(BaseModel):
    team1: str = Field(examples=["India"])
    team2: str = Field(examples=["South Africa"])
    venue_city: str | None = Field(None, description="A 2027 venue, e.g. 'Johannesburg'. Sets home advantage.",
                                   examples=["Johannesburg"])
    venue_country: str | None = Field(None, description="Any country; used if venue_city is not given.")


class MatchResponse(BaseModel):
    team1: str
    team2: str
    venue_country: str | None
    team1_win_probability: float
    team2_win_probability: float
    favourite: str
    features: dict[str, float]
    logit_contributions: dict[str, float] | None = None


class SimulationRequest(BaseModel):
    simulations: int = Field(20000, ge=1000, le=200000)
    seed: int | None = Field(2027, description="Fix for repeatable results; null for a fresh run.")
    no_result_rate: float = Field(0.03, ge=0, le=0.3, description="Chance a league match is washed out.")
    strength_uncertainty: bool = Field(True, description="Let team strength drift before Oct 2027.")
    qualifier_groups: dict[str, list[str]] | None = Field(
        None, description="Override the two five-team Qualifier groups, e.g. once the Play-off is decided.")

    @model_validator(mode="after")
    def check_groups(self):
        if self.qualifier_groups is not None:
            groups = list(self.qualifier_groups.values())
            if len(groups) != 2 or any(len(g) != 5 for g in groups):
                raise ValueError("qualifier_groups needs exactly two groups of five teams")
        return self


class TeamOdds(BaseModel):
    team: str
    elo: float
    world_cup: float
    group_stage: float
    super7: float
    semi_final: float
    final: float
    champion: float


class SimulationResponse(BaseModel):
    simulations: int
    seed: int | None
    no_result_rate: float
    strength_uncertainty: bool
    qualifier_groups: dict[str, list[str]]
    predicted_winner: str
    teams: list[TeamOdds]
