from pydantic import BaseModel, Field, ConfigDict

from app.config import (
    DEFAULT_TOP_K,
    DEFAULT_SEMANTIC_WEIGHT
)


class RecommendationRequest(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Demande du client"
    )

    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=20
    )

    semantic_weight: float = Field(
        default=DEFAULT_SEMANTIC_WEIGHT,
        ge=0.0,
        le=1.0
    )


class ExtractedCriteria(BaseModel):

    characters: list[str]
    seasons: list[str]
    times_of_day: list[str]
    required_notes: list[str]
    excluded_notes: list[str]


class PerfumeRecommendation(BaseModel):

    name: str
    description: str
    family: str
    character: list[str]
    seasons: list[str]
    times_of_day: list[str]
    top_notes: list[str]
    heart_notes: list[str]
    base_notes: list[str]


class RecommendationResponse(BaseModel):

    query: str
    criteria: ExtractedCriteria
    invalid_criteria: ExtractedCriteria
    recommendations: list[PerfumeRecommendation]
    answer: str
    execution_time: float
    total_execution_time: float