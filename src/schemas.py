from typing import Literal
from pydantic import BaseModel, Field


class CustomerPreferences(BaseModel):
    product_type: str | None = None
    target: str | None = None

    desired_characters: list[str] = Field(
        default_factory=list
    )

    desired_seasons: list[str] = Field(
        default_factory=list
    )

    excluded_characters: list[str] = Field(
        default_factory=list
    )

    emotional_universe: list[str] = Field(
        default_factory=list
    )

    semantic_query: str = ""

    clarification_question: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1)


class FragranceRecommendation(BaseModel):
    id: str
    name: str
    house: str
    description: str
    character: list[str]
    score: float


class ChatResponse(BaseModel):
    session_id: str
    message: str

    status: Literal[
        "clarification_needed",
        "recommendations_ready"
    ]

    recommendations: list[FragranceRecommendation] = Field(
        default_factory=list
    )