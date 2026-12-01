from typing import Literal
from pydantic import BaseModel, Field, ConfigDict

Character = Literal['floral','warm','citrusy','fresh','sweet','spicy','woody','fruity','earthy','creamy','herbal','powdery','resinous','musky','green','amber','smoky','clean','salty','leathery','rich']
Season = Literal['spring','summer','autumn','winter']
Intensity = Literal['subtle','moderate','intense']

class CustomerPreferences(BaseModel):
    model_config = ConfigDict(extra='forbid')
    product_type: str | None
    target: str | None
    desired_characters: list[Character]
    desired_seasons: list[Season]
    excluded_characters: list[Character]
    emotional_universe: list[str]
    semantic_query: str
    clarification_question: str | None
    # Displayed in the brief, not used for ranking yet (no intensity data in the catalogue).
    intensity: Intensity | None = None
    desired_notes: list[str] = Field(default_factory=list)
    # Computed in Python from the customer's words, never asked to the LLM:
    # characters mentioned as a nuance ("pas trop sucré"), penalized in the ranking.
    softened_characters: list[Character] = Field(default_factory=list)

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)

class FragranceRecommendation(BaseModel):
    id: str
    name: str
    house: str
    description: str
    character: list[str]
    score: float
    # Share of explicit criteria (characters + seasons) matched; None when the brief has none.
    criteria_coverage: float | None = None
    partial_match: bool = False

class ChatResponse(BaseModel):
    session_id: str
    message: str
    status: Literal['clarification_needed','recommendations_ready']
    recommendations: list[FragranceRecommendation] = Field(default_factory=list)
    # True when no recommendation reaches the coverage threshold.
    partial_match: bool = False
    expert_contact_suggested: bool = False
