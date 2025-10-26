"""
Pydantic schemas for recommendations and interactions.
"""
from typing import Optional
from pydantic import BaseModel
from src.utils.enums import InteractionType, Archetype
from src.schemas.content import ContentResponse


class InteractionRequest(BaseModel):
    """Schema for recording user interactions."""
    user_id: int
    content_id: int
    type: InteractionType
    dwell_ms: Optional[int] = None


class RecommendationItem(BaseModel):
    """Single recommendation with explanation."""
    content: ContentResponse
    score: float
    why: str  # Explanation: time fit, emotion match, freshness, etc.


class RecommendationResponse(BaseModel):
    """Response containing ranked recommendations."""
    user_id: int
    items: list[RecommendationItem]
    user_valence: float
    user_energy: float


class UserCreateRequest(BaseModel):
    """Create a new user with archetype."""
    archetype_hint: Optional[Archetype] = None
