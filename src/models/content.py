"""
Content and content metadata models.
"""
from typing import Optional, Dict, Any, List
from sqlmodel import Field, SQLModel, JSON, Column
from src.models.base import TimestampMixin
from src.utils.enums import MediaType, Universe, Intent, CognitiveDepth, EmotionTrigger


class Content(TimestampMixin, table=True):
    """Main content table."""
    __tablename__ = "contents"

    id: Optional[int] = Field(default=None, primary_key=True)
    text: str = Field(index=True)
    media_type: MediaType = Field(default=MediaType.TEXT)
    author_id: str = Field(index=True)
    topic: Optional[str] = Field(default=None, index=True)
    raw_meta: Dict[str, Any] = Field(default={}, sa_column=Column(JSON))


class ContentMetadata(SQLModel, table=True):
    """Emotional and cognitive metadata for content."""
    __tablename__ = "content_metadata"

    id: Optional[int] = Field(default=None, primary_key=True)
    content_id: int = Field(foreign_key="contents.id", index=True, unique=True)

    # Emotional tagging
    primary_emotion: Optional[str] = Field(default=None)
    secondary_emotion: Optional[str] = Field(default=None)
    tone: Optional[str] = Field(default=None)  # warm, energetic, calm, humorous, reflective, etc.
    energy_level: Optional[str] = Field(default=None)  # high, medium, low
    category: Optional[str] = Field(default=None)  # motivation, humor, learning, lifestyle, etc.

    # Time matching
    ideal_time_slot: Optional[str] = Field(default=None)  # "6-8", "8-10", etc.

    # Demographic resonance
    age_resonance: Optional[str] = Field(default=None)  # young, mid, mature
    gender_resonance: Optional[str] = Field(default=None)  # neutral, masculine, feminine
    relationship_tag: Optional[str] = Field(default=None)  # single, partnered, family

    # Content type specifics
    audio_mood: Optional[str] = Field(default=None)  # upbeat, chill, intense
    engagement_driver: Optional[str] = Field(default=None)  # curiosity, relatability, aspiration

    # Cognitive/Web3 layer
    universe: Universe = Field(default=Universe.HUMANVERSE)
    intent: Optional[Intent] = Field(default=None)
    cognitive_depth: Optional[CognitiveDepth] = Field(default=None)
    emotion_trigger: Optional[EmotionTrigger] = Field(default=None)
    time_fit: Optional[str] = Field(default=None)  # morning, midday, night

    # Embedding (stored as JSON array for portability)
    embed: List[float] = Field(default=[], sa_column=Column(JSON))

    # Sentiment/emotion scores (raw model outputs)
    sentiment_scores: Dict[str, float] = Field(default={}, sa_column=Column(JSON))
    emotion_scores: Dict[str, float] = Field(default={}, sa_column=Column(JSON))

    # Classification & Content Understanding (NEW)
    categories: List[Dict[str, float]] = Field(default=[], sa_column=Column(JSON))  # [{"name": str, "score": float}]
    topics: List[str] = Field(default=[], sa_column=Column(JSON))  # Top topic keywords
    keywords: List[Dict[str, float]] = Field(default=[], sa_column=Column(JSON))  # [{"phrase": str, "score": float}]
    entities: Dict[str, List[str]] = Field(default={}, sa_column=Column(JSON))  # {"PERSON": [...], "CHAIN": [...]}
    entity_tags: List[str] = Field(default=[], sa_column=Column(JSON))  # ["CHAIN:Ethereum", ...]

    # Language & Quality
    language: Optional[str] = Field(default="en")  # ISO language code
    quality_score: Optional[float] = Field(default=None)  # Overall quality 0-1
    toxicity_score: Optional[float] = Field(default=None)  # Toxicity 0-1
    spam_score: Optional[float] = Field(default=None)  # Spam likelihood 0-1
    nsfw_score: Optional[float] = Field(default=None)  # NSFW likelihood 0-1
    has_pii: Optional[bool] = Field(default=False)  # Contains PII
    quality_flags: List[str] = Field(default=[], sa_column=Column(JSON))  # ["toxic", "spam", etc.]
    readability: Dict[str, Any] = Field(default={}, sa_column=Column(JSON))  # {"flesch_reading_ease": float, ...}
