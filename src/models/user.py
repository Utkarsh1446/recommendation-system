"""
User and user emotional state models.
"""
from typing import Optional, List, Dict, Any
from datetime import datetime
from sqlmodel import Field, SQLModel, JSON, Column
from src.models.base import TimestampMixin, UpdatedTimestampMixin
from src.utils.enums import Archetype


class User(TimestampMixin, table=True):
    """User table with archetype and Web3 Resonance Score."""
    __tablename__ = "users"

    id: Optional[int] = Field(default=None, primary_key=True)
    archetype_hint: Optional[Archetype] = Field(default=None)
    wrs: float = Field(default=0.0)  # Web3 Resonance Score
    persona_version: int = Field(default=0)  # Incremented on major persona changes


class UserEmotionState(UpdatedTimestampMixin, table=True):
    """User's current emotional signature derived from interactions."""
    __tablename__ = "user_emotion_state"

    user_id: int = Field(foreign_key="users.id", primary_key=True)

    # Simplified 2D emotion space
    valence: float = Field(default=0.0)  # Positive (1) to negative (-1)
    energy: float = Field(default=0.0)   # High (1) to low (-1)

    # High-dimensional embedding vector (averaged from interactions)
    vector: List[float] = Field(default=[], sa_column=Column(JSON))


class PersonaProfile(UpdatedTimestampMixin, table=True):
    """
    Learned user persona from interaction signals.
    Stores all persona facets as structured JSONB.
    """
    __tablename__ = "persona_profiles"

    user_id: int = Field(foreign_key="users.id", primary_key=True)

    # Persona data blob
    blob: Dict[str, Any] = Field(sa_column=Column(JSON))
    # Structure:
    # {
    #   "topic_affinity": {"love_relationships": 0.2, "startups_crypto": 0.5, ...},
    #   "intent_pref": {"learn": 0.4, "reflect": 0.3, ...},
    #   "tone_energy": {"warm_low": 0.2, "assertive_high": 0.3, ...},
    #   "depth_format": {"deep": 0.6, "short_form": 0.4, ...},
    #   "novelty": 0.5,
    #   "time_prefs": {"6-8": 0.05, "8-10": 0.2, ...},
    #   "social_expression": 0.7,
    #   "universe_mix": {"builder_weight": 60, "human_weight": 40},
    #   "sample_counts": {"total": 150, "by_type": {...}},
    # }

    version: int = Field(default=1)
    confidence: float = Field(default=0.2)  # 0-1, based on sample size & recency


class PersonaHistory(SQLModel, table=True):
    """
    Historical snapshots of persona changes for auditing and drift detection.
    """
    __tablename__ = "persona_history"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    diff: Dict[str, Any] = Field(sa_column=Column(JSON))  # What changed
    ts: datetime = Field(default_factory=datetime.utcnow, index=True)
