"""
User interaction tracking models.
"""
from typing import Optional
from datetime import datetime
from sqlmodel import Field, SQLModel
from src.utils.enums import InteractionType


class Interaction(SQLModel, table=True):
    """Records user interactions with content."""
    __tablename__ = "interactions"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    content_id: int = Field(foreign_key="contents.id", index=True)
    type: InteractionType
    dwell_ms: Optional[int] = Field(default=None)  # Time spent viewing
    ts: datetime = Field(default_factory=datetime.utcnow, index=True)
