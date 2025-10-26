"""
Recommendation history and explanation models.
"""
from typing import Optional, List
from datetime import datetime
from sqlmodel import Field, SQLModel, JSON, Column


class RecHistory(SQLModel, table=True):
    """Tracks recommendations served to users."""
    __tablename__ = "rec_history"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    served_ids: List[int] = Field(sa_column=Column(JSON))
    scores: List[float] = Field(sa_column=Column(JSON))
    ts: datetime = Field(default_factory=datetime.utcnow, index=True)


class RecExplanation(SQLModel, table=True):
    """Explains why content was recommended."""
    __tablename__ = "rec_explanations"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    content_id: int = Field(foreign_key="contents.id", index=True)
    why: str  # Human-readable explanation
    ts: datetime = Field(default_factory=datetime.utcnow)
