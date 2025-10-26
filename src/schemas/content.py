"""
Pydantic schemas for content ingestion and responses.
"""
from typing import Optional, Dict, Any
from pydantic import BaseModel
from src.utils.enums import MediaType


class ContentIngest(BaseModel):
    """Schema for ingesting new content."""
    text: str
    media_type: MediaType = MediaType.TEXT
    author_id: str
    topic: Optional[str] = None
    raw_meta: Dict[str, Any] = {}


class ContentResponse(BaseModel):
    """Schema for content in recommendation responses."""
    id: int
    text: str
    media_type: str
    author_id: str
    topic: Optional[str]
    primary_emotion: Optional[str]
    tone: Optional[str]
    category: Optional[str]
    universe: Optional[str]
