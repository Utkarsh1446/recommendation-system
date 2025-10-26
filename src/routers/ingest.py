"""
Content ingestion endpoint.
"""
from typing import List
from fastapi import APIRouter, Depends
from sqlmodel import Session
from src.db import get_session
from src.schemas.content import ContentIngest
from src.models.content import Content, ContentMetadata
from src.services.embeddings import embed_text
from src.services.emotions import map_to_metadata
from src.services.faiss_index import get_faiss_index
from src.services.time_weights import get_time_slot
from src.services.content_id import classify_content
from src.utils.enums import Universe, Intent, CognitiveDepth
from src.utils.topics import BUILDERVERSE_CATEGORIES, BRIDGE_CATEGORIES
from src.utils.logging import get_logger

router = APIRouter(tags=["ingest"])
logger = get_logger(__name__)


@router.post("/ingest")
def ingest_content(
    items: List[ContentIngest],
    session: Session = Depends(get_session),
):
    """
    Ingest new content items.

    For each item:
    1. Generate embedding
    2. Analyze emotions/sentiment
    3. Map to metadata fields
    4. Store in DB
    5. Add to FAISS index

    Returns count of ingested items.
    """
    ingested_count = 0
    faiss_index = get_faiss_index()

    for item in items:
        try:
            # Create content record
            content = Content(
                text=item.text,
                media_type=item.media_type,
                author_id=item.author_id,
                topic=item.topic,
                raw_meta=item.raw_meta,
            )
            session.add(content)
            session.flush()  # Get ID

            # Generate embedding
            embedding = embed_text(item.text)

            # Analyze emotions
            (
                primary_emotion,
                secondary_emotion,
                tone,
                energy_level,
                category,
                sentiment_scores,
                emotion_scores,
            ) = map_to_metadata(item.text)

            # Infer ideal time slot from tone/energy/category
            ideal_time_slot = _infer_time_slot(tone, energy_level, category)

            # Infer universe from category
            universe = _infer_universe(category, item.topic)

            # Infer cognitive metadata for builder content
            intent = None
            cognitive_depth = None
            if universe == Universe.BUILDERVERSE:
                intent = _infer_intent(item.text)
                cognitive_depth = _infer_depth(item.text)

            # Classify content (NEW)
            classification = classify_content(
                text=item.text,
                title=item.raw_meta.get("title") if item.raw_meta else None,
                url=item.raw_meta.get("url") if item.raw_meta else None,
            )

            # Override universe if classification is confident
            if classification["universe_confidence"] > 0.6:
                universe = Universe(classification["universe"])

            # Create metadata
            metadata = ContentMetadata(
                content_id=content.id,
                primary_emotion=primary_emotion,
                secondary_emotion=secondary_emotion,
                tone=tone,
                energy_level=energy_level,
                category=category,
                ideal_time_slot=ideal_time_slot,
                universe=universe,
                intent=intent,
                cognitive_depth=cognitive_depth,
                embed=embedding,
                sentiment_scores=sentiment_scores,
                emotion_scores=emotion_scores,
                # Classification fields (NEW)
                categories=classification["categories"],
                topics=classification["topics"],
                keywords=classification["keywords"],
                entities=classification["entities"],
                entity_tags=classification["entity_tags"],
                language=classification["metadata"]["language"],
                quality_score=classification["quality"]["overall_quality"],
                toxicity_score=classification["quality"]["toxicity_score"],
                spam_score=classification["quality"]["spam"].get("spam_score", 0.0),
                nsfw_score=classification["quality"]["nsfw"].get("nsfw_score", 0.0),
                has_pii=classification["quality"]["pii"].get("has_pii", False),
                quality_flags=classification["quality"]["flags"],
                readability=classification["quality"]["readability"],
            )
            session.add(metadata)
            session.flush()

            # Add to FAISS
            faiss_index.add(embedding, content.id)

            ingested_count += 1

        except Exception as e:
            logger.error(f"Error ingesting content: {e}")
            session.rollback()
            continue

    session.commit()

    # Save FAISS index
    faiss_index.save()

    logger.info(f"Ingested {ingested_count}/{len(items)} items")
    return {"ingested": ingested_count, "total": len(items)}


def _infer_time_slot(tone: str, energy_level: str, category: str) -> str:
    """Infer ideal time slot from metadata."""
    # Morning: motivation, learning, high energy
    if energy_level == "high" and category in ["motivation", "learning", "startups"]:
        return "8-10"

    # Midday: humor, trends
    if category in ["humor", "memes", "trends"]:
        return "12-14"

    # Afternoon dip: emotional, relatable
    if category in ["emotional", "relationships"]:
        return "14-16"

    # Evening: lifestyle, food
    if category in ["food", "lifestyle", "entertainment"]:
        return "18-20"

    # Night: philosophical, deep
    if category in ["philosophy", "deep_thoughts"] or tone == "reflective":
        return "22-24"

    # Default: flexible
    return "10-12"


def _infer_universe(category: str, topic: str) -> Universe:
    """Infer content universe from category and topic."""
    if category in BUILDERVERSE_CATEGORIES or (topic and "startup" in topic.lower()):
        return Universe.BUILDERVERSE
    elif category in BRIDGE_CATEGORIES:
        return Universe.BRIDGE
    else:
        return Universe.HUMANVERSE


def _infer_intent(text: str) -> Intent:
    """Infer cognitive intent from text (builder content)."""
    text_lower = text.lower()

    if any(kw in text_lower for kw in ["how to", "learn", "guide", "lesson"]):
        return Intent.TEACH
    elif any(kw in text_lower for kw in ["shipped", "built", "launched", "milestone"]):
        return Intent.FLEX
    elif "?" in text:
        return Intent.QUESTION
    elif any(kw in text_lower for kw in ["realize", "learned", "reflection"]):
        return Intent.REFLECT
    else:
        return Intent.MEME


def _infer_depth(text: str) -> CognitiveDepth:
    """Infer cognitive depth from text length and complexity."""
    if len(text) > 500 or any(kw in text.lower() for kw in ["framework", "system", "theory"]):
        return CognitiveDepth.DEEP
    else:
        return CognitiveDepth.SURFACE
