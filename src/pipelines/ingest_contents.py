"""
Batch content ingestion pipeline.
Reads from a JSONL file and ingests content via the service layer.
"""
import json
import argparse
from pathlib import Path
from sqlmodel import Session
from src.db import engine
from src.schemas.content import ContentIngest
from src.models.content import Content, ContentMetadata
from src.services.embeddings import embed_text
from src.services.emotions import map_to_metadata
from src.services.faiss_index import get_faiss_index
from src.services.content_id import classify_content
from src.routers.ingest import _infer_time_slot, _infer_universe, _infer_intent, _infer_depth
from src.utils.logging import get_logger

logger = get_logger(__name__)


def ingest_from_jsonl(file_path: str):
    """
    Ingest content from a JSONL file.

    Each line should be a JSON object with fields:
    - text: str
    - media_type: str (optional, default "text")
    - author_id: str
    - topic: str (optional)
    - raw_meta: dict (optional)
    """
    file_path = Path(file_path)
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        return

    faiss_index = get_faiss_index()
    ingested = 0
    failed = 0

    with Session(engine) as session:
        with open(file_path, "r") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line)

                    # Create content
                    content = Content(
                        text=data["text"],
                        media_type=data.get("media_type", "text"),
                        author_id=data["author_id"],
                        topic=data.get("topic"),
                        raw_meta=data.get("raw_meta", {}),
                    )
                    session.add(content)
                    session.flush()

                    # Generate embedding
                    embedding = embed_text(data["text"])

                    # Analyze emotions
                    (
                        primary_emotion,
                        secondary_emotion,
                        tone,
                        energy_level,
                        category,
                        sentiment_scores,
                        emotion_scores,
                    ) = map_to_metadata(data["text"])

                    # Infer metadata
                    ideal_time_slot = _infer_time_slot(tone, energy_level, category)
                    universe = _infer_universe(category, data.get("topic"))
                    intent = _infer_intent(data["text"]) if universe.value == "builderverse" else None
                    cognitive_depth = _infer_depth(data["text"]) if universe.value == "builderverse" else None

                    # Classify content (NEW)
                    classification = classify_content(
                        text=data["text"],
                        title=data.get("title"),
                        url=data.get("url"),
                    )

                    # Override universe if classification provides better signal
                    if classification["universe_confidence"] > 0.6:
                        from src.utils.enums import Universe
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

                    ingested += 1

                    if ingested % 10 == 0:
                        logger.info(f"Ingested {ingested} items...")

                except Exception as e:
                    logger.error(f"Error on line {line_num}: {e}")
                    failed += 1
                    session.rollback()
                    continue

        session.commit()

    # Save FAISS index
    faiss_index.save()

    logger.info(f"Ingestion complete: {ingested} succeeded, {failed} failed")


def main():
    parser = argparse.ArgumentParser(description="Ingest content from JSONL file")
    parser.add_argument("--src", required=True, help="Path to JSONL file")
    args = parser.parse_args()

    ingest_from_jsonl(args.src)


if __name__ == "__main__":
    main()
