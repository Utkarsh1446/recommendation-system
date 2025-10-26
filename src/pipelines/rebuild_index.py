"""
Rebuild FAISS index from database.
Use this when the index is corrupted or out of sync.
"""
from sqlmodel import Session, select
from src.db import engine
from src.models.content import ContentMetadata
from src.services.faiss_index import FAISSIndex
from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


def rebuild_index():
    """Rebuild FAISS index from all content metadata in database."""
    with Session(engine) as session:
        # Fetch all metadata with embeddings
        all_metadata = session.exec(select(ContentMetadata)).all()

        if not all_metadata:
            logger.warning("No metadata found in database")
            return

        embeddings = []
        content_ids = []

        for metadata in all_metadata:
            if metadata.embed:
                embeddings.append(metadata.embed)
                content_ids.append(metadata.content_id)

        logger.info(f"Rebuilding index with {len(embeddings)} vectors")

        # Create new index
        index = FAISSIndex()
        index.build(embeddings, content_ids)
        index.save()

        logger.info(f"Index rebuilt and saved to {settings.faiss_index_path}")


if __name__ == "__main__":
    rebuild_index()
