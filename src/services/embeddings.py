"""
Embedding generation using sentence-transformers (free).
"""
from typing import List
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the sentence transformer model."""
    logger.info(f"Loading embedding model: {settings.embed_model}")
    model = SentenceTransformer(settings.embed_model)
    return model


def embed_text(text: str) -> List[float]:
    """
    Generate embedding for a single text.

    Args:
        text: Input text string

    Returns:
        List of floats representing the embedding vector
    """
    model = get_embedding_model()
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for multiple texts (batched for efficiency).

    Args:
        texts: List of input text strings

    Returns:
        List of embedding vectors
    """
    model = get_embedding_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return embeddings.tolist()
