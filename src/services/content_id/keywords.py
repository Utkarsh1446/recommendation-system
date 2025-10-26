"""
Keyword and keyphrase extraction using KeyBERT and RAKE.
"""
from typing import List, Dict, Tuple
from keybert import KeyBERT
from rake_nltk import Rake
from functools import lru_cache
from src.utils.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_keybert_model():
    """Load and cache KeyBERT model."""
    logger.info("Loading KeyBERT model")
    # Uses sentence-transformers internally (all-MiniLM-L6-v2 by default)
    model = KeyBERT()
    return model


def extract_keywords_keybert(
    text: str,
    top_n: int = 10,
    keyphrase_ngram_range: Tuple[int, int] = (1, 3),
    diversity: float = 0.5,
) -> List[Dict[str, float]]:
    """
    Extract keywords using KeyBERT (semantic approach).

    Args:
        text: Input text
        top_n: Number of keywords to extract
        keyphrase_ngram_range: Range of n-grams (1,3) = unigrams to trigrams
        diversity: Diversity of results (0-1, higher = more diverse)

    Returns:
        List of {"phrase": str, "score": float}
    """
    if not text or len(text.strip()) < 10:
        return []

    try:
        model = get_keybert_model()

        # Extract keywords with MMR for diversity
        keywords = model.extract_keywords(
            text,
            keyphrase_ngram_range=keyphrase_ngram_range,
            stop_words="english",
            top_n=top_n,
            use_mmr=True,
            diversity=diversity,
        )

        # Format results
        results = []
        for phrase, score in keywords:
            results.append({"phrase": phrase, "score": float(score)})

        return results

    except Exception as e:
        logger.error(f"KeyBERT extraction failed: {e}")
        return []


def extract_keywords_rake(text: str, top_n: int = 10) -> List[Dict[str, float]]:
    """
    Extract keywords using RAKE (statistical approach, fallback).

    Args:
        text: Input text
        top_n: Number of keywords to extract

    Returns:
        List of {"phrase": str, "score": float}
    """
    if not text or len(text.strip()) < 10:
        return []

    try:
        rake = Rake()
        rake.extract_keywords_from_text(text)

        # Get ranked phrases with scores
        ranked = rake.get_ranked_phrases_with_scores()

        # Format results
        results = []
        for score, phrase in ranked[:top_n]:
            results.append({"phrase": phrase, "score": float(score)})

        return results

    except Exception as e:
        logger.error(f"RAKE extraction failed: {e}")
        return []


def extract_keywords(
    text: str,
    top_n: int = 10,
    method: str = "keybert",
) -> List[Dict[str, float]]:
    """
    Extract keywords with automatic fallback.

    Args:
        text: Input text
        top_n: Number of keywords
        method: "keybert" (default) or "rake"

    Returns:
        List of {"phrase": str, "score": float}
    """
    if method == "keybert":
        results = extract_keywords_keybert(text, top_n=top_n)
        if results:
            return results
        # Fallback to RAKE
        logger.warning("KeyBERT failed, falling back to RAKE")
        return extract_keywords_rake(text, top_n=top_n)
    else:
        return extract_keywords_rake(text, top_n=top_n)


def extract_topics_from_keywords(keywords: List[Dict[str, float]]) -> List[str]:
    """
    Convert keywords to topic strings (compact representation).

    Args:
        keywords: List of {"phrase": str, "score": float}

    Returns:
        List of topic strings (top phrases only)
    """
    # Take top phrases above threshold
    threshold = 0.3
    topics = []

    for kw in keywords:
        if kw["score"] >= threshold:
            topics.append(kw["phrase"])

    return topics[:5]  # Max 5 topics
