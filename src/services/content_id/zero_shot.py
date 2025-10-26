"""
Zero-shot classification using free HuggingFace models.
Uses BART-MNLI or DeBERTa for category classification.
"""
from typing import List, Dict, Optional
from transformers import pipeline
from functools import lru_cache
from src.services.content_id.taxonomy import get_taxonomy_manager
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Choose model (both free)
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"  # Faster
# ZERO_SHOT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"  # More robust


@lru_cache(maxsize=1)
def get_zero_shot_classifier():
    """Load and cache zero-shot classification pipeline."""
    logger.info(f"Loading zero-shot classifier: {ZERO_SHOT_MODEL}")
    classifier = pipeline(
        "zero-shot-classification",
        model=ZERO_SHOT_MODEL,
        device=-1,  # CPU
    )
    return classifier


def classify_text(
    text: str,
    candidate_labels: Optional[List[str]] = None,
    top_k: int = 5,
    multi_label: bool = True,
) -> List[Dict[str, float]]:
    """
    Classify text into taxonomy categories using zero-shot.

    Args:
        text: Input text
        candidate_labels: List of category labels (defaults to taxonomy labels)
        top_k: Number of top categories to return
        multi_label: Allow multiple labels (recommended)

    Returns:
        List of {"name": str, "score": float} sorted by score
    """
    if not text or len(text.strip()) < 5:
        return []

    # Get labels from taxonomy if not provided
    if candidate_labels is None:
        taxonomy = get_taxonomy_manager()
        candidate_labels = taxonomy.get_all_labels()

    if not candidate_labels:
        logger.warning("No candidate labels for classification")
        return []

    # Truncate text to model max length
    text_truncated = text[:512]

    try:
        classifier = get_zero_shot_classifier()

        # Run classification
        result = classifier(
            text_truncated,
            candidate_labels=candidate_labels,
            multi_label=multi_label,
        )

        # Format results
        categories = []
        for label, score in zip(result["labels"], result["scores"]):
            categories.append({"name": label, "score": float(score)})

        # Return top-k
        return categories[:top_k]

    except Exception as e:
        logger.error(f"Zero-shot classification failed: {e}")
        return []


def classify_with_hypothesis(
    text: str,
    categories: List[str],
    hypothesis_template: str = "This text is about {}.",
) -> List[Dict[str, float]]:
    """
    Alternative classification with custom hypothesis template.

    Args:
        text: Input text
        categories: List of category names
        hypothesis_template: Template for hypothesis (must contain {})

    Returns:
        List of {"name": str, "score": float}
    """
    classifier = get_zero_shot_classifier()

    results = []
    for category in categories:
        hypothesis = hypothesis_template.format(category.lower())

        try:
            result = classifier(
                text[:512],
                candidate_labels=[category],
                hypothesis_template=hypothesis,
            )

            score = result["scores"][0]
            results.append({"name": category, "score": float(score)})

        except Exception as e:
            logger.error(f"Hypothesis classification failed for {category}: {e}")
            continue

    # Sort by score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results
