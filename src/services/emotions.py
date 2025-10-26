"""
Emotion and sentiment analysis using free Hugging Face models.
"""
from typing import Dict, Tuple, Optional
from transformers import pipeline
from functools import lru_cache
from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def get_emotion_classifier():
    """Load and cache the emotion classification pipeline."""
    logger.info(f"Loading emotion model: {settings.emotion_model}")
    return pipeline(
        "text-classification",
        model=settings.emotion_model,
        top_k=None,  # Return all emotion scores
        device=-1,  # CPU
    )


@lru_cache(maxsize=1)
def get_sentiment_classifier():
    """Load and cache the sentiment classification pipeline."""
    logger.info(f"Loading sentiment model: {settings.sentiment_model}")
    return pipeline(
        "sentiment-analysis",
        model=settings.sentiment_model,
        top_k=None,
        device=-1,
    )


def analyze_emotions(text: str) -> Dict[str, float]:
    """
    Analyze emotions in text.

    Returns:
        Dict mapping emotion labels to scores (e.g., {"joy": 0.8, "sadness": 0.1, ...})
    """
    emotion_clf = get_emotion_classifier()
    results = emotion_clf(text[:512])[0]  # Truncate to model max length
    return {item["label"]: item["score"] for item in results}


def analyze_sentiment(text: str) -> Dict[str, float]:
    """
    Analyze sentiment in text.

    Returns:
        Dict mapping sentiment labels to scores (e.g., {"positive": 0.9, "neutral": 0.05, "negative": 0.05})
    """
    sentiment_clf = get_sentiment_classifier()
    results = sentiment_clf(text[:512])[0]
    return {item["label"]: item["score"] for item in results}


def map_to_metadata(text: str) -> Tuple[str, Optional[str], str, str, str, Dict, Dict]:
    """
    Map emotion/sentiment scores to content metadata fields.

    Returns:
        (primary_emotion, secondary_emotion, tone, energy_level, category, sentiment_scores, emotion_scores)
    """
    emotion_scores = analyze_emotions(text)
    sentiment_scores = analyze_sentiment(text)

    # Get top two emotions
    sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
    primary_emotion = sorted_emotions[0][0]
    secondary_emotion = sorted_emotions[1][0] if len(sorted_emotions) > 1 else None

    # Map to tone
    tone = _map_emotion_to_tone(primary_emotion)

    # Map to energy level
    energy_level = _map_emotion_to_energy(primary_emotion)

    # Map to category (simplified heuristic)
    category = _map_emotion_to_category(primary_emotion, text)

    return primary_emotion, secondary_emotion, tone, energy_level, category, sentiment_scores, emotion_scores


def _map_emotion_to_tone(emotion: str) -> str:
    """Map emotion to tone descriptor."""
    tone_map = {
        "joy": "warm",
        "sadness": "reflective",
        "anger": "intense",
        "fear": "tense",
        "surprise": "energetic",
        "disgust": "critical",
        "neutral": "calm",
    }
    return tone_map.get(emotion.lower(), "neutral")


def _map_emotion_to_energy(emotion: str) -> str:
    """Map emotion to energy level."""
    high_energy = {"joy", "anger", "surprise", "fear"}
    low_energy = {"sadness", "neutral"}
    emotion_lower = emotion.lower()

    if emotion_lower in high_energy:
        return "high"
    elif emotion_lower in low_energy:
        return "low"
    else:
        return "medium"


def _map_emotion_to_category(emotion: str, text: str) -> str:
    """Map emotion and text hints to content category."""
    text_lower = text.lower()

    # Keyword-based category hints
    if any(kw in text_lower for kw in ["startup", "founder", "build", "ship", "market"]):
        return "startups"
    elif any(kw in text_lower for kw in ["crypto", "web3", "blockchain", "defi"]):
        return "crypto"
    elif any(kw in text_lower for kw in ["design", "aesthetic", "ui", "ux"]):
        return "design"
    elif any(kw in text_lower for kw in ["love", "relationship", "dating", "heart"]):
        return "relationships"
    elif any(kw in text_lower for kw in ["workout", "fitness", "gym", "health"]):
        return "fitness"
    elif any(kw in text_lower for kw in ["food", "recipe", "cooking", "eat"]):
        return "food"
    elif any(kw in text_lower for kw in ["lol", "haha", "funny", "meme"]):
        return "humor"
    elif emotion.lower() == "joy":
        return "motivation"
    elif emotion.lower() == "sadness":
        return "emotional"
    else:
        return "general"
