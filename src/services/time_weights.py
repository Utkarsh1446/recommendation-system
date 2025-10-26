"""
Time-of-day rhythm weights based on the 24-hour emotional cycle.
"""
from datetime import datetime
from typing import Dict
from src.utils.logging import get_logger

logger = get_logger(__name__)


# Time bucket definitions from spec
TIME_BUCKETS = {
    "6-8": {
        "emotions": ["anticipation", "hope", "motivation"],
        "tones": ["energetic", "warm"],
        "categories": ["motivation", "purpose", "morning_routine"],
        "energy": "medium",
    },
    "8-10": {
        "emotions": ["focus", "determination"],
        "tones": ["driven", "clear"],
        "categories": ["learning", "strategy", "startups"],
        "energy": "high",
    },
    "10-12": {
        "emotions": ["flow", "satisfaction"],
        "tones": ["productive", "aesthetic"],
        "categories": ["design", "creativity", "building"],
        "energy": "high",
    },
    "12-14": {
        "emotions": ["distraction", "amusement"],
        "tones": ["humorous", "light"],
        "categories": ["humor", "trends", "memes"],
        "energy": "medium",
    },
    "14-16": {
        "emotions": ["reflection", "vulnerability"],
        "tones": ["relatable", "emotional"],
        "categories": ["relationships", "emotional", "psychology"],
        "energy": "low",
    },
    "16-18": {
        "emotions": ["energy", "engagement"],
        "tones": ["active", "passionate"],
        "categories": ["fitness", "debate", "activism"],
        "energy": "high",
    },
    "18-20": {
        "emotions": ["relaxation", "reward"],
        "tones": ["casual", "indulgent"],
        "categories": ["food", "lifestyle", "entertainment"],
        "energy": "medium",
    },
    "20-22": {
        "emotions": ["openness", "connection"],
        "tones": ["storytelling", "artistic"],
        "categories": ["art", "music", "narrative"],
        "energy": "medium",
    },
    "22-24": {
        "emotions": ["contemplation", "depth"],
        "tones": ["philosophical", "introspective"],
        "categories": ["philosophy", "monologues", "deep_thoughts"],
        "energy": "low",
    },
    "0-3": {
        "emotions": ["raw", "subconscious"],
        "tones": ["moody", "intense"],
        "categories": ["emotional", "confessional", "poetry"],
        "energy": "low",
    },
    "3-5": {
        "emotions": ["existential", "longing"],
        "tones": ["hopeful", "spiritual"],
        "categories": ["spirituality", "hope", "renewal"],
        "energy": "low",
    },
    "5-6": {
        "emotions": ["calm", "gratitude"],
        "tones": ["serene", "grateful"],
        "categories": ["mindfulness", "gratitude", "peace"],
        "energy": "low",
    },
}


def get_time_slot(hour: int) -> str:
    """
    Map hour (0-23) to time slot string.

    Args:
        hour: Hour of day (0-23)

    Returns:
        Time slot key (e.g., "6-8", "12-14")
    """
    if 6 <= hour < 8:
        return "6-8"
    elif 8 <= hour < 10:
        return "8-10"
    elif 10 <= hour < 12:
        return "10-12"
    elif 12 <= hour < 14:
        return "12-14"
    elif 14 <= hour < 16:
        return "14-16"
    elif 16 <= hour < 18:
        return "16-18"
    elif 18 <= hour < 20:
        return "18-20"
    elif 20 <= hour < 22:
        return "20-22"
    elif 22 <= hour < 24:
        return "22-24"
    elif 0 <= hour < 3:
        return "0-3"
    elif 3 <= hour < 5:
        return "3-5"
    else:  # 5-6
        return "5-6"


def get_time_weights(now: datetime = None) -> Dict[str, float]:
    """
    Get content weighting multipliers based on current time.

    Args:
        now: Current datetime (defaults to now)

    Returns:
        Dict with weights for tones, categories, energy levels, emotions
    """
    if now is None:
        now = datetime.now()

    hour = now.hour
    slot = get_time_slot(hour)
    bucket = TIME_BUCKETS[slot]

    weights = {
        "slot": slot,
        "preferred_tones": bucket["tones"],
        "preferred_categories": bucket["categories"],
        "preferred_emotions": bucket["emotions"],
        "preferred_energy": bucket["energy"],
    }

    return weights


def calculate_time_match_score(
    content_tone: str,
    content_category: str,
    content_energy: str,
    ideal_time_slot: str,
    current_slot: str,
) -> float:
    """
    Calculate how well content matches the current time.

    Args:
        content_tone: Content's tone
        content_category: Content's category
        content_energy: Content's energy level
        ideal_time_slot: Content's ideal time slot
        current_slot: Current time slot

    Returns:
        Match score (0.0 to 1.0)
    """
    score = 0.0

    # Perfect time slot match
    if ideal_time_slot == current_slot:
        score += 0.5

    # Get current bucket preferences
    bucket = TIME_BUCKETS.get(current_slot, {})

    # Tone match
    if content_tone and content_tone in bucket.get("tones", []):
        score += 0.2

    # Category match
    if content_category and content_category in bucket.get("categories", []):
        score += 0.2

    # Energy match
    if content_energy and content_energy == bucket.get("energy"):
        score += 0.1

    return min(score, 1.0)
