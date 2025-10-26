"""
Interaction-driven persona learning and management.
Uses EWMA for online updates, free signal processing only.
"""
import yaml
import numpy as np
from typing import Dict, Any, Tuple, Optional
from datetime import datetime, timedelta
from pathlib import Path
from scipy.stats import entropy
from sqlmodel import Session, select
from src.models.user import User, PersonaProfile, PersonaHistory
from src.models.content import ContentMetadata
from src.models.interaction import Interaction
from src.utils.enums import InteractionType, Archetype, Universe
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Load persona config
CONFIG_PATH = Path("config/persona.yaml")
with open(CONFIG_PATH, "r") as f:
    PERSONA_CONFIG = yaml.safe_load(f)


def initialize_persona(session: Session, user_id: int, archetype: Optional[Archetype] = None):
    """
    Initialize a new persona profile for a user (cold-start).

    Args:
        session: Database session
        user_id: User ID
        archetype: Optional archetype hint from onboarding
    """
    cold_start = PERSONA_CONFIG["cold_start"]

    # Get archetype preset or use balanced defaults
    if archetype:
        preset = cold_start["archetype_presets"].get(archetype.value, {})
        topic_affinity = preset.get("topic_affinity", {})
    else:
        # Balanced defaults
        topic_affinity = {
            "love_relationships": 0.16,
            "lifestyle_food": 0.16,
            "humor_memes": 0.16,
            "psychology_art_storytelling": 0.16,
            "startups_crypto_markets_design": 0.20,
            "philosophy": 0.16,
        }

    # Initialize all facets
    blob = {
        "topic_affinity": topic_affinity,
        "intent_pref": {
            "learn": 0.25,
            "reflect": 0.20,
            "question": 0.20,
            "meme": 0.20,
            "flex_shareable": 0.15,
        },
        "tone_energy": {
            "warm_low": 0.15,
            "warm_medium": 0.15,
            "warm_high": 0.10,
            "neutral_low": 0.10,
            "neutral_medium": 0.15,
            "neutral_high": 0.10,
            "assertive_low": 0.05,
            "assertive_medium": 0.10,
            "assertive_high": 0.10,
        },
        "depth_format": {
            "surface": 0.5,
            "deep": 0.5,
            "short_form": 0.5,
            "long_form": 0.5,
            "text": 0.7,
            "image": 0.2,
            "video": 0.1,
        },
        "novelty": cold_start["initial_novelty"],
        "time_prefs": {f"{i}-{i+2}": 1.0 / 12 for i in range(0, 24, 2)},  # Uniform initially
        "social_expression": cold_start["initial_social_expression"],
        "universe_mix": {"builder_weight": 50, "human_weight": 50},
        "sample_counts": {"total": 0, "by_type": {}},
    }

    persona = PersonaProfile(
        user_id=user_id,
        blob=blob,
        version=1,
        confidence=cold_start["initial_confidence"],
    )

    session.add(persona)
    session.commit()
    logger.info(f"Initialized persona for user {user_id}")


def extract_features(
    interaction_type: InteractionType,
    content_metadata: ContentMetadata,
    dwell_ms: Optional[int],
    current_time: datetime,
) -> Dict[str, Any]:
    """
    Extract persona feature deltas from a single interaction.

    Returns:
        Dict of facet updates (sparse, only modified facets)
    """
    features = {}

    # Get interaction weights from config
    interaction_weights = PERSONA_CONFIG["interaction_weights"].get(interaction_type.value, {})

    # 1. Topic affinity
    category = content_metadata.category
    if category:
        topic_key = _map_category_to_topic(category)
        weight = interaction_weights.get("topic_affinity", 0.0)
        features["topic_affinity"] = {topic_key: weight}

    # 2. Intent preference
    if content_metadata.intent:
        intent_key = _map_intent(content_metadata.intent.value)
        weight = interaction_weights.get("intent_pref", 0.0)
        features["intent_pref"] = {intent_key: weight}

    # 3. Tone × Energy
    tone = content_metadata.tone or "neutral"
    energy = content_metadata.energy_level or "medium"
    tone_energy_key = f"{_normalize_tone(tone)}_{energy}"
    weight = interaction_weights.get("tone_energy", 0.0)
    features["tone_energy"] = {tone_energy_key: weight}

    # 4. Depth from dwell time and metadata
    depth_weight = interaction_weights.get("depth_format", 0.0)
    if dwell_ms:
        dwell_config = PERSONA_CONFIG["dwell_time"]
        if dwell_ms > dwell_config["long"]:
            features["depth_format"] = {"deep": depth_weight * 1.5, "long_form": depth_weight}
        elif dwell_ms < dwell_config["short"]:
            features["depth_format"] = {"surface": depth_weight, "short_form": depth_weight}
        else:
            features["depth_format"] = {"deep": depth_weight * 0.5}

    if content_metadata.cognitive_depth:
        depth_key = content_metadata.cognitive_depth.value
        features.setdefault("depth_format", {})[depth_key] = depth_weight

    # 5. Format (from media type)
    # Would map from content.media_type; placeholder for now
    features.setdefault("depth_format", {})["text"] = 0.1  # Assume text

    # 6. Novelty adjustment
    if interaction_weights.get("novelty_boost"):
        features["novelty"] = interaction_weights["novelty_boost"]

    # 7. Time preference
    from src.services.time_weights import get_time_slot
    time_slot = get_time_slot(current_time.hour)
    features["time_prefs"] = {time_slot: 0.2}  # Increment time bucket

    # 8. Social expression
    social_weight = interaction_weights.get("social_expression", 0.0)
    if social_weight != 0:
        features["social_expression"] = social_weight

    return features


def update_persona(
    session: Session,
    user_id: int,
    interaction: Interaction,
    content_metadata: ContentMetadata,
    now: datetime,
):
    """
    Update user persona with EWMA based on new interaction.

    Args:
        session: Database session
        user_id: User ID
        interaction: Interaction record
        content_metadata: Content metadata
        now: Current timestamp
    """
    # Get or initialize persona
    persona = session.exec(
        select(PersonaProfile).where(PersonaProfile.user_id == user_id)
    ).first()

    if not persona:
        # Initialize on first interaction
        user = session.exec(select(User).where(User.id == user_id)).first()
        initialize_persona(session, user_id, user.archetype_hint if user else None)
        persona = session.exec(
            select(PersonaProfile).where(PersonaProfile.user_id == user_id)
        ).first()

    # Extract feature deltas
    features = extract_features(
        interaction.type,
        content_metadata,
        interaction.dwell_ms,
        now,
    )

    # Apply EWMA updates
    alpha = PERSONA_CONFIG["ewma"]["alpha"]
    blob = persona.blob

    # Update categorical facets (dicts)
    for facet in ["topic_affinity", "intent_pref", "tone_energy", "depth_format", "time_prefs"]:
        if facet in features:
            blob[facet] = _ewma_update_dict(
                blob.get(facet, {}),
                features[facet],
                alpha,
            )

    # Update scalar facets
    if "novelty" in features:
        blob["novelty"] = _ewma_update_scalar(
            blob.get("novelty", 0.5),
            features["novelty"],
            alpha,
        )

    if "social_expression" in features:
        blob["social_expression"] = _ewma_update_scalar(
            blob.get("social_expression", 0.5),
            features["social_expression"],
            alpha,
        )

    # Normalize and apply bounds
    blob = _normalize_persona(blob)

    # Update sample counts
    blob.setdefault("sample_counts", {"total": 0, "by_type": {}})
    blob["sample_counts"]["total"] += 1
    blob["sample_counts"]["by_type"][interaction.type.value] = (
        blob["sample_counts"]["by_type"].get(interaction.type.value, 0) + 1
    )

    # Update confidence
    confidence = _calculate_confidence(blob["sample_counts"]["total"], now, persona.updated_at)
    persona.confidence = confidence

    # Detect significant changes (KL divergence)
    # For now, simple version tracking
    persona.version += 1

    # Save
    persona.blob = blob
    persona.updated_at = now
    session.commit()

    logger.debug(f"Updated persona for user {user_id}: confidence={confidence:.2f}")


def _ewma_update_dict(
    current: Dict[str, float],
    delta: Dict[str, float],
    alpha: float,
) -> Dict[str, float]:
    """
    Apply EWMA to a dictionary of values.

    current[key] = (1 - alpha) * current[key] + alpha * delta[key]
    """
    updated = current.copy()

    for key, delta_val in delta.items():
        current_val = current.get(key, 0.0)
        # Positive delta = boost, negative = reduce
        if delta_val > 0:
            updated[key] = (1 - alpha) * current_val + alpha * delta_val
        else:
            # Decay
            updated[key] = max(0.0, (1 - alpha) * current_val + alpha * delta_val)

    return updated


def _ewma_update_scalar(current: float, delta: float, alpha: float) -> float:
    """Apply EWMA to a scalar value."""
    return (1 - alpha) * current + alpha * delta


def _normalize_persona(blob: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize all categorical distributions to probabilities.
    Apply floor/ceiling bounds from config.
    """
    bounds = PERSONA_CONFIG["bounds"]

    # Normalize categorical facets
    for facet in ["topic_affinity", "intent_pref", "tone_energy", "depth_format", "time_prefs"]:
        if facet in blob:
            blob[facet] = _normalize_distribution(
                blob[facet],
                bounds.get(facet, {}).get("min", 0.01),
                bounds.get(facet, {}).get("max", 0.8),
            )

    # Clamp scalar facets
    if "novelty" in blob:
        novelty_bounds = bounds["novelty"]
        blob["novelty"] = max(novelty_bounds["min"], min(novelty_bounds["max"], blob["novelty"]))

    if "social_expression" in blob:
        se_bounds = bounds["social_expression"]
        blob["social_expression"] = max(se_bounds["min"], min(se_bounds["max"], blob["social_expression"]))

    return blob


def _normalize_distribution(dist: Dict[str, float], floor: float, ceiling: float) -> Dict[str, float]:
    """
    Normalize a distribution to sum to 1.0, with per-item floor and ceiling.
    """
    # Apply ceiling first
    clamped = {k: min(v, ceiling) for k, v in dist.items()}

    # Normalize
    total = sum(clamped.values())
    if total > 0:
        normalized = {k: v / total for k, v in clamped.items()}
    else:
        # Uniform fallback
        n = len(clamped)
        normalized = {k: 1.0 / n for k in clamped.keys()}

    # Apply floor
    adjusted = {k: max(v, floor) for k, v in normalized.items()}

    # Re-normalize after floor
    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: v / total for k, v in adjusted.items()}

    return adjusted


def _calculate_confidence(sample_count: int, now: datetime, last_updated: datetime) -> float:
    """
    Calculate persona confidence based on sample size and recency.

    Returns:
        Confidence score 0-1
    """
    min_samples = PERSONA_CONFIG["ewma"]["min_samples_for_confidence"]
    sample_confidence = min(1.0, sample_count / min_samples)

    # Recency decay
    days_since_update = (now - last_updated).days
    half_life = PERSONA_CONFIG["ewma"]["half_life_days"]
    recency_factor = 0.5 ** (days_since_update / half_life) if half_life > 0 else 1.0

    confidence = sample_confidence * recency_factor
    return max(0.0, min(1.0, confidence))


def persona_to_vector(persona_blob: Dict[str, Any]) -> np.ndarray:
    """
    Convert persona blob to a fixed-size vector for similarity calculations.

    Returns:
        Numpy array of shape (N,) where N is total dimensionality
    """
    vec = []

    # Topic affinity (6 dims)
    topics = ["love_relationships", "lifestyle_food", "humor_memes", "psychology_art_storytelling", "startups_crypto_markets_design", "philosophy"]
    topic_aff = persona_blob.get("topic_affinity", {})
    for t in topics:
        vec.append(topic_aff.get(t, 1.0 / len(topics)))

    # Intent pref (5 dims)
    intents = ["learn", "reflect", "question", "meme", "flex_shareable"]
    intent_pref = persona_blob.get("intent_pref", {})
    for i in intents:
        vec.append(intent_pref.get(i, 1.0 / len(intents)))

    # Tone × Energy (9 dims - 3 tones × 3 energies)
    tones = ["warm", "neutral", "assertive"]
    energies = ["low", "medium", "high"]
    tone_energy = persona_blob.get("tone_energy", {})
    for t in tones:
        for e in energies:
            key = f"{t}_{e}"
            vec.append(tone_energy.get(key, 1.0 / 9))

    # Depth/format (5 dims)
    depth_format = persona_blob.get("depth_format", {})
    for key in ["surface", "deep", "short_form", "long_form", "text"]:
        vec.append(depth_format.get(key, 0.5))

    # Scalar facets (3 dims)
    vec.append(persona_blob.get("novelty", 0.5))
    vec.append(persona_blob.get("social_expression", 0.5))

    # Universe mix (normalized to 0-1)
    universe_mix = persona_blob.get("universe_mix", {"builder_weight": 50, "human_weight": 50})
    builder_ratio = universe_mix["builder_weight"] / 100.0
    vec.append(builder_ratio)

    return np.array(vec, dtype=np.float32)


def content_to_persona_vector(metadata: ContentMetadata) -> np.ndarray:
    """
    Convert content metadata to the same persona vector space.

    Returns:
        Numpy array matching persona_to_vector dimensions
    """
    vec = []

    # Topic affinity (one-hot from category)
    topics = ["love_relationships", "lifestyle_food", "humor_memes", "psychology_art_storytelling", "startups_crypto_markets_design", "philosophy"]
    topic_key = _map_category_to_topic(metadata.category or "general")
    for t in topics:
        vec.append(1.0 if t == topic_key else 0.0)

    # Intent (one-hot)
    intents = ["learn", "reflect", "question", "meme", "flex_shareable"]
    intent_key = _map_intent(metadata.intent.value if metadata.intent else "meme")
    for i in intents:
        vec.append(1.0 if i == intent_key else 0.0)

    # Tone × Energy (one-hot)
    tones = ["warm", "neutral", "assertive"]
    energies = ["low", "medium", "high"]
    tone_normalized = _normalize_tone(metadata.tone or "neutral")
    energy_val = metadata.energy_level or "medium"
    for t in tones:
        for e in energies:
            vec.append(1.0 if (t == tone_normalized and e == energy_val) else 0.0)

    # Depth/format
    depth = 1.0 if metadata.cognitive_depth and metadata.cognitive_depth.value == "deep" else 0.0
    vec.append(1.0 - depth)  # surface
    vec.append(depth)        # deep

    # Format - assume short/text for now
    vec.append(0.7)  # short_form
    vec.append(0.3)  # long_form
    vec.append(1.0)  # text

    # Scalar facets (content doesn't have these, use defaults)
    vec.append(0.5)  # novelty (neutral)
    vec.append(0.5)  # social_expression (neutral)

    # Universe
    if metadata.universe == Universe.BUILDERVERSE:
        vec.append(1.0)
    elif metadata.universe == Universe.HUMANVERSE:
        vec.append(0.0)
    else:  # Bridge
        vec.append(0.5)

    return np.array(vec, dtype=np.float32)


# Mapping helpers

def _map_category_to_topic(category: str) -> str:
    """Map content category to persona topic taxonomy."""
    category_lower = category.lower()

    if category_lower in ["relationships", "love", "dating"]:
        return "love_relationships"
    elif category_lower in ["lifestyle", "food", "wellness", "fitness"]:
        return "lifestyle_food"
    elif category_lower in ["humor", "memes", "entertainment"]:
        return "humor_memes"
    elif category_lower in ["psychology", "art", "music", "emotional", "storytelling"]:
        return "psychology_art_storytelling"
    elif category_lower in ["startups", "crypto", "markets", "design", "learning", "strategy", "building", "productivity"]:
        return "startups_crypto_markets_design"
    elif category_lower in ["philosophy", "deep_thoughts", "spirituality"]:
        return "philosophy"
    else:
        return "psychology_art_storytelling"  # Default to bridge category


def _map_intent(intent: str) -> str:
    """Map content intent to persona taxonomy."""
    intent_map = {
        "teach": "learn",
        "flex": "flex_shareable",
        "question": "question",
        "reflect": "reflect",
        "meme": "meme",
    }
    return intent_map.get(intent.lower(), "meme")


def _normalize_tone(tone: str) -> str:
    """Map tone to persona taxonomy (warm, neutral, assertive)."""
    tone_lower = tone.lower()

    if tone_lower in ["warm", "comforting", "friendly", "gentle"]:
        return "warm"
    elif tone_lower in ["assertive", "bold", "driven", "intense", "passionate"]:
        return "assertive"
    else:
        return "neutral"


def get_exploration_rate(persona: PersonaProfile) -> float:
    """
    Calculate exploration rate based on confidence and novelty.

    Returns:
        Probability of injecting exploratory content (0-1)
    """
    config = PERSONA_CONFIG["exploration"]
    base = config["base_rate"]
    max_rate = config["max_rate"]
    novelty_mult = config["novelty_multiplier"]
    low_conf_boost = config["low_confidence_boost"]

    novelty = persona.blob.get("novelty", 0.5)
    confidence = persona.confidence

    # Higher novelty → more exploration
    exploration = base + novelty * novelty_mult

    # Low confidence → boost exploration
    if confidence < 0.5:
        exploration += low_conf_boost

    return max(base, min(max_rate, exploration))
