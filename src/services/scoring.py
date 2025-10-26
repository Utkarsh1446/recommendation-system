"""
Content scoring and ranking logic with mirror→regulate, time weights, entropy, and persona.
"""
import yaml
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from sqlmodel import Session, select
from src.models.content import Content, ContentMetadata
from src.models.user import UserEmotionState, PersonaProfile
from src.models.interaction import Interaction
from src.services.time_weights import get_time_weights, calculate_time_match_score, get_time_slot
from src.services.drift import get_regulation_target
from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Load persona config for scoring weights
CONFIG_PATH = Path("config/persona.yaml")
with open(CONFIG_PATH, "r") as f:
    PERSONA_CONFIG = yaml.safe_load(f)


def score_content(
    user_vector: List[float],
    user_valence: float,
    user_energy: float,
    content_id: int,
    content_metadata: ContentMetadata,
    recent_topics: List[str],
    recent_authors: List[str],
    now: datetime = None,
    persona_vector: Optional[np.ndarray] = None,
    persona_blob: Optional[Dict] = None,
) -> Tuple[float, str]:
    """
    Score a single piece of content for a user with persona-aware ranking.

    Returns:
        (score, explanation)
    """
    if now is None:
        now = datetime.now()

    # Get scoring weights from config
    weights = PERSONA_CONFIG["scoring_weights"]

    score = 0.0
    reasons = []

    # 1. Semantic similarity (emotion embedding)
    emotion_score = 0.0
    if user_vector and content_metadata.embed:
        user_vec = np.array(user_vector)
        content_vec = np.array(content_metadata.embed)

        # Normalize
        user_vec = user_vec / (np.linalg.norm(user_vec) + 1e-8)
        content_vec = content_vec / (np.linalg.norm(content_vec) + 1e-8)

        similarity = float(np.dot(user_vec, content_vec))
        emotion_score = similarity * weights["emotion"]
        score += emotion_score
        reasons.append(f"emotion ({similarity:.2f})")

    # 2. Persona similarity (NEW - highest weight)
    persona_score = 0.0
    if persona_vector is not None:
        from src.services.persona import content_to_persona_vector
        content_persona_vec = content_to_persona_vector(content_metadata)

        # Cosine similarity
        persona_sim = float(np.dot(persona_vector, content_persona_vec) /
                           (np.linalg.norm(persona_vector) * np.linalg.norm(content_persona_vec) + 1e-8))
        persona_score = persona_sim * weights["persona"]
        score += persona_score

        if persona_sim > 0.6:
            # Add human-readable persona reason
            reasons.append(_get_persona_reason(persona_blob, content_metadata))

    # 3. Time matching
    current_slot = get_time_slot(now.hour)

    # Use persona time preferences if available
    time_pref_weight = 1.0
    if persona_blob and "time_prefs" in persona_blob:
        time_pref_weight = persona_blob["time_prefs"].get(current_slot, 1.0)

    time_score = calculate_time_match_score(
        content_metadata.tone or "",
        content_metadata.category or "",
        content_metadata.energy_level or "",
        content_metadata.ideal_time_slot or "",
        current_slot,
    )
    weighted_time = time_score * time_pref_weight * weights["time"]
    score += weighted_time
    if time_score > 0.3:
        reasons.append(f"time fit ({time_score:.2f})")

    # 4. Emotional regulation (mirror → regulate)
    target_valence, target_energy = get_regulation_target(user_valence, user_energy, now.hour)

    # Map content sentiment to valence
    content_valence = 0.0
    if content_metadata.sentiment_scores:
        pos = content_metadata.sentiment_scores.get("positive", 0)
        neg = content_metadata.sentiment_scores.get("negative", 0)
        content_valence = pos - neg

    # Map content energy level to energy
    energy_map = {"high": 0.7, "medium": 0.0, "low": -0.5}
    content_energy = energy_map.get(content_metadata.energy_level, 0.0)

    # Reward content that moves toward regulation target
    content_helps_valence = (content_valence - user_valence) * (target_valence - user_valence) > 0
    content_helps_energy = (content_energy - user_energy) * (target_energy - user_energy) > 0

    if content_helps_valence:
        score += 0.15
        reasons.append("regulation")
    if content_helps_energy:
        score += 0.1

    # 5. Depth match
    depth_score = 0.0
    if persona_blob and "depth_format" in persona_blob:
        depth_prefs = persona_blob["depth_format"]
        if content_metadata.cognitive_depth:
            depth_key = content_metadata.cognitive_depth.value
            depth_score = depth_prefs.get(depth_key, 0.5) * weights["depth"]
            score += depth_score

    # 6. Intent match
    intent_score = 0.0
    if persona_blob and "intent_pref" in persona_blob and content_metadata.intent:
        from src.services.persona import _map_intent
        intent_key = _map_intent(content_metadata.intent.value)
        intent_prefs = persona_blob["intent_pref"]
        intent_score = intent_prefs.get(intent_key, 0.2) * weights["intent"]
        score += intent_score

    # 7. Universe mix bias
    universe_score = 0.0
    if persona_blob and "universe_mix" in persona_blob:
        universe_mix = persona_blob["universe_mix"]
        if content_metadata.universe:
            from src.utils.enums import Universe
            if content_metadata.universe == Universe.BUILDERVERSE:
                universe_score = (universe_mix["builder_weight"] / 100.0) * weights["universe"]
            elif content_metadata.universe == Universe.HUMANVERSE:
                universe_score = (universe_mix["human_weight"] / 100.0) * weights["universe"]
            else:  # Bridge
                universe_score = 0.5 * weights["universe"]
            score += universe_score

    # 8. Trust bias (author/source authority - placeholder)
    trust_boost = 0.0

    # 9. Anti-fatigue penalty
    topic = content_metadata.category or "general"
    author = "unknown"  # Would join with Content table for author_id

    topic_count = recent_topics.count(topic)
    author_count = recent_authors.count(author)

    fatigue_penalty = 0.0
    if topic_count >= settings.max_topic_repetition:
        fatigue_penalty += 0.3
        reasons.append("topic fatigue")
    if author_count >= settings.max_author_repetition:
        fatigue_penalty += 0.2
        reasons.append("author fatigue")

    score -= fatigue_penalty * settings.fatigue_penalty_multiplier

    # Generate explanation
    explanation = " + ".join(reasons) if reasons else "baseline match"

    return score, explanation


def _get_persona_reason(persona_blob: Optional[Dict], content_metadata: ContentMetadata) -> str:
    """
    Generate human-readable explanation for persona match.
    Never expose explicit emotion labels.
    """
    from src.services.persona import _map_category_to_topic, _normalize_tone

    reasons_parts = []

    # Top topic
    if persona_blob and "topic_affinity" in persona_blob:
        topic_aff = persona_blob["topic_affinity"]
        top_topic = max(topic_aff, key=topic_aff.get)
        content_topic = _map_category_to_topic(content_metadata.category or "")

        if top_topic == content_topic:
            topic_readable = top_topic.replace("_", " ")
            reasons_parts.append(f"matches your interest in {topic_readable}")

    # Depth preference
    if persona_blob and "depth_format" in persona_blob:
        depth_prefs = persona_blob["depth_format"]
        prefers_deep = depth_prefs.get("deep", 0.5) > 0.6
        content_is_deep = content_metadata.cognitive_depth and content_metadata.cognitive_depth.value == "deep"

        if prefers_deep and content_is_deep:
            reasons_parts.append("fits your preference for in-depth content")
        elif not prefers_deep and not content_is_deep:
            reasons_parts.append("matches your quick-read style")

    # Time preference
    if persona_blob and "time_prefs" in persona_blob:
        time_prefs = persona_blob["time_prefs"]
        current_slot = content_metadata.ideal_time_slot
        if current_slot and time_prefs.get(current_slot, 0) > 0.15:
            reasons_parts.append(f"aligns with your {current_slot} browsing pattern")

    if reasons_parts:
        return "; ".join(reasons_parts[:2])  # Max 2 reasons to keep concise
    else:
        return "persona match"


def rank_candidates(
    session: Session,
    user_id: int,
    candidate_ids: List[int],
    k: int = 20,
    diversity_mode: bool = True,
) -> List[Tuple[int, float, str]]:
    """
    Rank candidate content IDs for a user with persona-aware scoring.

    Args:
        session: Database session
        user_id: User ID
        candidate_ids: List of content IDs to rank
        k: Number to return
        diversity_mode: Enable diversity and serendipity injection

    Returns:
        List of (content_id, score, explanation) tuples
    """
    # Get user state
    user_state = session.exec(
        select(UserEmotionState).where(UserEmotionState.user_id == user_id)
    ).first()

    if not user_state:
        # No state yet; return random sample
        import random
        sampled = random.sample(candidate_ids, min(k, len(candidate_ids)))
        return [(cid, 1.0, "new user - exploring") for cid in sampled]

    user_vector = user_state.vector
    user_valence = user_state.valence
    user_energy = user_state.energy

    # Get persona (NEW)
    persona = session.exec(
        select(PersonaProfile).where(PersonaProfile.user_id == user_id)
    ).first()

    persona_vector = None
    persona_blob = None
    if persona:
        from src.services.persona import persona_to_vector
        persona_vector = persona_to_vector(persona.blob)
        persona_blob = persona.blob

    # Get recent interactions for fatigue detection
    since = datetime.utcnow() - timedelta(hours=2)
    recent_interactions = session.exec(
        select(Interaction)
        .where(Interaction.user_id == user_id)
        .where(Interaction.ts >= since)
    ).all()

    # Extract recent topics and authors
    recent_content_ids = [i.content_id for i in recent_interactions]
    recent_metadata = session.exec(
        select(ContentMetadata).where(ContentMetadata.content_id.in_(recent_content_ids))
    ).all()

    recent_topics = [m.category for m in recent_metadata if m.category]
    recent_authors = []  # Would populate from Content.author_id

    # Score all candidates
    scored = []
    for cid in candidate_ids:
        metadata = session.exec(
            select(ContentMetadata).where(ContentMetadata.content_id == cid)
        ).first()

        if not metadata:
            continue

        score, explanation = score_content(
            user_vector,
            user_valence,
            user_energy,
            cid,
            metadata,
            recent_topics,
            recent_authors,
            persona_vector=persona_vector,
            persona_blob=persona_blob,
        )

        scored.append((cid, score, explanation))

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    # Apply diversity if enabled
    if diversity_mode:
        scored = apply_diversity(session, scored, k, persona)

    return scored[:k]


def apply_diversity(
    session: Session,
    scored: List[Tuple[int, float, str]],
    k: int,
    persona: Optional[PersonaProfile] = None,
) -> List[Tuple[int, float, str]]:
    """
    Apply diversity and serendipity to scored results with persona-aware exploration.

    - Topic/author repetition caps
    - Inject serendipity content based on novelty preference

    Args:
        session: Database session
        scored: List of (content_id, score, explanation)
        k: Target count
        persona: Optional persona profile for exploration rate

    Returns:
        Diversified list
    """
    # Track topic/author counts
    topic_counts = Counter()
    author_counts = Counter()
    diversified = []

    # First pass: add items respecting repetition caps
    for cid, score, explanation in scored:
        metadata = session.exec(
            select(ContentMetadata).where(ContentMetadata.content_id == cid)
        ).first()

        if not metadata:
            continue

        topic = metadata.category or "general"
        author = "unknown"  # Placeholder

        if (
            topic_counts[topic] < settings.max_topic_repetition
            and author_counts[author] < settings.max_author_repetition
        ):
            diversified.append((cid, score, explanation))
            topic_counts[topic] += 1
            author_counts[author] += 1

        if len(diversified) >= k:
            break

    # Determine serendipity count based on persona novelty
    if persona:
        from src.services.persona import get_exploration_rate
        exploration_rate = get_exploration_rate(persona)
        serendipity_count = max(1, int(k * exploration_rate))
    else:
        serendipity_count = max(1, int(k * settings.diversity_serendipity_pct / 100))

    # Find underrepresented topics from remaining
    remaining = [item for item in scored if item[0] not in [d[0] for d in diversified]]
    serendipity_topics = ["philosophy", "design", "psychology"]

    serendipity_items = []
    for cid, score, explanation in remaining:
        metadata = session.exec(
            select(ContentMetadata).where(ContentMetadata.content_id == cid)
        ).first()

        if metadata and metadata.category in serendipity_topics:
            serendipity_items.append((cid, score, explanation + " + serendipity"))

        if len(serendipity_items) >= serendipity_count:
            break

    # Merge serendipity into results
    # Replace bottom items with serendipity
    if serendipity_items:
        diversified = diversified[: k - len(serendipity_items)] + serendipity_items

    return diversified
