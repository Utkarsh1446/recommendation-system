"""
User emotional state tracking and drift detection.
Implements the "mirror → regulate" emotional progression.
"""
import numpy as np
from typing import List, Optional
from sqlmodel import Session, select
from src.models.user import UserEmotionState, User
from src.models.interaction import Interaction
from src.models.content import ContentMetadata
from src.utils.enums import InteractionType
from src.config import get_settings
from src.utils.logging import get_logger
from datetime import datetime, timedelta

logger = get_logger(__name__)
settings = get_settings()


def update_user_state(
    session: Session,
    user_id: int,
    content_vector: List[float],
    content_metadata: ContentMetadata,
    interaction_type: InteractionType,
):
    """
    Update user's emotional state based on interaction.

    Interaction semantics:
    - like: identification (weight 1.0)
    - save: regulation/healing (weight 1.2)
    - comment: cognitive engagement (weight 1.3)
    - share: self-expression (weight 1.5)
    - skip: disinterest (weight -1.0)

    Args:
        session: Database session
        user_id: User ID
        content_vector: Content embedding vector
        content_metadata: Content metadata
        interaction_type: Type of interaction
    """
    # Get interaction weight
    weight_map = {
        InteractionType.LIKE: settings.weight_like,
        InteractionType.SAVE: settings.weight_save,
        InteractionType.COMMENT: settings.weight_comment,
        InteractionType.SHARE: settings.weight_share,
        InteractionType.SKIP: settings.weight_skip,
    }
    weight = weight_map.get(interaction_type, 0.0)

    # Get or create user state
    state = session.exec(
        select(UserEmotionState).where(UserEmotionState.user_id == user_id)
    ).first()

    if state is None:
        # Initialize new state
        state = UserEmotionState(
            user_id=user_id,
            valence=0.0,
            energy=0.0,
            vector=content_vector,
        )
        session.add(state)
    else:
        # Update existing state with weighted moving average
        if not state.vector:
            state.vector = content_vector
        else:
            # Blend previous state with new content
            alpha = 0.3  # Learning rate
            current_vec = np.array(state.vector)
            new_vec = np.array(content_vector)

            if weight > 0:
                # Positive interaction: move toward content
                blended = (1 - alpha) * current_vec + alpha * new_vec * weight
            else:
                # Skip: move away slightly
                blended = current_vec - alpha * new_vec * abs(weight)

            # Normalize
            blended = blended / (np.linalg.norm(blended) + 1e-8)
            state.vector = blended.tolist()

    # Update valence and energy from emotion/sentiment
    _update_valence_energy(state, content_metadata, weight)
    state.updated_at = datetime.utcnow()

    session.commit()
    session.refresh(state)

    logger.info(
        f"Updated user {user_id} state: valence={state.valence:.2f}, energy={state.energy:.2f}"
    )


def _update_valence_energy(
    state: UserEmotionState,
    metadata: ContentMetadata,
    weight: float,
):
    """
    Update valence/energy from content metadata.

    Valence: positive/negative emotional tone
    Energy: high/low arousal
    """
    # Map sentiment to valence delta
    if metadata.sentiment_scores:
        pos = metadata.sentiment_scores.get("positive", 0)
        neg = metadata.sentiment_scores.get("negative", 0)
        valence_delta = (pos - neg) * weight * 0.1
    else:
        valence_delta = 0.0

    # Map energy level to energy delta
    energy_map = {"high": 0.5, "medium": 0.0, "low": -0.5}
    energy_delta = energy_map.get(metadata.energy_level, 0.0) * weight * 0.1

    # Apply deltas with decay
    decay = 0.95
    state.valence = state.valence * decay + valence_delta
    state.energy = state.energy * decay + energy_delta

    # Clamp to [-1, 1]
    state.valence = max(-1.0, min(1.0, state.valence))
    state.energy = max(-1.0, min(1.0, state.energy))


def get_regulation_target(valence: float, energy: float, hour: int) -> tuple[float, float]:
    """
    Determine regulation target based on current state and time.

    Mirror → regulate: first match mood, then gently nudge positive.

    Args:
        valence: Current valence (-1 to 1)
        energy: Current energy (-1 to 1)
        hour: Hour of day (0-23)

    Returns:
        (target_valence, target_energy) for gentle regulation
    """
    # Night time (22-5): prefer calm, slightly positive
    if 22 <= hour or hour < 5:
        target_valence = max(valence, 0.0) + 0.1
        target_energy = min(energy, 0.0) - 0.1
    # Morning (5-12): prefer positive, energized
    elif 5 <= hour < 12:
        target_valence = min(valence + 0.15, 0.8)
        target_energy = min(energy + 0.15, 0.7)
    # Afternoon (12-18): maintain, slight uplift
    elif 12 <= hour < 18:
        target_valence = min(valence + 0.1, 0.6)
        target_energy = energy  # Keep current
    # Evening (18-22): gentle wind-down
    else:
        target_valence = min(valence + 0.1, 0.5)
        target_energy = max(energy - 0.1, -0.3)

    # Clamp
    target_valence = max(-1.0, min(1.0, target_valence))
    target_energy = max(-1.0, min(1.0, target_energy))

    return target_valence, target_energy


def detect_momentum_pattern(session: Session, user_id: int, window_minutes: int = 30) -> str:
    """
    Detect user's recent interaction momentum pattern.

    Returns:
        Pattern string: "calm_save_streak", "humor_switch", "rapid_scroll", "engaged"
    """
    since = datetime.utcnow() - timedelta(minutes=window_minutes)
    recent = session.exec(
        select(Interaction)
        .where(Interaction.user_id == user_id)
        .where(Interaction.ts >= since)
        .order_by(Interaction.ts.desc())
    ).all()

    if not recent:
        return "neutral"

    # Check for save streak (regulation behavior)
    save_count = sum(1 for i in recent if i.type == InteractionType.SAVE)
    if save_count >= 3:
        return "calm_save_streak"

    # Check for rapid skips
    skip_count = sum(1 for i in recent if i.type == InteractionType.SKIP)
    if skip_count >= 5:
        return "rapid_scroll"

    # Check for high engagement (comments/shares)
    engaged_count = sum(
        1 for i in recent if i.type in [InteractionType.COMMENT, InteractionType.SHARE]
    )
    if engaged_count >= 2:
        return "engaged"

    return "browsing"
