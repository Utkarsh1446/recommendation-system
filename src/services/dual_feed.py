"""
Dual-feed model for Humanverse × Builderverse content mixing.
"""
from typing import Tuple
from sqlmodel import Session, select
from src.models.user import User
from src.models.interaction import Interaction
from src.models.content import Content, ContentMetadata
from src.utils.enums import Archetype, Universe, InteractionType
from src.config import get_settings
from src.utils.logging import get_logger
from datetime import datetime, timedelta

logger = get_logger(__name__)
settings = get_settings()


# Archetype to initial builder:human ratio
ARCHETYPE_RATIOS = {
    Archetype.PURE_NORMIE: (10, 90),
    Archetype.BRIDGE: (30, 70),
    Archetype.SMART_CURIOUS: (50, 50),
    Archetype.SEMI_WEB3: (70, 30),
    Archetype.WEB3_NATIVE: (90, 10),
}


def initial_feed_mix(archetype: Archetype) -> Tuple[float, float]:
    """
    Get initial builder/human weights from archetype.

    Args:
        archetype: User archetype

    Returns:
        (builder_weight, human_weight) as percentages
    """
    return ARCHETYPE_RATIOS.get(archetype, (50, 50))


def adjust_mix(session: Session, user_id: int) -> Tuple[float, float]:
    """
    Dynamically adjust feed mix based on Web3 Resonance Score (WRS).

    WRS increases on positive engagement with builder content,
    decays on skips, and shifts the builder:human ratio.

    Args:
        session: Database session
        user_id: User ID

    Returns:
        (builder_weight, human_weight) as percentages
    """
    user = session.exec(select(User).where(User.id == user_id)).first()
    if not user:
        return (50, 50)

    # Get initial mix from archetype
    if user.archetype_hint:
        builder_pct, human_pct = initial_feed_mix(user.archetype_hint)
    else:
        builder_pct, human_pct = (50, 50)

    # Adjust based on WRS
    # WRS ranges roughly [-1, 1]; 0 = neutral
    wrs = user.wrs
    adjustment = wrs * 20  # Max ±20% shift

    builder_pct = max(10, min(90, builder_pct + adjustment))
    human_pct = 100 - builder_pct

    # Ensure minimum bridge content (settings.bridge_content_min_pct on each side)
    min_bridge = settings.bridge_content_min_pct
    if builder_pct > 100 - min_bridge:
        builder_pct = 100 - min_bridge
        human_pct = min_bridge
    elif builder_pct < min_bridge:
        builder_pct = min_bridge
        human_pct = 100 - min_bridge

    logger.info(f"User {user_id} feed mix: builder={builder_pct:.0f}%, human={human_pct:.0f}% (WRS={wrs:.2f})")
    return (builder_pct, human_pct)


def update_wrs(
    session: Session,
    user_id: int,
    content_id: int,
    interaction_type: InteractionType,
):
    """
    Update Web3 Resonance Score based on interaction with content.

    Positive interactions with builder content boost WRS.
    Skips decay it.

    Args:
        session: Database session
        user_id: User ID
        content_id: Content ID
        interaction_type: Interaction type
    """
    user = session.exec(select(User).where(User.id == user_id)).first()
    if not user:
        return

    # Get content universe
    content = session.exec(select(Content).where(Content.id == content_id)).first()
    metadata = session.exec(
        select(ContentMetadata).where(ContentMetadata.content_id == content_id)
    ).first()

    if not content or not metadata:
        return

    # Only adjust WRS for builder content
    if metadata.universe != Universe.BUILDERVERSE:
        return

    # Adjust WRS
    if interaction_type in [InteractionType.LIKE, InteractionType.SAVE, InteractionType.COMMENT, InteractionType.SHARE]:
        # Positive engagement: boost
        user.wrs = min(1.0, user.wrs * settings.wrs_boost_rate + 0.05)
    elif interaction_type == InteractionType.SKIP:
        # Skip: decay
        user.wrs = max(-1.0, user.wrs * settings.wrs_decay_rate - 0.02)

    session.commit()
    logger.info(f"Updated WRS for user {user_id}: {user.wrs:.3f}")


def get_universe_target_counts(k: int, builder_pct: float, human_pct: float) -> dict:
    """
    Calculate target counts for each universe given total k and percentages.

    Args:
        k: Total number of items
        builder_pct: Builder percentage
        human_pct: Human percentage

    Returns:
        Dict with target counts per universe
    """
    builder_count = int(k * builder_pct / 100)
    human_count = int(k * human_pct / 100)

    # Ensure at least bridge content minimum
    min_bridge = max(1, int(k * settings.bridge_content_min_pct / 100))

    # Reserve some slots for bridge
    bridge_count = min_bridge

    # Adjust builder/human to make room for bridge
    if builder_count + human_count + bridge_count > k:
        diff = (builder_count + human_count + bridge_count) - k
        # Subtract from majority
        if builder_count > human_count:
            builder_count = max(1, builder_count - diff)
        else:
            human_count = max(1, human_count - diff)

    return {
        "builder": builder_count,
        "human": human_count,
        "bridge": bridge_count,
    }
