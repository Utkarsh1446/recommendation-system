"""
User simulation pipeline for testing time-adaptive and emotion-aware behavior.
"""
import random
from datetime import datetime, time
from sqlmodel import Session, select
from src.db import engine
from src.models.user import User, UserEmotionState
from src.models.content import Content
from src.utils.enums import InteractionType, Archetype
from src.routers.recommend import get_recommendations
from src.routers.interact import record_interaction
from src.schemas.recommend import InteractionRequest
from src.utils.logging import get_logger

logger = get_logger(__name__)


# Simulate different user personas
PERSONAS = [
    {
        "name": "Motivated AM",
        "archetype": Archetype.WEB3_NATIVE,
        "simulate_hour": 9,  # 9 AM
        "interaction_bias": {
            InteractionType.LIKE: 0.5,
            InteractionType.SAVE: 0.3,
            InteractionType.SHARE: 0.1,
            InteractionType.SKIP: 0.1,
        },
    },
    {
        "name": "Fatigued 2-4 PM",
        "archetype": Archetype.BRIDGE,
        "simulate_hour": 15,  # 3 PM
        "interaction_bias": {
            InteractionType.LIKE: 0.3,
            InteractionType.SAVE: 0.2,
            InteractionType.SKIP: 0.5,
        },
    },
    {
        "name": "Reflective 9-12 PM",
        "archetype": Archetype.SMART_CURIOUS,
        "simulate_hour": 22,  # 10 PM
        "interaction_bias": {
            InteractionType.LIKE: 0.4,
            InteractionType.SAVE: 0.4,
            InteractionType.COMMENT: 0.1,
            InteractionType.SKIP: 0.1,
        },
    },
    {
        "name": "Overthinking 12-3 AM",
        "archetype": Archetype.PURE_NORMIE,
        "simulate_hour": 1,  # 1 AM
        "interaction_bias": {
            InteractionType.SAVE: 0.5,
            InteractionType.LIKE: 0.2,
            InteractionType.SKIP: 0.3,
        },
    },
]


def create_persona_user(session: Session, persona: dict) -> int:
    """Create a user for a persona."""
    user = User(archetype_hint=persona["archetype"])
    session.add(user)
    session.commit()
    session.refresh(user)
    logger.info(f"Created user {user.id} for persona: {persona['name']}")
    return user.id


def simulate_session(session: Session, user_id: int, persona: dict, num_interactions: int = 10):
    """
    Simulate a browsing session for a user.

    Args:
        session: DB session
        user_id: User ID
        persona: Persona config
        num_interactions: Number of items to interact with
    """
    # Override datetime for time-of-day simulation
    simulated_time = datetime.now().replace(hour=persona["simulate_hour"])

    logger.info(
        f"Simulating session for {persona['name']} at hour {persona['simulate_hour']}"
    )

    # Get recommendations (using current implementation)
    # NOTE: For true time-based testing, we'd need to inject the simulated_time
    # into the recommendation logic. Here we approximate.

    # Fetch some content to interact with
    contents = session.exec(select(Content).limit(num_interactions * 2)).all()

    if not contents:
        logger.warning("No content available for simulation")
        return

    sampled_contents = random.sample(contents, min(num_interactions, len(contents)))

    interaction_bias = persona["interaction_bias"]
    interaction_types = list(interaction_bias.keys())
    interaction_weights = list(interaction_bias.values())

    for content in sampled_contents:
        # Choose interaction type based on bias
        interaction_type = random.choices(interaction_types, weights=interaction_weights, k=1)[0]

        # Dwell time
        dwell_ms = random.randint(1000, 10000) if interaction_type != InteractionType.SKIP else 500

        # Record interaction
        request = InteractionRequest(
            user_id=user_id,
            content_id=content.id,
            type=interaction_type,
            dwell_ms=dwell_ms,
        )

        try:
            record_interaction(request, session)
            logger.info(f"  {interaction_type.value} content {content.id}")
        except Exception as e:
            logger.error(f"  Failed to record interaction: {e}")

    # Check final emotional state
    user_state = session.exec(
        select(UserEmotionState).where(UserEmotionState.user_id == user_id)
    ).first()

    if user_state:
        logger.info(
            f"Final state for {persona['name']}: valence={user_state.valence:.2f}, energy={user_state.energy:.2f}"
        )


def main():
    """Run user simulations for all personas."""
    with Session(engine) as session:
        for persona in PERSONAS:
            user_id = create_persona_user(session, persona)
            simulate_session(session, user_id, persona, num_interactions=15)

    logger.info("Simulation complete")


if __name__ == "__main__":
    main()
