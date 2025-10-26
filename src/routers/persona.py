"""
Persona profile management endpoints.
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import Session, select
from src.db import get_session
from src.models.user import PersonaProfile, User
from src.services.persona import initialize_persona
from src.utils.logging import get_logger

router = APIRouter(tags=["persona"])
logger = get_logger(__name__)


@router.get("/persona/{user_id}")
def get_persona(
    user_id: int,
    session: Session = Depends(get_session),
):
    """
    Get user's persona profile (human-readable summary).

    Returns redacted view without internal weights - only top preferences
    and confidence metrics.
    """
    persona = session.exec(
        select(PersonaProfile).where(PersonaProfile.user_id == user_id)
    ).first()

    if not persona:
        raise HTTPException(status_code=404, detail="Persona not found")

    # Build human-readable summary
    blob = persona.blob

    # Top 3 topic affinities
    topic_aff = blob.get("topic_affinity", {})
    top_topics = sorted(topic_aff.items(), key=lambda x: x[1], reverse=True)[:3]
    top_topics_readable = [
        {"topic": t.replace("_", " "), "strength": round(v, 2)}
        for t, v in top_topics
    ]

    # Top 2 intents
    intent_pref = blob.get("intent_pref", {})
    top_intents = sorted(intent_pref.items(), key=lambda x: x[1], reverse=True)[:2]
    top_intents_readable = [
        {"intent": i, "strength": round(v, 2)}
        for i, v in top_intents
    ]

    # Depth preference
    depth_format = blob.get("depth_format", {})
    prefers_deep = depth_format.get("deep", 0.5) > 0.6

    # Novelty
    novelty = blob.get("novelty", 0.5)

    # Social expression
    social_expression = blob.get("social_expression", 0.5)
    is_social = social_expression > 0.6

    # Universe mix
    universe_mix = blob.get("universe_mix", {"builder_weight": 50, "human_weight": 50})

    # Most active time slots (top 3)
    time_prefs = blob.get("time_prefs", {})
    top_times = sorted(time_prefs.items(), key=lambda x: x[1], reverse=True)[:3]
    top_times_readable = [{"time_slot": t, "frequency": round(v, 2)} for t, v in top_times]

    # Sample counts
    sample_counts = blob.get("sample_counts", {"total": 0})

    return {
        "user_id": user_id,
        "confidence": round(persona.confidence, 2),
        "version": persona.version,
        "updated_at": persona.updated_at.isoformat(),
        "summary": {
            "top_interests": top_topics_readable,
            "preferred_intents": top_intents_readable,
            "depth_preference": "in-depth" if prefers_deep else "quick-read",
            "novelty_appetite": round(novelty, 2),
            "social_sharing": "high" if is_social else "private",
            "universe_mix": {
                "builder": round(universe_mix["builder_weight"], 1),
                "human": round(universe_mix["human_weight"], 1),
            },
            "most_active_times": top_times_readable,
        },
        "sample_size": sample_counts["total"],
    }


@router.delete("/persona/{user_id}")
def delete_persona(
    user_id: int,
    session: Session = Depends(get_session),
):
    """
    Delete user's persona profile and reset to cold-start.

    Preserves interaction history but clears learned preferences.
    User will get fresh recommendations based on archetype only.
    """
    # Delete persona
    persona = session.exec(
        select(PersonaProfile).where(PersonaProfile.user_id == user_id)
    ).first()

    if persona:
        session.delete(persona)
        session.commit()

    # Re-initialize with archetype hint
    user = session.exec(select(User).where(User.id == user_id)).first()
    if user:
        initialize_persona(session, user_id, user.archetype_hint)

    logger.info(f"Reset persona for user {user_id}")

    return {"status": "persona reset", "user_id": user_id}
