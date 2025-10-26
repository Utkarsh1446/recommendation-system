"""
User interaction tracking endpoint.
"""
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select
from src.db import get_session
from src.schemas.recommend import InteractionRequest
from src.models.interaction import Interaction
from src.models.content import ContentMetadata
from src.services.drift import update_user_state
from src.services.dual_feed import update_wrs
from src.services.persona import update_persona
from src.utils.logging import get_logger

router = APIRouter(tags=["interact"])
logger = get_logger(__name__)


@router.post("/interact")
def record_interaction(
    request: InteractionRequest,
    session: Session = Depends(get_session),
):
    """
    Record a user interaction with content.

    Updates:
    - Interaction history
    - User emotional state (drift)
    - Web3 Resonance Score (WRS)

    Returns confirmation.
    """
    # Get content metadata
    metadata = session.exec(
        select(ContentMetadata).where(ContentMetadata.content_id == request.content_id)
    ).first()

    if not metadata:
        raise HTTPException(status_code=404, detail="Content not found")

    # Record interaction
    interaction = Interaction(
        user_id=request.user_id,
        content_id=request.content_id,
        type=request.type,
        dwell_ms=request.dwell_ms,
    )
    session.add(interaction)
    session.commit()

    # Update user emotional state
    update_user_state(
        session,
        request.user_id,
        metadata.embed,
        metadata,
        request.type,
    )

    # Update WRS for dual-feed
    update_wrs(
        session,
        request.user_id,
        request.content_id,
        request.type,
    )

    # Update persona profile (NEW)
    update_persona(
        session,
        request.user_id,
        interaction,
        metadata,
        datetime.utcnow(),
    )

    logger.info(
        f"Recorded {request.type} interaction: user={request.user_id}, content={request.content_id}"
    )

    return {"status": "recorded", "interaction_id": interaction.id}
