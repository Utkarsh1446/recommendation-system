"""
Recommendation endpoint.
"""
from typing import Optional
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlmodel import Session, select
from src.db import get_session
from src.models.user import User, UserEmotionState
from src.models.content import Content, ContentMetadata
from src.models.meta import RecHistory, RecExplanation
from src.schemas.recommend import RecommendationResponse, RecommendationItem, UserCreateRequest
from src.schemas.content import ContentResponse
from src.services.faiss_index import get_faiss_index
from src.services.scoring import rank_candidates
from src.services.dual_feed import adjust_mix, get_universe_target_counts
from src.utils.enums import Universe
from src.utils.logging import get_logger
from datetime import datetime

router = APIRouter(tags=["recommend"])
logger = get_logger(__name__)


@router.post("/users")
def create_user(
    request: UserCreateRequest,
    session: Session = Depends(get_session),
):
    """Create a new user with optional archetype."""
    user = User(archetype_hint=request.archetype_hint)
    session.add(user)
    session.commit()
    session.refresh(user)

    logger.info(f"Created user {user.id} with archetype {request.archetype_hint}")
    return {"user_id": user.id, "archetype": request.archetype_hint}


@router.get("/recommend", response_model=RecommendationResponse)
def get_recommendations(
    user_id: int = Query(..., description="User ID"),
    k: int = Query(20, description="Number of recommendations"),
    session: Session = Depends(get_session),
):
    """
    Get personalized recommendations for a user.

    Algorithm:
    1. Get user emotional state
    2. Determine dual-feed mix (builder/human/bridge)
    3. Retrieve candidates from FAISS (semantic search)
    4. Score and rank with time weights, emotion regulation, entropy
    5. Return top-k with explanations
    """
    # Verify user exists
    user = session.exec(select(User).where(User.id == user_id)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Get user state
    user_state = session.exec(
        select(UserEmotionState).where(UserEmotionState.user_id == user_id)
    ).first()

    # If no state yet, do cold-start exploration
    if not user_state or not user_state.vector:
        return _cold_start_recommendations(session, user_id, k)

    # Get dual-feed mix
    builder_pct, human_pct = adjust_mix(session, user_id)
    universe_targets = get_universe_target_counts(k, builder_pct, human_pct)

    # Retrieve candidates via FAISS semantic search
    faiss_index = get_faiss_index()
    candidate_results = faiss_index.search(user_state.vector, k=k * 3)  # Over-fetch for filtering

    if not candidate_results:
        logger.warning(f"No FAISS results for user {user_id}")
        return RecommendationResponse(
            user_id=user_id,
            items=[],
            user_valence=user_state.valence,
            user_energy=user_state.energy,
        )

    candidate_ids = [cid for cid, _ in candidate_results]

    # Filter candidates by universe to meet dual-feed targets
    filtered_candidates = _filter_by_universe(
        session, candidate_ids, universe_targets
    )

    # Rank filtered candidates
    ranked = rank_candidates(session, user_id, filtered_candidates, k=k)

    # Build response
    items = []
    served_ids = []
    served_scores = []

    for content_id, score, explanation in ranked:
        content = session.exec(select(Content).where(Content.id == content_id)).first()
        metadata = session.exec(
            select(ContentMetadata).where(ContentMetadata.content_id == content_id)
        ).first()

        if not content or not metadata:
            continue

        content_response = ContentResponse(
            id=content.id,
            text=content.text,
            media_type=content.media_type.value,
            author_id=content.author_id,
            topic=content.topic,
            primary_emotion=metadata.primary_emotion,
            tone=metadata.tone,
            category=metadata.category,
            universe=metadata.universe.value if metadata.universe else None,
        )

        items.append(
            RecommendationItem(
                content=content_response,
                score=score,
                why=explanation,
            )
        )

        served_ids.append(content_id)
        served_scores.append(score)

        # Store explanation
        explanation_record = RecExplanation(
            user_id=user_id,
            content_id=content_id,
            why=explanation,
        )
        session.add(explanation_record)

    # Record recommendation history
    history = RecHistory(
        user_id=user_id,
        served_ids=served_ids,
        scores=served_scores,
    )
    session.add(history)
    session.commit()

    logger.info(f"Served {len(items)} recommendations to user {user_id}")

    return RecommendationResponse(
        user_id=user_id,
        items=items,
        user_valence=user_state.valence,
        user_energy=user_state.energy,
    )


def _cold_start_recommendations(
    session: Session, user_id: int, k: int
) -> RecommendationResponse:
    """
    Cold-start recommendations for new users.
    Return diverse, popular, or random content.
    """
    # Get random sample across categories
    contents = session.exec(select(Content).limit(k * 2)).all()

    import random
    sampled = random.sample(contents, min(k, len(contents)))

    items = []
    for content in sampled:
        metadata = session.exec(
            select(ContentMetadata).where(ContentMetadata.content_id == content.id)
        ).first()

        content_response = ContentResponse(
            id=content.id,
            text=content.text,
            media_type=content.media_type.value,
            author_id=content.author_id,
            topic=content.topic,
            primary_emotion=metadata.primary_emotion if metadata else None,
            tone=metadata.tone if metadata else None,
            category=metadata.category if metadata else None,
            universe=metadata.universe.value if metadata and metadata.universe else None,
        )

        items.append(
            RecommendationItem(
                content=content_response,
                score=1.0,
                why="new user - exploring diverse content",
            )
        )

    return RecommendationResponse(
        user_id=user_id,
        items=items,
        user_valence=0.0,
        user_energy=0.0,
    )


def _filter_by_universe(
    session: Session,
    candidate_ids: list[int],
    universe_targets: dict,
) -> list[int]:
    """
    Filter candidates to meet universe distribution targets.

    Args:
        session: DB session
        candidate_ids: List of candidate content IDs
        universe_targets: Dict with target counts per universe

    Returns:
        Filtered list of candidate IDs
    """
    # Group candidates by universe
    universe_buckets = {
        Universe.BUILDERVERSE: [],
        Universe.HUMANVERSE: [],
        Universe.BRIDGE: [],
    }

    for cid in candidate_ids:
        metadata = session.exec(
            select(ContentMetadata).where(ContentMetadata.content_id == cid)
        ).first()

        if metadata and metadata.universe:
            universe_buckets[metadata.universe].append(cid)

    # Sample from each bucket according to targets
    filtered = []

    for universe, target_count in [
        (Universe.BUILDERVERSE, universe_targets.get("builder", 0)),
        (Universe.HUMANVERSE, universe_targets.get("human", 0)),
        (Universe.BRIDGE, universe_targets.get("bridge", 0)),
    ]:
        bucket = universe_buckets[universe]
        sampled = bucket[:target_count]  # Take top candidates
        filtered.extend(sampled)

    return filtered
