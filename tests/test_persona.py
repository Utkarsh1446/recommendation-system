"""
Test persona learning and updates.
"""
import pytest
import numpy as np
from datetime import datetime
from sqlmodel import Session, create_engine, SQLModel
from src.models.user import User, PersonaProfile
from src.models.content import Content, ContentMetadata
from src.models.interaction import Interaction
from src.services.persona import (
    initialize_persona,
    update_persona,
    extract_features,
    persona_to_vector,
    content_to_persona_vector,
)
from src.utils.enums import Archetype, InteractionType, Universe, Intent, CognitiveDepth


@pytest.fixture
def test_session():
    """Create temporary in-memory database for testing."""
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def test_initialize_persona(test_session):
    """Test persona initialization with archetype preset."""
    user = User(archetype_hint=Archetype.WEB3_NATIVE)
    test_session.add(user)
    test_session.commit()
    test_session.refresh(user)

    initialize_persona(test_session, user.id, Archetype.WEB3_NATIVE)

    persona = test_session.get(PersonaProfile, user.id)
    assert persona is not None
    assert persona.confidence < 0.5  # Cold-start has low confidence
    assert "topic_affinity" in persona.blob
    assert persona.blob["topic_affinity"]["startups_crypto_markets_design"] > 0.4  # Web3 native bias


def test_extract_features_like():
    """Test feature extraction from a 'like' interaction."""
    metadata = ContentMetadata(
        content_id=1,
        category="startups",
        intent=Intent.TEACH,
        tone="driven",
        energy_level="high",
        cognitive_depth=CognitiveDepth.DEEP,
        embed=[0.1] * 384,
    )

    features = extract_features(
        InteractionType.LIKE,
        metadata,
        dwell_ms=3000,
        current_time=datetime(2024, 1, 1, 9, 0),  # 9 AM
    )

    assert "topic_affinity" in features
    assert "intent_pref" in features
    assert "time_prefs" in features
    assert features["time_prefs"]["8-10"] > 0  # 9 AM falls in 8-10 bucket


def test_extract_features_save_increases_depth():
    """Test that 'save' interactions boost depth preference."""
    metadata = ContentMetadata(
        content_id=1,
        category="philosophy",
        cognitive_depth=CognitiveDepth.DEEP,
        tone="reflective",
        energy_level="low",
        embed=[0.1] * 384,
    )

    features = extract_features(
        InteractionType.SAVE,
        metadata,
        dwell_ms=12000,  # Long dwell
        current_time=datetime.now(),
    )

    # Save should boost depth
    assert "depth_format" in features
    assert features["depth_format"]["deep"] > 0.5


def test_persona_updates_normalize():
    """Test that persona distributions normalize to probabilities."""
    user = User()
    test_session = pytest.importorskip("sqlmodel").Session(
        create_engine("sqlite:///:memory:")
    )
    SQLModel.metadata.create_all(test_session.get_bind())
    test_session.add(user)
    test_session.commit()
    test_session.refresh(user)

    initialize_persona(test_session, user.id)
    persona = test_session.get(PersonaProfile, user.id)

    # Check that topic affinities sum to ~1.0
    topic_sum = sum(persona.blob["topic_affinity"].values())
    assert abs(topic_sum - 1.0) < 0.01

    # Check that intent prefs sum to ~1.0
    intent_sum = sum(persona.blob["intent_pref"].values())
    assert abs(intent_sum - 1.0) < 0.01


def test_persona_to_vector():
    """Test persona blob to vector conversion."""
    persona_blob = {
        "topic_affinity": {
            "love_relationships": 0.1,
            "lifestyle_food": 0.1,
            "humor_memes": 0.1,
            "psychology_art_storytelling": 0.2,
            "startups_crypto_markets_design": 0.4,
            "philosophy": 0.1,
        },
        "intent_pref": {
            "learn": 0.4,
            "reflect": 0.2,
            "question": 0.2,
            "meme": 0.1,
            "flex_shareable": 0.1,
        },
        "tone_energy": {
            "warm_low": 0.1,
            "warm_medium": 0.1,
            "warm_high": 0.1,
            "neutral_low": 0.1,
            "neutral_medium": 0.2,
            "neutral_high": 0.1,
            "assertive_low": 0.1,
            "assertive_medium": 0.1,
            "assertive_high": 0.1,
        },
        "depth_format": {
            "surface": 0.3,
            "deep": 0.7,
            "short_form": 0.3,
            "long_form": 0.7,
            "text": 0.9,
        },
        "novelty": 0.6,
        "social_expression": 0.7,
        "universe_mix": {"builder_weight": 70, "human_weight": 30},
    }

    vec = persona_to_vector(persona_blob)

    # Check vector shape
    assert isinstance(vec, np.ndarray)
    assert len(vec) > 20  # Should have all facets

    # Check values are in reasonable range
    assert np.all(vec >= 0)
    assert np.all(vec <= 1.0)


def test_content_to_persona_vector():
    """Test content metadata to persona vector conversion."""
    metadata = ContentMetadata(
        content_id=1,
        category="startups",
        intent=Intent.TEACH,
        tone="driven",
        energy_level="high",
        cognitive_depth=CognitiveDepth.DEEP,
        universe=Universe.BUILDERVERSE,
        embed=[0.1] * 384,
    )

    vec = content_to_persona_vector(metadata)

    assert isinstance(vec, np.ndarray)
    assert len(vec) > 20
    # Builder content should have high builder weight
    assert vec[-1] > 0.8  # Last element is builder ratio


def test_persona_update_changes_preferences(test_session):
    """Test that multiple interactions shift persona preferences."""
    # Create user
    user = User()
    test_session.add(user)
    test_session.commit()
    test_session.refresh(user)

    initialize_persona(test_session, user.id)

    # Create content
    content = Content(text="Test", author_id="test")
    test_session.add(content)
    test_session.commit()
    test_session.refresh(content)

    metadata = ContentMetadata(
        content_id=content.id,
        category="startups",
        tone="driven",
        energy_level="high",
        intent=Intent.TEACH,
        embed=[0.1] * 384,
        sentiment_scores={"positive": 0.8},
        emotion_scores={"joy": 0.7},
    )
    test_session.add(metadata)
    test_session.commit()

    # Record multiple likes on startup content
    for _ in range(5):
        interaction = Interaction(
            user_id=user.id,
            content_id=content.id,
            type=InteractionType.LIKE,
            dwell_ms=3000,
        )
        test_session.add(interaction)
        test_session.commit()
        test_session.refresh(interaction)

        update_persona(test_session, user.id, interaction, metadata, datetime.utcnow())

    # Check persona shifted toward startups
    persona = test_session.get(PersonaProfile, user.id)
    assert persona.blob["topic_affinity"]["startups_crypto_markets_design"] > 0.25  # Increased


def test_exploration_rate_varies_with_novelty():
    """Test that exploration rate increases with novelty preference."""
    from src.services.persona import get_exploration_rate

    # Low novelty persona
    low_novelty_persona = PersonaProfile(
        user_id=1,
        blob={"novelty": 0.2},
        confidence=0.8,
    )

    # High novelty persona
    high_novelty_persona = PersonaProfile(
        user_id=2,
        blob={"novelty": 0.9},
        confidence=0.8,
    )

    low_rate = get_exploration_rate(low_novelty_persona)
    high_rate = get_exploration_rate(high_novelty_persona)

    assert high_rate > low_rate
