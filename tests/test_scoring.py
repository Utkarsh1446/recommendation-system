"""
Test scoring and emotion regulation logic.
"""
import pytest
import numpy as np
from datetime import datetime
from src.services.scoring import score_content
from src.services.drift import get_regulation_target
from src.models.content import ContentMetadata
from src.utils.enums import Universe


def test_regulation_target_negative_valence_night():
    """Test that negative valence at night targets calm/positive."""
    target_valence, target_energy = get_regulation_target(
        valence=-0.5,
        energy=-0.2,
        hour=23,  # Night
    )

    # Should nudge toward positive, calm
    assert target_valence > -0.5
    assert target_energy < -0.2


def test_regulation_target_morning():
    """Test that morning targets positive/energized."""
    target_valence, target_energy = get_regulation_target(
        valence=0.0,
        energy=0.0,
        hour=9,  # Morning
    )

    # Should nudge toward positive and energized
    assert target_valence > 0.0
    assert target_energy > 0.0


def test_scoring_semantic_similarity():
    """Test that semantic similarity contributes to score."""
    user_vector = [0.1] * 384
    content_metadata = ContentMetadata(
        content_id=1,
        embed=[0.1] * 384,  # Identical vector
        primary_emotion="joy",
        tone="warm",
        energy_level="high",
        category="motivation",
        ideal_time_slot="8-10",
        sentiment_scores={"positive": 0.9, "negative": 0.1},
        emotion_scores={"joy": 0.8},
    )

    score, explanation = score_content(
        user_vector=user_vector,
        user_valence=0.5,
        user_energy=0.5,
        content_id=1,
        content_metadata=content_metadata,
        recent_topics=[],
        recent_authors=[],
        now=datetime(2024, 1, 1, 9, 0),
    )

    # Identical vectors should give high similarity
    assert score > 0.8
    assert "semantic match" in explanation


def test_scoring_time_alignment():
    """Test that content matching time slot gets bonus."""
    user_vector = [0.1] * 384
    content_metadata = ContentMetadata(
        content_id=1,
        embed=[0.1] * 384,
        primary_emotion="joy",
        tone="driven",
        energy_level="high",
        category="learning",
        ideal_time_slot="8-10",
        sentiment_scores={"positive": 0.9, "negative": 0.1},
        emotion_scores={"joy": 0.8},
    )

    score, explanation = score_content(
        user_vector=user_vector,
        user_valence=0.5,
        user_energy=0.5,
        content_id=1,
        content_metadata=content_metadata,
        recent_topics=[],
        recent_authors=[],
        now=datetime(2024, 1, 1, 9, 0),  # 9 AM = slot 8-10
    )

    assert "time fit" in explanation


def test_scoring_fatigue_penalty():
    """Test that repeated topics get penalized."""
    user_vector = [0.1] * 384
    content_metadata = ContentMetadata(
        content_id=1,
        embed=[0.1] * 384,
        primary_emotion="joy",
        tone="warm",
        energy_level="high",
        category="startups",
        ideal_time_slot="8-10",
        sentiment_scores={"positive": 0.9, "negative": 0.1},
        emotion_scores={"joy": 0.8},
    )

    # Recent topics include many "startups"
    recent_topics = ["startups"] * 5

    score, explanation = score_content(
        user_vector=user_vector,
        user_valence=0.5,
        user_energy=0.5,
        content_id=1,
        content_metadata=content_metadata,
        recent_topics=recent_topics,
        recent_authors=[],
        now=datetime(2024, 1, 1, 9, 0),
    )

    assert "fatigue" in explanation.lower()


def test_scoring_emotion_regulation_boost():
    """Test that content helping regulation gets boosted."""
    user_vector = [0.1] * 384

    # Content with positive sentiment (should help regulate negative valence)
    content_metadata = ContentMetadata(
        content_id=1,
        embed=[0.1] * 384,
        primary_emotion="joy",
        tone="warm",
        energy_level="high",
        category="motivation",
        ideal_time_slot="8-10",
        sentiment_scores={"positive": 0.9, "negative": 0.1},
        emotion_scores={"joy": 0.8},
    )

    score, explanation = score_content(
        user_vector=user_vector,
        user_valence=-0.5,  # Negative state
        user_energy=0.0,
        content_id=1,
        content_metadata=content_metadata,
        recent_topics=[],
        recent_authors=[],
        now=datetime(2024, 1, 1, 9, 0),
    )

    assert "regulation" in explanation.lower()
