"""
Test anti-fatigue entropy and diversity logic.
"""
import pytest
from src.services.scoring import apply_diversity
from src.models.content import ContentMetadata
from src.utils.enums import Universe
from sqlmodel import Session, create_engine, SQLModel
from src.config import get_settings

settings = get_settings()


@pytest.fixture
def test_session():
    """Create a temporary in-memory database session for testing."""
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        # Add test metadata
        for i in range(20):
            category = "startups" if i < 10 else "philosophy"
            metadata = ContentMetadata(
                content_id=i + 1,
                category=category,
                embed=[0.1] * 384,
                primary_emotion="joy",
                tone="warm",
                energy_level="medium",
                universe=Universe.BUILDERVERSE if category == "startups" else Universe.HUMANVERSE,
            )
            session.add(metadata)
        session.commit()

        yield session


def test_diversity_limits_topic_repetition(test_session):
    """Test that diversity caps topic repetition."""
    # Create scored list with many "startups"
    scored = [(i + 1, 1.0 - i * 0.01, "test") for i in range(20)]

    diversified = apply_diversity(test_session, scored, k=10)

    # Count topics in result
    topics = []
    for content_id, _, _ in diversified:
        metadata = test_session.get(ContentMetadata, content_id)
        if metadata:
            topics.append(metadata.category)

    # Should respect max_topic_repetition setting
    from collections import Counter

    topic_counts = Counter(topics)
    max_count = max(topic_counts.values())

    assert max_count <= settings.max_topic_repetition


def test_diversity_injects_serendipity(test_session):
    """Test that serendipity content is injected."""
    # Create scored list heavily biased toward startups
    scored = [(i + 1, 1.0 - i * 0.01, "test") for i in range(10)]

    diversified = apply_diversity(test_session, scored, k=10)

    # Check for philosophy (serendipity topic) in results
    topics = []
    for content_id, _, explanation in diversified:
        metadata = test_session.get(ContentMetadata, content_id)
        if metadata:
            topics.append(metadata.category)

        # Check if serendipity tag in explanation
        if "serendipity" in explanation:
            assert metadata.category in ["philosophy", "design", "psychology"]

    # Should have at least one serendipity item
    serendipity_count = sum(1 for _, _, exp in diversified if "serendipity" in exp)
    assert serendipity_count >= 1


def test_diversity_maintains_order():
    """Test that diversity preserves relative score ordering where possible."""
    # This is a soft requirement - diversity may re-order for variety
    # But within same topic, higher scores should come first
    pass  # Placeholder for more detailed ordering tests
