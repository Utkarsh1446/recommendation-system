"""
Test FastAPI endpoints integration.
"""
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, create_engine, SQLModel
from src.app import app
from src.db import get_session
from src.utils.enums import Archetype


@pytest.fixture
def test_client():
    """Create a test client with in-memory database."""
    # Create in-memory database for testing
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)

    def get_test_session():
        with Session(engine) as session:
            yield session

    # Override the dependency
    app.dependency_overrides[get_session] = get_test_session

    client = TestClient(app)
    yield client

    # Clean up
    app.dependency_overrides.clear()


def test_health_check(test_client):
    """Test health endpoint."""
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_user(test_client):
    """Test user creation endpoint."""
    response = test_client.post(
        "/users",
        json={"archetype_hint": "web3_native"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "user_id" in data
    assert data["archetype"] == "web3_native"


def test_ingest_content(test_client):
    """Test content ingestion endpoint."""
    content_data = [
        {
            "text": "Rise and grind! Here are 5 habits of successful founders.",
            "media_type": "text",
            "author_id": "builder123",
            "topic": "startups",
            "raw_meta": {},
        }
    ]

    response = test_client.post("/ingest", json=content_data)
    assert response.status_code == 200
    data = response.json()
    assert data["ingested"] == 1
    assert data["total"] == 1


def test_interact_flow(test_client):
    """Test interaction recording."""
    # First create user
    user_response = test_client.post("/users", json={"archetype_hint": "smart_curious"})
    user_id = user_response.json()["user_id"]

    # Ingest content
    content_data = [
        {
            "text": "Late night thoughts on building in public...",
            "media_type": "text",
            "author_id": "builder456",
            "topic": "reflection",
        }
    ]
    ingest_response = test_client.post("/ingest", json=content_data)
    assert ingest_response.status_code == 200

    # Record interaction (content_id=1 from first ingest)
    interaction_data = {
        "user_id": user_id,
        "content_id": 1,
        "type": "save",
        "dwell_ms": 5000,
    }

    response = test_client.post("/interact", json=interaction_data)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "recorded"
    assert "interaction_id" in data


def test_recommend_flow(test_client):
    """Test full flow: ingest → interact → recommend."""
    # Create user
    user_response = test_client.post("/users", json={"archetype_hint": "bridge"})
    user_id = user_response.json()["user_id"]

    # Ingest multiple contents
    contents = [
        {"text": f"Test content {i} about startups and building.", "media_type": "text", "author_id": f"author{i}"}
        for i in range(10)
    ]
    test_client.post("/ingest", json=contents)

    # Interact with some content
    for content_id in [1, 2, 3]:
        test_client.post(
            "/interact",
            json={
                "user_id": user_id,
                "content_id": content_id,
                "type": "like",
                "dwell_ms": 3000,
            },
        )

    # Get recommendations
    response = test_client.get(f"/recommend?user_id={user_id}&k=5")
    assert response.status_code == 200

    data = response.json()
    assert data["user_id"] == user_id
    assert "items" in data
    assert len(data["items"]) > 0

    # Check structure of recommendation items
    item = data["items"][0]
    assert "content" in item
    assert "score" in item
    assert "why" in item

    # Check user emotional state is returned
    assert "user_valence" in data
    assert "user_energy" in data


def test_recommend_with_explanations(test_client):
    """Test that recommendations include explanations."""
    # Create user and content
    user_response = test_client.post("/users", json={})
    user_id = user_response.json()["user_id"]

    contents = [
        {
            "text": "Morning motivation: 10 tips for productive founders",
            "media_type": "text",
            "author_id": "motivator",
            "topic": "productivity",
        }
    ]
    test_client.post("/ingest", json=contents)

    # Interact
    test_client.post(
        "/interact",
        json={"user_id": user_id, "content_id": 1, "type": "save"},
    )

    # Get recommendations
    response = test_client.get(f"/recommend?user_id={user_id}&k=3")
    data = response.json()

    # Each item should have explanation
    for item in data["items"]:
        assert isinstance(item["why"], str)
        assert len(item["why"]) > 0
