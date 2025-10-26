"""
Tests for classification API endpoints.
"""
import pytest
from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


# ========== CLASSIFICATION ENDPOINT TESTS ==========


def test_classify_endpoint_success():
    """Test successful classification via API."""
    response = client.post(
        "/classify/",
        json={
            "text": "Just deployed my first Solidity smart contract on Ethereum mainnet!",
            "title": "My first deployment",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Check response structure
    assert "categories" in data
    assert "universe" in data
    assert "topics" in data
    assert "keywords" in data
    assert "entities" in data
    assert "quality" in data
    assert "metadata" in data

    # Should classify as builder
    assert data["universe"] in ["builder", "bridge"]


def test_classify_endpoint_with_explanation():
    """Test classification with explanation."""
    response = client.post(
        "/classify/?include_explanation=true",
        json={
            "text": "Feeling blessed to have such amazing friends in my life.",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should include explanation
    assert "explanation" in data
    assert isinstance(data["explanation"], str)
    assert len(data["explanation"]) > 0


def test_classify_endpoint_empty_text():
    """Test classification with empty text (should fail validation)."""
    response = client.post(
        "/classify/",
        json={
            "text": "",
        },
    )

    # Should fail validation (min_length=5)
    assert response.status_code == 422


def test_classify_endpoint_short_text():
    """Test classification with short valid text."""
    response = client.post(
        "/classify/",
        json={
            "text": "Hello world",
        },
    )

    assert response.status_code == 200


def test_classify_endpoint_feature_flags():
    """Test disabling classification features."""
    response = client.post(
        "/classify/",
        json={
            "text": "This is a test about machine learning and AI.",
            "enable_zero_shot": False,
            "enable_keywords": True,
            "enable_ner": False,
            "enable_quality": True,
            "enable_rules": True,
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Zero-shot disabled, so may have fewer categories
    # But keywords should still work
    assert "keywords" in data


# ========== BATCH CLASSIFICATION TESTS ==========


def test_batch_classify_endpoint():
    """Test batch classification."""
    response = client.post(
        "/classify/batch",
        json={
            "contents": [
                {"text": "ETH is pumping!"},
                {"text": "Just got engaged!"},
                {"text": "Shipped a new API endpoint."},
            ],
            "batch_size": 2,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert len(data) == 3
    assert all("universe" in item for item in data)


def test_batch_classify_empty():
    """Test batch with empty list."""
    response = client.post(
        "/classify/batch",
        json={
            "contents": [],
        },
    )

    # Should fail validation (min_length=1)
    assert response.status_code == 422


def test_batch_classify_too_many():
    """Test batch with too many items."""
    response = client.post(
        "/classify/batch",
        json={
            "contents": [{"text": f"Test {i}"} for i in range(101)],
        },
    )

    # Should fail validation (max_length=100)
    assert response.status_code == 422


# ========== MODERATION ENDPOINT TESTS ==========


def test_moderate_endpoint_clean():
    """Test moderation with clean content."""
    response = client.post(
        "/classify/moderate",
        json={
            "text": "This is a helpful article about technology trends.",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert "is_safe" in data
    assert "toxicity_score" in data
    assert "recommendation" in data

    # Should be safe
    assert data["is_safe"] == True
    assert data["recommendation"] in ["approve", "approve_with_pii_warning"]


def test_moderate_endpoint_spam():
    """Test moderation with spam content."""
    response = client.post(
        "/classify/moderate",
        json={
            "text": "🎉🎉🎉 WIN FREE MONEY NOW!!! CLICK HERE!!! 💰💰💰",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # May flag as spam
    assert data["spam_score"] > 0.2 or "spam" in data["flags"]


def test_moderate_endpoint_pii():
    """Test moderation with PII."""
    response = client.post(
        "/classify/moderate",
        json={
            "text": "My email is test@example.com and phone is 555-1234",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should detect PII
    assert data["has_pii"] == True
    assert "pii" in data["recommendation"].lower() or data["is_safe"]


# ========== TAXONOMY ENDPOINT TESTS ==========


def test_taxonomy_endpoint():
    """Test taxonomy retrieval."""
    response = client.get("/classify/taxonomy")

    assert response.status_code == 200
    data = response.json()

    assert "version" in data
    assert "categories" in data
    assert "universes" in data
    assert "total_labels" in data
    assert "thresholds" in data

    # Should have multiple categories
    assert data["total_labels"] > 10


def test_taxonomy_universes():
    """Test that taxonomy has correct universes."""
    response = client.get("/classify/taxonomy")

    assert response.status_code == 200
    data = response.json()

    universes = data["universes"]
    assert "human" in universes
    assert "builder" in universes
    assert "bridge" in universes


# ========== HEALTH CHECK TESTS ==========


def test_classify_health_endpoint():
    """Test classification service health."""
    response = client.get("/classify/health")

    assert response.status_code == 200
    data = response.json()

    assert "status" in data

    # Should be healthy if taxonomy loaded
    if data["status"] == "healthy":
        assert "taxonomy_loaded" in data
        assert data["taxonomy_loaded"] == True
        assert data["num_labels"] > 0


# ========== ERROR HANDLING ==========


def test_classify_endpoint_invalid_json():
    """Test with invalid JSON."""
    response = client.post(
        "/classify/",
        data="invalid json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_classify_endpoint_missing_text():
    """Test with missing required field."""
    response = client.post(
        "/classify/",
        json={
            "title": "No text field",
        },
    )

    assert response.status_code == 422


# ========== INTEGRATION TESTS ==========


def test_classify_crypto_post():
    """Integration test: Classify crypto post."""
    response = client.post(
        "/classify/?include_explanation=true",
        json={
            "text": "Arbitrum just launched their new sequencer upgrade. Gas fees down 50%! $ARB holders will benefit.",
            "title": "Arbitrum Update",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should be builder universe
    assert data["universe"] in ["builder", "bridge"]

    # Should extract crypto entities
    entities = data["entities"]
    assert "CHAIN" in entities or "TICKER" in entities

    # Should have crypto category
    category_names = [c["name"] for c in data["categories"]]
    assert any("Crypto" in cat or "Web3" in cat for cat in category_names)

    # Should have good quality
    assert data["quality"]["overall_quality"] > 0.5


def test_classify_relationship_post():
    """Integration test: Classify relationship post."""
    response = client.post(
        "/classify/?include_explanation=true",
        json={
            "text": "After 5 years together, we decided to part ways. It's tough but we both know it's for the best. Grateful for the memories.",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should be human universe
    assert data["universe"] in ["human", "bridge"]

    # Should have relationship category
    category_names = [c["name"] for c in data["categories"]]
    assert any("Relationship" in cat or "Love" in cat or "Emotional" in cat for cat in category_names)


def test_classify_startup_post():
    """Integration test: Classify startup post."""
    response = client.post(
        "/classify/",
        json={
            "text": "Just closed our Series A! $10M led by a16z. Time to scale the team from 5 to 50. Hiring engineers, PMs, and designers.",
            "title": "We raised Series A!",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should be builder universe
    assert data["universe"] in ["builder", "bridge"]

    # Should have startup category
    category_names = [c["name"] for c in data["categories"]]
    assert any("Startup" in cat or "Entrepreneurship" in cat or "Funding" in cat for cat in category_names)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
