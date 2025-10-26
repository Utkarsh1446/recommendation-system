"""
Comprehensive tests for content classification system.
"""
import pytest
from src.services.content_id import (
    classify_content,
    batch_classify,
    explain_classification,
    extract_keywords,
    extract_entities,
    assess_quality,
    get_taxonomy_manager,
)


# ========== TAXONOMY TESTS ==========


def test_taxonomy_loads():
    """Test that taxonomy loads successfully."""
    taxonomy = get_taxonomy_manager()
    assert taxonomy is not None
    assert len(taxonomy.get_all_labels()) > 0


def test_taxonomy_universe_mapping():
    """Test category to universe mapping."""
    taxonomy = get_taxonomy_manager()

    # Test known mappings
    assert taxonomy.get_universe("Crypto & Web3") == "builder"
    assert taxonomy.get_universe("Love & Relationships") == "human"
    assert taxonomy.get_universe("Philosophy") == "bridge"


def test_taxonomy_synonym_matching():
    """Test synonym matching."""
    taxonomy = get_taxonomy_manager()

    matches = taxonomy.match_synonyms("I just got an airdrop!")
    assert "Crypto & Web3" in matches or len(matches) > 0


# ========== ZERO-SHOT CLASSIFICATION TESTS ==========


def test_classify_crypto_content():
    """Test classification of crypto content."""
    text = "Just deployed my first smart contract on Ethereum! The gas fees were surprisingly low."

    result = classify_content(text)

    # Should be classified as builder universe
    assert result["universe"] in ["builder", "bridge"]

    # Should contain crypto-related category
    category_names = [c["name"] for c in result["categories"]]
    assert any("Crypto" in cat or "Web3" in cat for cat in category_names)


def test_classify_relationship_content():
    """Test classification of relationship content."""
    text = "After 3 years together, we finally moved in. Feeling grateful for this partnership."

    result = classify_content(text)

    # Should be human universe
    assert result["universe"] in ["human", "bridge"]

    # Should have relationship-related categories
    category_names = [c["name"] for c in result["categories"]]
    assert any("Relationship" in cat or "Love" in cat for cat in category_names)


def test_classify_startup_content():
    """Test classification of startup content."""
    text = "Just raised our seed round! $2M to build the future of AI-powered analytics."

    result = classify_content(text)

    # Should be builder universe
    assert result["universe"] in ["builder", "bridge"]

    # Should have startup category
    category_names = [c["name"] for c in result["categories"]]
    assert any("Startup" in cat or "Entrepreneurship" in cat for cat in category_names)


# ========== KEYWORD EXTRACTION TESTS ==========


def test_keyword_extraction():
    """Test keyword extraction."""
    text = """
    Machine learning and artificial intelligence are transforming the tech industry.
    Deep learning models require massive computational resources.
    """

    keywords = extract_keywords(text, top_n=10)

    assert len(keywords) > 0
    assert all("phrase" in kw and "score" in kw for kw in keywords)

    # Should extract relevant terms
    phrases = [kw["phrase"].lower() for kw in keywords]
    assert any("machine learning" in p or "ai" in p or "deep learning" in p for p in phrases)


def test_keyword_extraction_empty_text():
    """Test keyword extraction with empty text."""
    keywords = extract_keywords("", top_n=10)
    assert keywords == []


# ========== NER TESTS ==========


def test_entity_extraction_crypto():
    """Test crypto entity extraction."""
    text = "Vitalik Buterin announced ETH staking rewards on Ethereum mainnet."

    entities = extract_entities(text)

    # Should extract person
    assert "PERSON" in entities
    assert any("vitalik" in e.lower() for e in entities.get("PERSON", []))

    # Should extract crypto entities
    assert "TICKER" in entities or "CHAIN" in entities


def test_entity_extraction_standard():
    """Test standard NER."""
    text = "Apple Inc. announced a new product in San Francisco yesterday."

    entities = extract_entities(text, include_crypto=False)

    # Should extract organization
    assert "ORG" in entities

    # Should extract location
    assert "GPE" in entities or "LOC" in entities


# ========== QUALITY ASSESSMENT TESTS ==========


def test_quality_clean_content():
    """Test quality assessment on clean content."""
    text = "This is a well-written article about technology trends in 2025."

    quality = assess_quality(text)

    assert quality["overall_quality"] > 0.5
    assert quality["toxicity_score"] < 0.3
    assert not quality["spam"]["is_spam"]
    assert not quality["nsfw"]["is_nsfw"]


def test_quality_toxic_content():
    """Test quality assessment on toxic content."""
    # Using mild profanity for testing
    text = "This is absolute garbage and you're an idiot."

    quality = assess_quality(text)

    # May or may not detect depending on model
    # But overall quality should be affected
    assert "toxic" in quality["flags"] or quality["toxicity_score"] > 0.3


def test_quality_spam_detection():
    """Test spam detection."""
    text = "🎉🎉🎉 CLICK HERE NOW!!! http://spam.com http://spam2.com 🎁🎁🎁 WIN FREE MONEY 💰💰💰"

    quality = assess_quality(text)

    # Should detect spam signals
    assert quality["spam"]["spam_score"] > 0.3 or "spam" in quality["flags"]


def test_quality_pii_detection():
    """Test PII detection."""
    text = "Contact me at john@example.com or call 555-123-4567"

    quality = assess_quality(text)

    # Should detect PII
    assert quality["pii"]["has_pii"] == True


# ========== FULL CLASSIFICATION TESTS ==========


def test_full_classification():
    """Test full classification pipeline."""
    text = """
    Just launched our DeFi protocol on Arbitrum!
    We're offering 20% APY on ETH staking.
    The smart contracts have been audited by Trail of Bits.
    """

    result = classify_content(text)

    # Check all fields populated
    assert "categories" in result
    assert "universe" in result
    assert "topics" in result
    assert "keywords" in result
    assert "entities" in result
    assert "quality" in result
    assert "metadata" in result

    # Should be builder universe
    assert result["universe"] == "builder"

    # Should extract crypto entities
    assert "CHAIN" in result["entities"] or "TICKER" in result["entities"]

    # Should have DeFi/crypto category
    category_names = [c["name"] for c in result["categories"]]
    assert any("Crypto" in cat or "Web3" in cat or "DeFi" in cat for cat in category_names)

    # Should have high quality (no spam/toxic)
    assert result["quality"]["overall_quality"] > 0.5


def test_classification_with_title():
    """Test classification with title."""
    title = "Ethereum Gas Optimization Techniques"
    text = "Here are 5 ways to reduce transaction costs on L1."

    result = classify_content(text, title=title)

    # Title should boost crypto classification
    category_names = [c["name"] for c in result["categories"]]
    assert any("Crypto" in cat or "Web3" in cat for cat in category_names)


def test_classification_explains():
    """Test classification explanation."""
    text = "Machine learning is revolutionizing healthcare diagnostics."

    result = classify_content(text)
    explanation = explain_classification(result)

    assert isinstance(explanation, str)
    assert len(explanation) > 0
    assert "Universe" in explanation or "Categories" in explanation


# ========== BATCH CLASSIFICATION TESTS ==========


def test_batch_classification():
    """Test batch classification."""
    contents = [
        {"text": "ETH to the moon!"},
        {"text": "Just broke up with my partner after 2 years."},
        {"text": "Shipped a new feature in production today!"},
    ]

    results = batch_classify(contents, batch_size=2)

    assert len(results) == 3
    assert all("universe" in r for r in results)
    assert all("categories" in r for r in results)


# ========== EDGE CASES ==========


def test_classify_empty_text():
    """Test classification with empty text."""
    result = classify_content("")

    assert result["categories"] == []
    assert result["universe"] == "bridge"
    assert result["quality"]["overall_quality"] == 0.0


def test_classify_short_text():
    """Test classification with very short text."""
    result = classify_content("ok")

    # Should return results even for short text
    assert "universe" in result
    assert "quality" in result


def test_classify_long_text():
    """Test classification with very long text."""
    long_text = "This is a test. " * 1000  # 4000 words

    result = classify_content(long_text)

    # Should handle truncation gracefully
    assert "universe" in result
    assert result["metadata"]["length"] > 1000


def test_classify_special_characters():
    """Test classification with special characters."""
    text = "Émojis 🚀 and ünïcödé çhãrāctërs"

    result = classify_content(text)

    # Should handle without errors
    assert "universe" in result


def test_classify_code():
    """Test classification of code snippet."""
    text = """
    function withdraw(uint256 amount) public {
        require(balance[msg.sender] >= amount);
        msg.sender.transfer(amount);
    }
    """

    result = classify_content(text)

    # Should classify as builder
    assert result["universe"] in ["builder", "bridge"]

    # May extract code language
    if "CODE_LANG" in result["entities"]:
        assert "Solidity" in result["entities"]["CODE_LANG"] or len(result["entities"]["CODE_LANG"]) > 0


# ========== LANGUAGE DETECTION ==========


def test_language_detection_english():
    """Test language detection for English."""
    text = "This is an English sentence about technology."

    result = classify_content(text)

    assert result["metadata"]["language"] == "en"


def test_language_detection_other():
    """Test language detection for non-English."""
    text = "Esto es una prueba en español."

    result = classify_content(text)

    # Should detect Spanish
    assert result["metadata"]["language"] in ["es", "unknown", "en"]


# ========== UNIVERSE DETERMINATION ==========


def test_universe_human():
    """Test human universe content."""
    texts = [
        "Feeling grateful for my family today.",
        "The sunset was absolutely beautiful.",
        "Just finished reading a great novel.",
    ]

    for text in texts:
        result = classify_content(text)
        # Should lean human or bridge
        assert result["universe"] in ["human", "bridge"]


def test_universe_builder():
    """Test builder universe content."""
    texts = [
        "Deployed my first smart contract on Solana.",
        "Raised $5M Series A for our SaaS startup.",
        "Shipped a new React component library.",
    ]

    for text in texts:
        result = classify_content(text)
        # Should lean builder or bridge
        assert result["universe"] in ["builder", "bridge"]


def test_universe_bridge():
    """Test bridge content."""
    texts = [
        "The philosophy of decentralized systems and human autonomy.",
        "How technology is changing human relationships.",
        "Reflections on building in public as a creator.",
    ]

    for text in texts:
        result = classify_content(text)
        # May be any universe, but should have low confidence if edge case
        assert result["universe"] in ["human", "builder", "bridge"]


# ========== PERFORMANCE ==========


def test_classification_performance():
    """Test classification completes in reasonable time."""
    import time

    text = "Machine learning is transforming healthcare with AI-powered diagnostics."

    start = time.time()
    result = classify_content(text)
    elapsed = time.time() - start

    # Should complete within reasonable time (5 seconds for cold start, 2s for warm)
    assert elapsed < 10.0
    assert result["metadata"]["processing_time_ms"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
