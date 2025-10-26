"""
Tests for multimodal classification (images and videos).
"""
import pytest
import numpy as np
from PIL import Image
from src.services.content_id.multimodal import (
    get_clip_model,
    load_image_from_path,
    load_image_from_base64,
    classify_image_clip,
    extract_text_from_image,
    classify_media,
    _aggregate_classifications,
)
from src.services.content_id import classify_multimodal_content


# ========== FIXTURES ==========


@pytest.fixture
def sample_image():
    """Create a simple test image."""
    # Create a 224x224 RGB image with random colors
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(img_array)


@pytest.fixture
def crypto_image_url():
    """Sample crypto-related image URL (placeholder)."""
    # In real tests, use actual image URLs
    return "https://via.placeholder.com/500x300.png?text=ETH+Price+Chart"


# ========== MODEL LOADING TESTS ==========


def test_clip_model_loads():
    """Test that CLIP model loads successfully."""
    model, processor = get_clip_model()

    # May be None if model download fails or not available
    # But shouldn't raise exception
    if model is not None:
        assert processor is not None


# ========== IMAGE LOADING TESTS ==========


def test_load_image_from_pil(sample_image):
    """Test loading from PIL Image."""
    from src.services.content_id.multimodal import load_image

    result = load_image(sample_image)

    assert result is not None
    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"


def test_load_image_from_base64(sample_image):
    """Test loading from base64 string."""
    import io
    import base64

    # Convert sample image to base64
    buffer = io.BytesIO()
    sample_image.save(buffer, format="PNG")
    base64_str = base64.b64encode(buffer.getvalue()).decode()

    # Load it back
    result = load_image_from_base64(base64_str)

    assert result is not None
    assert isinstance(result, Image.Image)


def test_load_image_invalid_source():
    """Test loading from invalid source."""
    from src.services.content_id.multimodal import load_image

    result = load_image("nonexistent_file.jpg")
    assert result is None


# ========== CLIP CLASSIFICATION TESTS ==========


@pytest.mark.skipif(
    get_clip_model()[0] is None,
    reason="CLIP model not available"
)
def test_classify_image_clip(sample_image):
    """Test CLIP image classification."""
    candidate_labels = [
        "Crypto & Web3",
        "Love & Relationships",
        "Design & UI/UX",
        "Food & Dining",
    ]

    results = classify_image_clip(sample_image, candidate_labels, top_k=4)

    assert isinstance(results, list)

    # Should return 4 results if 4 labels provided
    if len(results) > 0:
        assert len(results) <= 4
        assert all("name" in r and "score" in r for r in results)
        assert all(0 <= r["score"] <= 1 for r in results)
        # Should be sorted by score
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.skipif(
    get_clip_model()[0] is None,
    reason="CLIP model not available"
)
def test_classify_image_empty_labels(sample_image):
    """Test CLIP with empty candidate labels."""
    results = classify_image_clip(sample_image, [], top_k=5)
    assert results == []


# ========== OCR TESTS ==========


def test_extract_text_from_image(sample_image):
    """Test OCR text extraction."""
    # Random image won't have recognizable text
    text = extract_text_from_image(sample_image)

    assert isinstance(text, str)
    # May be empty for random noise image


def test_extract_text_ocr_not_available():
    """Test OCR when pytesseract not available."""
    # This should handle gracefully even if pytesseract not installed
    from src.services.content_id.multimodal import get_pytesseract

    pytesseract = get_pytesseract()

    # Should return None or False if not available
    if not pytesseract:
        pytest.skip("pytesseract not available")


# ========== VIDEO PROCESSING TESTS ==========


def test_sample_video_frames_no_library():
    """Test video frame sampling when no library available."""
    from src.services.content_id.multimodal import sample_video_frames, get_cv2, get_imageio

    cv2 = get_cv2()
    imageio = get_imageio()

    if not cv2 and not imageio:
        # Should return empty list gracefully
        frames = sample_video_frames("nonexistent_video.mp4", num_frames=5)
        assert frames == []
    else:
        pytest.skip("Video library available, can't test failure case")


# ========== AGGREGATION TESTS ==========


def test_aggregate_classifications_mean():
    """Test mean aggregation of classifications."""
    results = [
        [
            {"name": "Crypto & Web3", "score": 0.8},
            {"name": "Design", "score": 0.2},
        ],
        [
            {"name": "Crypto & Web3", "score": 0.6},
            {"name": "Design", "score": 0.4},
        ],
    ]

    aggregated = _aggregate_classifications(results, method="mean")

    assert len(aggregated) == 2

    # Find Crypto category
    crypto = next((c for c in aggregated if c["name"] == "Crypto & Web3"), None)
    assert crypto is not None
    assert crypto["score"] == pytest.approx(0.7, abs=0.01)  # (0.8 + 0.6) / 2


def test_aggregate_classifications_max():
    """Test max aggregation."""
    results = [
        [{"name": "Crypto & Web3", "score": 0.8}],
        [{"name": "Crypto & Web3", "score": 0.6}],
    ]

    aggregated = _aggregate_classifications(results, method="max")

    assert len(aggregated) == 1
    assert aggregated[0]["score"] == 0.8


def test_aggregate_classifications_empty():
    """Test aggregation with empty results."""
    aggregated = _aggregate_classifications([], method="mean")
    assert aggregated == []


# ========== HIGH-LEVEL API TESTS ==========


@pytest.mark.skipif(
    get_clip_model()[0] is None,
    reason="CLIP model not available"
)
def test_classify_media_image(sample_image):
    """Test classify_media with image."""
    from src.services.content_id.taxonomy import get_taxonomy_manager

    taxonomy = get_taxonomy_manager()
    labels = taxonomy.get_all_labels()[:10]  # Use first 10 labels

    result = classify_media(
        source=sample_image,
        media_type="image",
        candidate_labels=labels,
        top_k=5,
        extract_text=True,
    )

    assert "categories" in result
    assert "extracted_text" in result
    assert "confidence" in result
    assert "method" in result

    assert result["method"] == "clip"
    assert isinstance(result["categories"], list)
    assert isinstance(result["extracted_text"], str)


def test_classify_media_invalid_type(sample_image):
    """Test classify_media with invalid media type."""
    from src.services.content_id.taxonomy import get_taxonomy_manager

    taxonomy = get_taxonomy_manager()
    labels = taxonomy.get_all_labels()[:5]

    result = classify_media(
        source=sample_image,
        media_type="audio",  # Invalid
        candidate_labels=labels,
        top_k=5,
    )

    assert result["method"] == "none"
    assert result["categories"] == []


# ========== INTEGRATION TESTS ==========


@pytest.mark.skipif(
    get_clip_model()[0] is None,
    reason="CLIP model not available"
)
def test_classify_multimodal_content_image(sample_image):
    """Integration test: classify multimodal content with image."""
    result = classify_multimodal_content(
        media_source=sample_image,
        media_type="image",
        text="This is a test image about crypto trading",
        title="Crypto Chart",
        extract_ocr=True,
    )

    # Check structure
    assert "categories" in result
    assert "universe" in result
    assert "topics" in result
    assert "keywords" in result
    assert "entities" in result
    assert "quality" in result
    assert "metadata" in result

    # Check metadata
    metadata = result["metadata"]
    assert metadata["media_type"] == "image"
    assert "has_text" in metadata
    assert "has_ocr" in metadata
    assert "visual_confidence" in metadata


@pytest.mark.skipif(
    get_clip_model()[0] is None,
    reason="CLIP model not available"
)
def test_classify_multimodal_content_text_only(sample_image):
    """Test multimodal classification with only text, no OCR."""
    result = classify_multimodal_content(
        media_source=sample_image,
        media_type="image",
        text="Just deployed my first smart contract on Ethereum!",
        extract_ocr=False,  # Disable OCR
    )

    assert result["metadata"]["has_text"] == True
    assert result["metadata"]["has_ocr"] == False

    # Should still classify based on text
    assert len(result["categories"]) > 0


def test_classify_multimodal_content_image_only(sample_image):
    """Test multimodal classification with only image, no text."""
    if get_clip_model()[0] is None:
        pytest.skip("CLIP model not available")

    result = classify_multimodal_content(
        media_source=sample_image,
        media_type="image",
        text=None,  # No text
        extract_ocr=True,
    )

    assert result["metadata"]["has_text"] == False

    # Should still return categories from visual classification
    assert "categories" in result


# ========== EDGE CASES ==========


def test_classify_multimodal_invalid_source():
    """Test with invalid image source."""
    result = classify_multimodal_content(
        media_source="nonexistent_file.jpg",
        media_type="image",
    )

    # Should handle gracefully - may return empty or error
    assert "categories" in result


def test_classify_multimodal_no_text_no_ocr(sample_image):
    """Test with image only, OCR disabled."""
    if get_clip_model()[0] is None:
        pytest.skip("CLIP model not available")

    result = classify_multimodal_content(
        media_source=sample_image,
        media_type="image",
        text=None,
        extract_ocr=False,
    )

    # Should rely purely on visual classification
    assert result["metadata"]["has_text"] == False
    assert result["metadata"]["has_ocr"] == False


# ========== PERFORMANCE TESTS ==========


@pytest.mark.skipif(
    get_clip_model()[0] is None,
    reason="CLIP model not available"
)
def test_classify_image_performance(sample_image):
    """Test image classification performance."""
    import time

    start = time.time()

    result = classify_multimodal_content(
        media_source=sample_image,
        media_type="image",
        text="Sample text",
        extract_ocr=False,  # Disable OCR for speed
    )

    elapsed = time.time() - start

    # Should complete reasonably fast (warm start)
    # Allow up to 10 seconds for slower systems
    assert elapsed < 10.0

    assert result["metadata"]["processing_time_ms"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
