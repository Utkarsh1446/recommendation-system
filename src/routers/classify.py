"""
Content classification API endpoints.
"""
from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from src.services.content_id import (
    classify_content,
    classify_multimodal_content,
    batch_classify,
    explain_classification,
    get_taxonomy_manager,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/classify", tags=["classification"])


# ========== SCHEMAS ==========


class ClassifyRequest(BaseModel):
    """Request for content classification."""
    text: str = Field(..., min_length=5, description="Content text to classify")
    title: Optional[str] = Field(None, description="Content title (optional)")
    url: Optional[str] = Field(None, description="Content URL (optional)")
    enable_zero_shot: bool = Field(True, description="Enable zero-shot classification")
    enable_keywords: bool = Field(True, description="Enable keyword extraction")
    enable_ner: bool = Field(True, description="Enable named entity recognition")
    enable_quality: bool = Field(True, description="Enable quality assessment")
    enable_rules: bool = Field(True, description="Enable rule-based adjustments")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Just deployed my first smart contract on Ethereum! The gas fees were surprisingly low with the new L2 rollup.",
                "title": "My first ETH deployment",
                "url": "https://example.com/post/123",
            }
        }


class ClassifyResponse(BaseModel):
    """Response from classification."""
    categories: List[Dict[str, float]]
    universe: str
    universe_confidence: float
    topics: List[str]
    keywords: List[Dict[str, float]]
    entities: Dict[str, List[str]]
    entity_tags: List[str]
    quality: Dict
    metadata: Dict
    explanation: Optional[str] = None


class BatchClassifyRequest(BaseModel):
    """Request for batch classification."""
    contents: List[Dict[str, str]] = Field(
        ...,
        description="List of content dicts with 'text', optional 'title', 'url'",
        min_length=1,
        max_length=100,
    )
    batch_size: int = Field(10, ge=1, le=50, description="Batch processing size")


class ModerateRequest(BaseModel):
    """Request for quick moderation check."""
    text: str = Field(..., min_length=1, description="Content to moderate")


class ModerateResponse(BaseModel):
    """Response from moderation check."""
    is_safe: bool
    toxicity_score: float
    spam_score: float
    nsfw_score: float
    has_pii: bool
    overall_quality: float
    flags: List[str]
    recommendation: str


class TaxonomyResponse(BaseModel):
    """Response for taxonomy structure."""
    version: str
    categories: Dict
    universes: Dict
    total_labels: int
    thresholds: Dict


# ========== ENDPOINTS ==========


@router.post("/", response_model=ClassifyResponse)
async def classify(
    request: ClassifyRequest,
    include_explanation: bool = False,
):
    """
    Classify content into taxonomy categories with quality assessment.

    Returns:
    - Categories with confidence scores
    - Universe assignment (human/builder/bridge)
    - Topics and keywords
    - Named entities
    - Quality and safety signals
    """
    try:
        result = classify_content(
            text=request.text,
            title=request.title,
            url=request.url,
            enable_zero_shot=request.enable_zero_shot,
            enable_keywords=request.enable_keywords,
            enable_ner=request.enable_ner,
            enable_quality=request.enable_quality,
            enable_rules=request.enable_rules,
        )

        # Remove minhash_signature from response (not JSON serializable)
        result.pop("minhash_signature", None)

        # Add explanation if requested
        if include_explanation:
            result["explanation"] = explain_classification(result)

        return result

    except Exception as e:
        logger.error(f"Classification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@router.post("/batch", response_model=List[ClassifyResponse])
async def classify_batch(request: BatchClassifyRequest):
    """
    Classify multiple contents in batch.

    Useful for bulk processing. Processes in batches to manage memory.
    """
    try:
        results = batch_classify(
            contents=request.contents,
            batch_size=request.batch_size,
        )

        # Remove minhash signatures
        for result in results:
            result.pop("minhash_signature", None)

        return results

    except Exception as e:
        logger.error(f"Batch classification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch classification failed: {str(e)}")


@router.post("/moderate", response_model=ModerateResponse)
async def moderate(request: ModerateRequest):
    """
    Quick moderation check for content safety.

    Returns simplified safety assessment without full classification.
    Useful for real-time moderation.
    """
    try:
        result = classify_content(
            text=request.text,
            enable_zero_shot=False,  # Skip for speed
            enable_keywords=False,
            enable_ner=False,
            enable_quality=True,
            enable_rules=False,
        )

        quality = result["quality"]

        # Determine if content is safe
        flags = quality.get("flags", [])
        toxicity = quality.get("toxicity_score", 0.0)
        spam_data = quality.get("spam", {})
        nsfw_data = quality.get("nsfw", {})
        pii_data = quality.get("pii", {})

        is_safe = (
            toxicity < 0.7
            and not spam_data.get("is_spam", False)
            and not nsfw_data.get("is_nsfw", False)
            and quality.get("overall_quality", 0) > 0.3
        )

        # Recommendation
        if not is_safe:
            if "toxic" in flags:
                recommendation = "reject_toxic"
            elif "spam" in flags:
                recommendation = "reject_spam"
            elif "nsfw" in flags:
                recommendation = "flag_nsfw"
            else:
                recommendation = "review_required"
        else:
            if pii_data.get("has_pii", False):
                recommendation = "approve_with_pii_warning"
            else:
                recommendation = "approve"

        return ModerateResponse(
            is_safe=is_safe,
            toxicity_score=toxicity,
            spam_score=spam_data.get("spam_score", 0.0),
            nsfw_score=nsfw_data.get("nsfw_score", 0.0),
            has_pii=pii_data.get("has_pii", False),
            overall_quality=quality.get("overall_quality", 0.0),
            flags=flags,
            recommendation=recommendation,
        )

    except Exception as e:
        logger.error(f"Moderation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Moderation failed: {str(e)}")


@router.get("/taxonomy", response_model=TaxonomyResponse)
async def get_taxonomy():
    """
    Get taxonomy structure and configuration.

    Returns:
    - Available categories and hierarchies
    - Universe definitions
    - Configuration thresholds
    """
    try:
        taxonomy = get_taxonomy_manager()

        return TaxonomyResponse(
            version=taxonomy.taxonomy.get("version", "unknown"),
            categories=taxonomy.categories,
            universes=taxonomy.universes,
            total_labels=len(taxonomy.flattened_labels),
            thresholds=taxonomy.thresholds,
        )

    except Exception as e:
        logger.error(f"Failed to retrieve taxonomy: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve taxonomy: {str(e)}")


@router.post("/image", response_model=ClassifyResponse)
async def classify_image(
    image_source: str = Field(..., description="Image URL, file path, or base64 string"),
    text: Optional[str] = Field(None, description="Accompanying text/caption"),
    title: Optional[str] = Field(None, description="Image title"),
    extract_ocr: bool = Field(True, description="Extract text from image via OCR"),
    include_explanation: bool = False,
):
    """
    Classify image using CLIP visual classification + optional OCR.

    Supports:
    - Image URLs (http://, https://)
    - File paths (/path/to/image.jpg)
    - Base64 strings (data:image/png;base64,... or raw base64)

    Returns categories, OCR text, quality signals.
    """
    try:
        result = classify_multimodal_content(
            media_source=image_source,
            media_type="image",
            text=text,
            title=title,
            extract_ocr=extract_ocr,
        )

        # Remove minhash_signature
        result.pop("minhash_signature", None)

        # Add explanation if requested
        if include_explanation:
            result["explanation"] = explain_classification(result)

        return result

    except Exception as e:
        logger.error(f"Image classification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Image classification failed: {str(e)}")


@router.post("/video", response_model=ClassifyResponse)
async def classify_video(
    video_source: str = Field(..., description="Video URL or file path"),
    text: Optional[str] = Field(None, description="Accompanying text/description"),
    title: Optional[str] = Field(None, description="Video title"),
    extract_ocr: bool = Field(True, description="Extract text from video frames via OCR"),
    include_explanation: bool = False,
):
    """
    Classify video by sampling frames and aggregating predictions.

    Samples 5 frames uniformly distributed across the video.
    Applies CLIP classification to each frame and aggregates results.
    Optionally extracts text via OCR from frames.

    Returns merged categories, OCR text, quality signals.
    """
    try:
        result = classify_multimodal_content(
            media_source=video_source,
            media_type="video",
            text=text,
            title=title,
            extract_ocr=extract_ocr,
        )

        # Remove minhash_signature
        result.pop("minhash_signature", None)

        # Add explanation if requested
        if include_explanation:
            result["explanation"] = explain_classification(result)

        return result

    except Exception as e:
        logger.error(f"Video classification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Video classification failed: {str(e)}")


@router.get("/health")
async def health():
    """Health check for classification service."""
    try:
        # Quick test
        taxonomy = get_taxonomy_manager()
        num_labels = len(taxonomy.get_all_labels())

        # Check if CLIP is available
        try:
            from src.services.content_id.multimodal import get_clip_model
            model, processor = get_clip_model()
            clip_available = model is not None
        except Exception:
            clip_available = False

        return {
            "status": "healthy",
            "taxonomy_loaded": True,
            "num_labels": num_labels,
            "clip_available": clip_available,
        }

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
        }
