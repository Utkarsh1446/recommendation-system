"""
Multimodal content classification for images and videos.
Uses CLIP for visual classification and pytesseract for OCR.
"""
from typing import List, Dict, Optional, Tuple, Union
import io
import base64
import tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Lazy imports for optional dependencies
_cv2 = None
_imageio = None
_pytesseract = None


def get_cv2():
    """Lazy load OpenCV."""
    global _cv2
    if _cv2 is None:
        try:
            import cv2
            _cv2 = cv2
        except ImportError:
            logger.warning("opencv-python not available. Video support disabled.")
            _cv2 = False
    return _cv2 if _cv2 else None


def get_imageio():
    """Lazy load imageio."""
    global _imageio
    if _imageio is None:
        try:
            import imageio.v3 as iio
            _imageio = iio
        except ImportError:
            logger.warning("imageio not available. Alternative video support disabled.")
            _imageio = False
    return _imageio if _imageio else None


def get_pytesseract():
    """Lazy load pytesseract."""
    global _pytesseract
    if _pytesseract is None:
        try:
            import pytesseract
            _pytesseract = pytesseract
        except ImportError:
            logger.warning("pytesseract not available. OCR disabled.")
            _pytesseract = False
    return _pytesseract if _pytesseract else None


# CLIP model configuration
CLIP_MODEL = "openai/clip-vit-base-patch32"


@lru_cache(maxsize=1)
def get_clip_model() -> Tuple[CLIPModel, CLIPProcessor]:
    """Load and cache CLIP model and processor."""
    logger.info(f"Loading CLIP model: {CLIP_MODEL}")

    try:
        model = CLIPModel.from_pretrained(CLIP_MODEL)
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL)

        # Move to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        logger.info(f"CLIP model loaded on {device}")
        return model, processor

    except Exception as e:
        logger.error(f"Failed to load CLIP model: {e}")
        return None, None


# ========== IMAGE LOADING ==========


def load_image_from_path(image_path: str) -> Optional[Image.Image]:
    """Load image from file path."""
    try:
        image = Image.open(image_path)
        return image.convert("RGB")
    except Exception as e:
        logger.error(f"Failed to load image from path: {e}")
        return None


def load_image_from_url(image_url: str) -> Optional[Image.Image]:
    """Load image from URL."""
    try:
        import httpx

        response = httpx.get(image_url, timeout=10.0)
        response.raise_for_status()

        image = Image.open(io.BytesIO(response.content))
        return image.convert("RGB")

    except Exception as e:
        logger.error(f"Failed to load image from URL: {e}")
        return None


def load_image_from_base64(base64_str: str) -> Optional[Image.Image]:
    """Load image from base64 string."""
    try:
        # Remove data URI prefix if present
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]

        image_bytes = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_bytes))
        return image.convert("RGB")

    except Exception as e:
        logger.error(f"Failed to load image from base64: {e}")
        return None


def load_image(source: Union[str, Image.Image]) -> Optional[Image.Image]:
    """
    Load image from various sources.

    Args:
        source: File path, URL, base64 string, or PIL Image

    Returns:
        PIL Image or None
    """
    if isinstance(source, Image.Image):
        return source.convert("RGB")

    if not isinstance(source, str):
        logger.error("Invalid image source type")
        return None

    # Detect source type
    if source.startswith("http://") or source.startswith("https://"):
        return load_image_from_url(source)
    elif source.startswith("data:image") or len(source) > 500:  # Likely base64
        return load_image_from_base64(source)
    else:
        return load_image_from_path(source)


# ========== IMAGE CLASSIFICATION ==========


def classify_image_clip(
    image: Image.Image,
    candidate_labels: List[str],
    top_k: int = 5,
) -> List[Dict[str, float]]:
    """
    Classify image using CLIP zero-shot.

    Args:
        image: PIL Image
        candidate_labels: List of category labels
        top_k: Number of top categories to return

    Returns:
        List of {"name": str, "score": float}
    """
    model, processor = get_clip_model()

    if model is None or processor is None:
        logger.error("CLIP model not available")
        return []

    if not candidate_labels:
        logger.warning("No candidate labels for image classification")
        return []

    try:
        # Prepare text prompts
        text_prompts = [f"a photo about {label}" for label in candidate_labels]

        # Process inputs
        inputs = processor(
            text=text_prompts,
            images=image,
            return_tensors="pt",
            padding=True,
        )

        # Move to same device as model
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)[0]

        # Format results
        scores = probs.cpu().numpy()
        results = [
            {"name": label, "score": float(score)}
            for label, score in zip(candidate_labels, scores)
        ]

        # Sort by score
        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_k]

    except Exception as e:
        logger.error(f"CLIP classification failed: {e}")
        return []


# ========== OCR TEXT EXTRACTION ==========


def extract_text_from_image(image: Image.Image) -> str:
    """
    Extract text from image using OCR.

    Args:
        image: PIL Image

    Returns:
        Extracted text string
    """
    pytesseract = get_pytesseract()

    if not pytesseract:
        logger.warning("pytesseract not available, OCR disabled")
        return ""

    try:
        text = pytesseract.image_to_string(image)
        return text.strip()

    except Exception as e:
        logger.error(f"OCR failed: {e}")
        return ""


# ========== VIDEO PROCESSING ==========


def sample_video_frames(
    video_source: Union[str, Path],
    num_frames: int = 5,
    method: str = "uniform",
) -> List[Image.Image]:
    """
    Sample frames from video.

    Args:
        video_source: Video file path or URL
        num_frames: Number of frames to sample
        method: "uniform" or "keyframes"

    Returns:
        List of PIL Images
    """
    cv2 = get_cv2()
    imageio = get_imageio()

    if not cv2 and not imageio:
        logger.error("No video processing library available")
        return []

    frames = []

    try:
        # Try OpenCV first
        if cv2:
            frames = _sample_frames_cv2(video_source, num_frames, method)

        # Fallback to imageio
        if not frames and imageio:
            frames = _sample_frames_imageio(video_source, num_frames)

        return frames

    except Exception as e:
        logger.error(f"Video frame sampling failed: {e}")
        return []


def _sample_frames_cv2(
    video_path: Union[str, Path],
    num_frames: int,
    method: str,
) -> List[Image.Image]:
    """Sample frames using OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        logger.error("Failed to open video")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames == 0:
        logger.error("Video has no frames")
        cap.release()
        return []

    # Calculate frame indices to sample
    if method == "uniform":
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    else:
        # Simple keyframe heuristic: sample at regular intervals
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()

        if ret:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            frames.append(pil_image)

    cap.release()

    logger.info(f"Sampled {len(frames)} frames from video")
    return frames


def _sample_frames_imageio(
    video_path: Union[str, Path],
    num_frames: int,
) -> List[Image.Image]:
    """Sample frames using imageio."""
    import imageio.v3 as iio

    try:
        # Read video metadata
        properties = iio.improps(video_path)
        total_frames = properties.get("n_images", 0)

        if total_frames == 0:
            # Try reading all frames (fallback)
            video_frames = list(iio.imiter(video_path))
            total_frames = len(video_frames)
        else:
            video_frames = None

        if total_frames == 0:
            logger.error("Video has no frames")
            return []

        # Calculate frame indices
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []

        if video_frames:
            # Use pre-loaded frames
            for idx in indices:
                frame = video_frames[idx]
                pil_image = Image.fromarray(frame)
                frames.append(pil_image.convert("RGB"))
        else:
            # Read specific frames
            for idx in indices:
                frame = iio.imread(video_path, index=idx)
                pil_image = Image.fromarray(frame)
                frames.append(pil_image.convert("RGB"))

        logger.info(f"Sampled {len(frames)} frames from video")
        return frames

    except Exception as e:
        logger.error(f"imageio frame sampling failed: {e}")
        return []


def classify_video(
    video_source: Union[str, Path],
    candidate_labels: List[str],
    num_frames: int = 5,
    top_k: int = 5,
    aggregation: str = "mean",
) -> Tuple[List[Dict[str, float]], List[str]]:
    """
    Classify video by sampling frames and aggregating predictions.

    Args:
        video_source: Video file path or URL
        candidate_labels: List of category labels
        num_frames: Number of frames to sample
        top_k: Number of top categories to return
        aggregation: "mean", "max", or "vote"

    Returns:
        (categories, extracted_texts)
        - categories: List of {"name": str, "score": float}
        - extracted_texts: List of OCR text from frames
    """
    # Sample frames
    frames = sample_video_frames(video_source, num_frames=num_frames)

    if not frames:
        logger.error("No frames sampled from video")
        return [], []

    # Classify each frame
    frame_results = []
    extracted_texts = []

    for i, frame in enumerate(frames):
        # Image classification
        result = classify_image_clip(frame, candidate_labels, top_k=len(candidate_labels))
        frame_results.append(result)

        # OCR text extraction
        text = extract_text_from_image(frame)
        if text:
            extracted_texts.append(text)

        logger.debug(f"Frame {i+1}/{len(frames)}: {len(result)} categories, {len(text)} chars OCR")

    # Aggregate results
    if not frame_results:
        return [], extracted_texts

    aggregated = _aggregate_classifications(frame_results, aggregation)
    aggregated.sort(key=lambda x: x["score"], reverse=True)

    return aggregated[:top_k], extracted_texts


def _aggregate_classifications(
    results: List[List[Dict[str, float]]],
    method: str = "mean",
) -> List[Dict[str, float]]:
    """
    Aggregate multiple classification results.

    Args:
        results: List of classification results
        method: "mean", "max", or "vote"

    Returns:
        Aggregated classification list
    """
    if not results:
        return []

    # Collect all scores by label
    label_scores = {}

    for result in results:
        for item in result:
            label = item["name"]
            score = item["score"]

            if label not in label_scores:
                label_scores[label] = []

            label_scores[label].append(score)

    # Aggregate
    aggregated = []

    for label, scores in label_scores.items():
        if method == "mean":
            agg_score = np.mean(scores)
        elif method == "max":
            agg_score = np.max(scores)
        elif method == "vote":
            # Count frames where score > 0.3
            agg_score = sum(1 for s in scores if s > 0.3) / len(scores)
        else:
            agg_score = np.mean(scores)

        aggregated.append({"name": label, "score": float(agg_score)})

    return aggregated


# ========== HIGH-LEVEL API ==========


def classify_media(
    source: Union[str, Path, Image.Image],
    media_type: str,
    candidate_labels: List[str],
    top_k: int = 5,
    extract_text: bool = True,
) -> Dict[str, any]:
    """
    Classify image or video with optional OCR.

    Args:
        source: Image/video source (path, URL, base64, PIL Image)
        media_type: "image" or "video"
        candidate_labels: List of category labels
        top_k: Number of top categories
        extract_text: Whether to run OCR

    Returns:
        {
            "categories": List[Dict],
            "extracted_text": str,
            "confidence": float,
            "method": str
        }
    """
    if media_type == "image":
        # Load image
        image = load_image(source)

        if image is None:
            logger.error("Failed to load image")
            return {
                "categories": [],
                "extracted_text": "",
                "confidence": 0.0,
                "method": "none",
            }

        # Classify
        categories = classify_image_clip(image, candidate_labels, top_k=top_k)

        # OCR
        extracted_text = ""
        if extract_text:
            extracted_text = extract_text_from_image(image)

        # Calculate average confidence
        confidence = np.mean([c["score"] for c in categories]) if categories else 0.0

        return {
            "categories": categories,
            "extracted_text": extracted_text,
            "confidence": float(confidence),
            "method": "clip",
        }

    elif media_type == "video":
        # Classify video
        categories, extracted_texts = classify_video(
            source,
            candidate_labels,
            num_frames=5,
            top_k=top_k,
            aggregation="mean",
        )

        # Combine OCR texts
        extracted_text = "\n".join(extracted_texts) if extract_text else ""

        # Calculate confidence
        confidence = np.mean([c["score"] for c in categories]) if categories else 0.0

        return {
            "categories": categories,
            "extracted_text": extracted_text,
            "confidence": float(confidence),
            "method": "clip_video",
        }

    else:
        logger.error(f"Unsupported media type: {media_type}")
        return {
            "categories": [],
            "extracted_text": "",
            "confidence": 0.0,
            "method": "none",
        }
