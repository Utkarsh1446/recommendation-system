"""
Classification fusion orchestrator.
Combines all content_id signals into final classification result.

Main entry point: classify_content()
"""
from typing import Dict, List, Optional
from src.services.content_id.taxonomy import get_taxonomy_manager
from src.services.content_id.zero_shot import classify_text
from src.services.content_id.keywords import extract_keywords, extract_topics_from_keywords
from src.services.content_id.ner import extract_entities, entities_to_tags
from src.services.content_id.quality import assess_quality, generate_minhash_signature
from src.services.content_id.rules import apply_all_rules
from src.services.content_id.multimodal import classify_media
from src.utils.logging import get_logger
import time

logger = get_logger(__name__)


def classify_content(
    text: str,
    title: Optional[str] = None,
    url: Optional[str] = None,
    enable_zero_shot: bool = True,
    enable_keywords: bool = True,
    enable_ner: bool = True,
    enable_quality: bool = True,
    enable_rules: bool = True,
) -> Dict[str, any]:
    """
    Full content classification pipeline.

    Args:
        text: Content text (required)
        title: Content title (optional, prepended to text)
        url: Content URL (optional, used for domain heuristics)
        enable_*: Feature flags to disable specific components

    Returns:
        {
            "categories": List[{"name": str, "score": float}],
            "universe": str,  # "human" | "builder" | "bridge"
            "universe_confidence": float,
            "topics": List[str],  # Top topic keywords
            "keywords": List[{"phrase": str, "score": float}],
            "entities": Dict[str, List[str]],  # {"PERSON": [...], "CHAIN": [...]}
            "entity_tags": List[str],  # ["CHAIN:Ethereum", ...]
            "quality": {
                "overall_quality": float,
                "toxicity_score": float,
                "spam": {...},
                "readability": {...},
                "nsfw": {...},
                "pii": {...},
                "flags": List[str]
            },
            "minhash_signature": object,  # For deduplication
            "metadata": {
                "language": str,
                "length": int,
                "processing_time_ms": float,
                "applied_rules": List[str],
                "applied_penalties": List[str]
            }
        }
    """
    start_time = time.time()

    # Validate input
    if not text or len(text.strip()) < 5:
        logger.warning("Empty or too short text for classification")
        return _empty_result()

    # Combine title + text
    full_text = text
    if title:
        full_text = f"{title}\n\n{text}"

    taxonomy = get_taxonomy_manager()

    # Initialize results
    categories = []
    universe = "bridge"
    universe_confidence = 0.0
    topics = []
    keywords = []
    entities = {}
    entity_tags = []
    quality = {}
    minhash_signature = None
    applied_rules = []
    applied_penalties = []

    # ========== 1. ZERO-SHOT CLASSIFICATION ==========
    if enable_zero_shot:
        try:
            categories = classify_text(
                full_text,
                candidate_labels=None,  # Uses taxonomy labels
                top_k=10,
                multi_label=True,
            )
            logger.debug(f"Zero-shot found {len(categories)} categories")
        except Exception as e:
            logger.error(f"Zero-shot classification failed: {e}")

    # ========== 2. KEYWORD EXTRACTION ==========
    if enable_keywords:
        try:
            keywords = extract_keywords(
                full_text,
                top_n=15,
                method="keybert",  # Falls back to RAKE
            )

            topics = extract_topics_from_keywords(keywords)
            logger.debug(f"Extracted {len(keywords)} keywords, {len(topics)} topics")
        except Exception as e:
            logger.error(f"Keyword extraction failed: {e}")

    # ========== 3. NAMED ENTITY RECOGNITION ==========
    if enable_ner:
        try:
            entities = extract_entities(
                full_text,
                include_crypto=True,
            )

            entity_tags = entities_to_tags(entities)
            logger.debug(f"Extracted {len(entity_tags)} entity tags")
        except Exception as e:
            logger.error(f"NER failed: {e}")

    # ========== 4. QUALITY ASSESSMENT ==========
    if enable_quality:
        try:
            quality = assess_quality(full_text)
            logger.debug(f"Quality score: {quality['overall_quality']:.2f}")
        except Exception as e:
            logger.error(f"Quality assessment failed: {e}")
            quality = {"overall_quality": 0.5, "flags": []}

    # Generate deduplication signature
    try:
        minhash_signature = generate_minhash_signature(full_text)
    except Exception as e:
        logger.error(f"MinHash generation failed: {e}")

    # ========== 5. RULE-BASED ADJUSTMENTS ==========
    if enable_rules:
        try:
            rule_results = apply_all_rules(
                text=full_text,
                entities=entities,
                categories=categories,
                universe=universe,
                quality_score=quality.get("overall_quality", 0.5),
                taxonomy_manager=taxonomy,
            )

            categories = rule_results["categories"]
            universe = rule_results["universe"]
            quality["overall_quality"] = rule_results["quality_score"]
            applied_rules = rule_results["applied_rules"]
            applied_penalties = rule_results["applied_penalties"]

            logger.debug(f"Applied {len(applied_rules)} rules, {len(applied_penalties)} penalties")
        except Exception as e:
            logger.error(f"Rule application failed: {e}")

    # ========== 6. UNIVERSE DETERMINATION ==========
    if categories:
        universe, universe_confidence = taxonomy.determine_universe(categories)
    else:
        # Fallback: use URL heuristics
        if url:
            if any(domain in url for domain in ["github.com", "stackoverflow.com"]):
                universe = "builder"
                universe_confidence = 0.6
            elif any(domain in url for domain in ["medium.com", "substack.com"]):
                universe = "bridge"
                universe_confidence = 0.5

    # ========== 7. LANGUAGE DETECTION ==========
    language = "en"  # Default
    try:
        from langdetect import detect
        language = detect(full_text[:500])  # First 500 chars
    except Exception:
        pass

    # ========== 8. COMPILE RESULTS ==========
    processing_time_ms = (time.time() - start_time) * 1000

    result = {
        "categories": categories[:5],  # Top 5
        "universe": universe,
        "universe_confidence": round(universe_confidence, 3),
        "topics": topics[:5],  # Top 5 topics
        "keywords": keywords[:10],  # Top 10 keywords
        "entities": entities,
        "entity_tags": entity_tags,
        "quality": quality,
        "minhash_signature": minhash_signature,
        "metadata": {
            "language": language,
            "length": len(text),
            "processing_time_ms": round(processing_time_ms, 2),
            "applied_rules": applied_rules,
            "applied_penalties": applied_penalties,
        },
    }

    logger.info(
        f"Classified content: universe={universe}, "
        f"categories={len(categories)}, quality={quality.get('overall_quality', 0):.2f}, "
        f"time={processing_time_ms:.0f}ms"
    )

    return result


def _empty_result() -> Dict:
    """Return empty classification result."""
    return {
        "categories": [],
        "universe": "bridge",
        "universe_confidence": 0.0,
        "topics": [],
        "keywords": [],
        "entities": {},
        "entity_tags": [],
        "quality": {
            "overall_quality": 0.0,
            "flags": ["empty_content"]
        },
        "minhash_signature": None,
        "metadata": {
            "language": "unknown",
            "length": 0,
            "processing_time_ms": 0.0,
            "applied_rules": [],
            "applied_penalties": [],
        },
    }


def batch_classify(
    contents: List[Dict[str, str]],
    batch_size: int = 10,
    **kwargs,
) -> List[Dict]:
    """
    Classify multiple contents in batches.

    Args:
        contents: List of {"text": str, "title": str (optional), "url": str (optional)}
        batch_size: Process in batches to manage memory
        **kwargs: Additional args passed to classify_content

    Returns:
        List of classification results
    """
    results = []

    for i in range(0, len(contents), batch_size):
        batch = contents[i:i + batch_size]

        for content in batch:
            result = classify_content(
                text=content.get("text", ""),
                title=content.get("title"),
                url=content.get("url"),
                **kwargs,
            )
            results.append(result)

        logger.info(f"Processed batch {i // batch_size + 1}/{(len(contents) + batch_size - 1) // batch_size}")

    return results


def explain_classification(result: Dict) -> str:
    """
    Generate human-readable explanation of classification.

    Args:
        result: Classification result from classify_content()

    Returns:
        Multi-line explanation string
    """
    lines = []

    # Universe
    universe = result["universe"]
    confidence = result["universe_confidence"]
    lines.append(f"🌐 Universe: {universe.upper()} (confidence: {confidence:.1%})")

    # Categories
    categories = result["categories"]
    if categories:
        cat_str = ", ".join([f"{c['name']} ({c['score']:.2f})" for c in categories[:3]])
        lines.append(f"📂 Categories: {cat_str}")

    # Topics
    topics = result["topics"]
    if topics:
        lines.append(f"🏷️  Topics: {', '.join(topics)}")

    # Entities
    entities = result["entities"]
    if entities:
        entity_summary = []
        for etype, elist in list(entities.items())[:3]:
            entity_summary.append(f"{etype}: {', '.join(elist[:2])}")
        lines.append(f"🔖 Entities: {' | '.join(entity_summary)}")

    # Quality
    quality = result["quality"]
    q_score = quality.get("overall_quality", 0)
    flags = quality.get("flags", [])
    flag_str = f" (flags: {', '.join(flags)})" if flags else ""
    lines.append(f"✅ Quality: {q_score:.1%}{flag_str}")

    # Metadata
    metadata = result["metadata"]
    lines.append(
        f"📊 Metadata: {metadata['language']} | "
        f"{metadata['length']} chars | "
        f"{metadata['processing_time_ms']:.0f}ms"
    )

    return "\n".join(lines)


def classify_multimodal_content(
    media_source: str,
    media_type: str,  # "image" or "video"
    text: Optional[str] = None,
    title: Optional[str] = None,
    extract_ocr: bool = True,
    enable_keywords: bool = True,
    enable_ner: bool = True,
    enable_quality: bool = True,
    enable_rules: bool = True,
) -> Dict[str, any]:
    """
    Classify multimodal content (images/videos) with optional text.

    Args:
        media_source: Image/video source (file path, URL, or base64)
        media_type: "image" or "video"
        text: Optional accompanying text (captions, descriptions)
        title: Optional title
        extract_ocr: Whether to extract text from media via OCR
        enable_*: Feature flags

    Returns:
        Combined classification result merging visual and text signals
    """
    start_time = time.time()

    taxonomy = get_taxonomy_manager()
    candidate_labels = taxonomy.get_all_labels()

    # ========== 1. VISUAL CLASSIFICATION ==========
    visual_result = classify_media(
        source=media_source,
        media_type=media_type,
        candidate_labels=candidate_labels,
        top_k=10,
        extract_text=extract_ocr,
    )

    visual_categories = visual_result.get("categories", [])
    ocr_text = visual_result.get("extracted_text", "")

    logger.info(f"Visual classification: {len(visual_categories)} categories, OCR: {len(ocr_text)} chars")

    # ========== 2. TEXT CLASSIFICATION ==========
    # Combine all text sources
    full_text = ""
    if title:
        full_text += title + "\n\n"
    if text:
        full_text += text + "\n\n"
    if ocr_text:
        full_text += "Extracted from image:\n" + ocr_text

    # Initialize text-based results
    text_categories = []
    keywords = []
    topics = []
    entities = {}
    entity_tags = []
    quality = {"overall_quality": 0.5, "flags": []}

    if full_text.strip():
        # Zero-shot on text
        text_categories = classify_text(
            full_text,
            candidate_labels=candidate_labels,
            top_k=10,
            multi_label=True,
        )

        # Keywords
        if enable_keywords:
            try:
                keywords = extract_keywords(full_text, top_n=15)
                topics = extract_topics_from_keywords(keywords)
            except Exception as e:
                logger.error(f"Keyword extraction failed: {e}")

        # NER
        if enable_ner:
            try:
                entities = extract_entities(full_text, include_crypto=True)
                entity_tags = entities_to_tags(entities)
            except Exception as e:
                logger.error(f"NER failed: {e}")

        # Quality
        if enable_quality:
            try:
                quality = assess_quality(full_text)
            except Exception as e:
                logger.error(f"Quality assessment failed: {e}")

    # ========== 3. MERGE VISUAL + TEXT CATEGORIES ==========
    # Weight: visual 60%, text 40%
    merged_categories = _merge_category_scores(
        visual_categories,
        text_categories,
        visual_weight=0.6,
        text_weight=0.4,
    )

    # ========== 4. RULE-BASED ADJUSTMENTS ==========
    applied_rules = []
    applied_penalties = []

    if enable_rules and full_text.strip():
        try:
            rule_results = apply_all_rules(
                text=full_text,
                entities=entities,
                categories=merged_categories,
                universe="bridge",  # Placeholder
                quality_score=quality.get("overall_quality", 0.5),
                taxonomy_manager=taxonomy,
            )

            merged_categories = rule_results["categories"]
            quality["overall_quality"] = rule_results["quality_score"]
            applied_rules = rule_results["applied_rules"]
            applied_penalties = rule_results["applied_penalties"]

        except Exception as e:
            logger.error(f"Rule application failed: {e}")

    # ========== 5. UNIVERSE DETERMINATION ==========
    universe, universe_confidence = taxonomy.determine_universe(merged_categories)

    # ========== 6. LANGUAGE DETECTION ==========
    language = "en"
    if full_text.strip():
        try:
            from langdetect import detect
            language = detect(full_text[:500])
        except Exception:
            pass

    # ========== 7. COMPILE RESULTS ==========
    processing_time_ms = (time.time() - start_time) * 1000

    result = {
        "categories": merged_categories[:5],
        "universe": universe,
        "universe_confidence": round(universe_confidence, 3),
        "topics": topics[:5],
        "keywords": keywords[:10],
        "entities": entities,
        "entity_tags": entity_tags,
        "quality": quality,
        "minhash_signature": None,  # Not applicable for images
        "metadata": {
            "language": language,
            "media_type": media_type,
            "has_text": bool(text),
            "has_ocr": bool(ocr_text),
            "ocr_length": len(ocr_text),
            "visual_confidence": visual_result.get("confidence", 0.0),
            "processing_time_ms": round(processing_time_ms, 2),
            "applied_rules": applied_rules,
            "applied_penalties": applied_penalties,
        },
    }

    logger.info(
        f"Classified {media_type}: universe={universe}, "
        f"categories={len(merged_categories)}, quality={quality.get('overall_quality', 0):.2f}, "
        f"time={processing_time_ms:.0f}ms"
    )

    return result


def _merge_category_scores(
    visual_categories: List[Dict[str, float]],
    text_categories: List[Dict[str, float]],
    visual_weight: float = 0.6,
    text_weight: float = 0.4,
) -> List[Dict[str, float]]:
    """
    Merge visual and text category scores with weights.

    Args:
        visual_categories: Categories from visual classification
        text_categories: Categories from text classification
        visual_weight: Weight for visual scores
        text_weight: Weight for text scores

    Returns:
        Merged and sorted category list
    """
    # Collect scores by category
    category_scores = {}

    for cat in visual_categories:
        name = cat["name"]
        score = cat["score"]
        category_scores[name] = category_scores.get(name, 0.0) + score * visual_weight

    for cat in text_categories:
        name = cat["name"]
        score = cat["score"]
        category_scores[name] = category_scores.get(name, 0.0) + score * text_weight

    # Convert to list
    merged = [
        {"name": name, "score": score}
        for name, score in category_scores.items()
    ]

    # Sort by score
    merged.sort(key=lambda x: x["score"], reverse=True)

    return merged
