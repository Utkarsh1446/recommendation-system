"""
Content Identification & Categorization Module

Free/open-source content understanding layer for:
- Multi-label classification
- Topic & keyword extraction
- Named entity recognition
- Quality & safety signals
- Universe tagging (Humanverse/Builderverse/Bridge)
"""
from src.services.content_id.taxonomy import TaxonomyManager, get_taxonomy_manager
from src.services.content_id.fuse import classify_content, classify_multimodal_content, batch_classify, explain_classification
from src.services.content_id.keywords import extract_keywords
from src.services.content_id.ner import extract_entities
from src.services.content_id.quality import assess_quality
from src.services.content_id.zero_shot import classify_text
from src.services.content_id.multimodal import classify_media, load_image

__all__ = [
    "TaxonomyManager",
    "get_taxonomy_manager",
    "classify_content",
    "classify_multimodal_content",
    "batch_classify",
    "explain_classification",
    "extract_keywords",
    "extract_entities",
    "assess_quality",
    "classify_text",
    "classify_media",
    "load_image",
]
