"""
Named Entity Recognition using spaCy + custom gazetteers.
Extracts people, orgs, crypto chains/tokens, places.
"""
from typing import List, Dict, Set
import spacy
from functools import lru_cache
from src.utils.logging import get_logger
import yaml
from pathlib import Path

logger = get_logger(__name__)

# Gazetteer path
LABELING_RULES_PATH = Path("config/labeling_rules.yaml")


@lru_cache(maxsize=1)
def get_spacy_model():
    """Load and cache spaCy model."""
    logger.info("Loading spaCy model: en_core_web_sm")
    try:
        nlp = spacy.load("en_core_web_sm")
        return nlp
    except OSError:
        logger.error("spaCy model not found. Run: python -m spacy download en_core_web_sm")
        return None


@lru_cache(maxsize=1)
def load_gazetteers() -> Dict[str, Set[str]]:
    """Load entity gazetteers from labeling_rules.yaml."""
    if not LABELING_RULES_PATH.exists():
        logger.warning(f"Labeling rules not found: {LABELING_RULES_PATH}")
        return {}

    with open(LABELING_RULES_PATH, "r") as f:
        rules = yaml.safe_load(f)

    gazetteers = {}
    entity_lists = rules.get("entity_gazetteers", {})

    for entity_type, entities in entity_lists.items():
        # Convert to uppercase set for case-insensitive matching
        gazetteers[entity_type] = {e.upper() for e in entities}

    logger.info(f"Loaded {len(gazetteers)} gazetteers")
    return gazetteers


def extract_entities_spacy(text: str, max_length: int = 1000) -> Dict[str, List[str]]:
    """
    Extract standard entities using spaCy NER.

    Args:
        text: Input text
        max_length: Max text length (truncate longer)

    Returns:
        Dict mapping entity types to lists of entity strings
        Example: {"PERSON": ["Vitalik"], "ORG": ["Ethereum Foundation"]}
    """
    nlp = get_spacy_model()
    if not nlp:
        return {}

    # Truncate text
    text_truncated = text[:max_length]

    try:
        doc = nlp(text_truncated)

        # Group entities by type
        entities = {}
        for ent in doc.ents:
            entity_type = ent.label_
            entity_text = ent.text.strip()

            if entity_type not in entities:
                entities[entity_type] = []

            # Deduplicate
            if entity_text not in entities[entity_type]:
                entities[entity_type].append(entity_text)

        return entities

    except Exception as e:
        logger.error(f"spaCy NER failed: {e}")
        return {}


def extract_crypto_entities(text: str) -> Dict[str, List[str]]:
    """
    Extract crypto/tech entities using gazetteers.

    Args:
        text: Input text

    Returns:
        Dict with keys: CHAIN, TICKER, PROTOCOL, TOOL
    """
    gazetteers = load_gazetteers()
    if not gazetteers:
        return {}

    text_upper = text.upper()
    results = {}

    for entity_type, entity_set in gazetteers.items():
        matches = []

        for entity in entity_set:
            # Word boundary check for tickers (avoid false matches)
            if entity_type == "tickers":
                # Simple word boundary: check if surrounded by non-alphanumeric
                import re
                pattern = r'\b' + re.escape(entity) + r'\b'
                if re.search(pattern, text_upper):
                    matches.append(entity)
            else:
                # Substring match for chains/protocols/tools
                if entity in text_upper:
                    matches.append(entity)

        if matches:
            # Map to canonical names
            type_mapping = {
                "chains": "CHAIN",
                "tickers": "TICKER",
                "defi_protocols": "PROTOCOL",
                "design_tools": "DESIGN_TOOL",
                "code_languages": "CODE_LANG",
            }
            canonical_type = type_mapping.get(entity_type, entity_type.upper())
            results[canonical_type] = matches

    return results


def extract_entities(text: str, include_crypto: bool = True) -> Dict[str, List[str]]:
    """
    Extract all entities (standard NER + crypto gazetteers).

    Args:
        text: Input text
        include_crypto: Whether to include crypto entity extraction

    Returns:
        Combined entity dict with all entity types
    """
    if not text or len(text.strip()) < 5:
        return {}

    # Standard NER
    entities = extract_entities_spacy(text)

    # Crypto entities
    if include_crypto:
        crypto_entities = extract_crypto_entities(text)
        entities.update(crypto_entities)

    return entities


def filter_entities(
    entities: Dict[str, List[str]],
    entity_types: List[str] = None,
    max_per_type: int = 10,
) -> Dict[str, List[str]]:
    """
    Filter entities by type and limit count.

    Args:
        entities: Entity dict from extract_entities
        entity_types: List of types to keep (None = keep all)
        max_per_type: Max entities per type

    Returns:
        Filtered entity dict
    """
    filtered = {}

    for entity_type, entity_list in entities.items():
        # Filter by type
        if entity_types and entity_type not in entity_types:
            continue

        # Limit count
        filtered[entity_type] = entity_list[:max_per_type]

    return filtered


def entities_to_tags(entities: Dict[str, List[str]]) -> List[str]:
    """
    Convert entity dict to flat list of tags for indexing.

    Args:
        entities: Entity dict

    Returns:
        List of "TYPE:value" strings
        Example: ["CHAIN:Ethereum", "TICKER:ETH", "PERSON:Vitalik"]
    """
    tags = []

    for entity_type, entity_list in entities.items():
        for entity in entity_list:
            tags.append(f"{entity_type}:{entity}")

    return tags
