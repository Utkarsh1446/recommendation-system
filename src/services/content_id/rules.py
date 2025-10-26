"""
Rule-based classification engine.
Applies regex overrides, boost/penalty adjustments from labeling_rules.yaml.
"""
from typing import Dict, List, Optional
import re
import yaml
from pathlib import Path
from functools import lru_cache
from src.utils.logging import get_logger

logger = get_logger(__name__)

LABELING_RULES_PATH = Path("config/labeling_rules.yaml")


@lru_cache(maxsize=1)
def load_labeling_rules() -> Dict:
    """Load labeling rules from YAML."""
    if not LABELING_RULES_PATH.exists():
        logger.warning(f"Labeling rules not found: {LABELING_RULES_PATH}")
        return {"overrides": [], "penalties": []}

    with open(LABELING_RULES_PATH, "r") as f:
        rules = yaml.safe_load(f)

    logger.info(f"Loaded {len(rules.get('overrides', []))} override rules, {len(rules.get('penalties', []))} penalties")
    return rules


def apply_overrides(
    text: str,
    current_categories: List[Dict[str, float]],
    current_universe: str,
) -> tuple[List[Dict[str, float]], str, List[str]]:
    """
    Apply regex-based override rules to categories.

    Args:
        text: Content text
        current_categories: List of {"name": str, "score": float}
        current_universe: Current universe assignment

    Returns:
        (
            modified_categories: List[Dict],
            modified_universe: str,
            matched_rules: List[str]  # Rule names that matched
        )
    """
    rules = load_labeling_rules()
    overrides = rules.get("overrides", [])

    categories = current_categories.copy()
    universe = current_universe
    matched_rules = []

    for override in overrides:
        rule_name = override.get("name", "unknown")
        conditions = override.get("if", {})

        # Check if conditions match
        if not _check_conditions(text, conditions):
            continue

        matched_rules.append(rule_name)

        # Apply actions
        # 1. Add categories
        add_categories = override.get("add_categories", [])
        boost_score = override.get("boost_score", 0.0)

        for cat_name in add_categories:
            # Check if category already exists
            existing = next((c for c in categories if c["name"] == cat_name), None)

            if existing:
                # Boost existing score
                existing["score"] = min(1.0, existing["score"] + boost_score)
            else:
                # Add new category with boost score
                categories.append({
                    "name": cat_name,
                    "score": min(1.0, 0.5 + boost_score)  # Base 0.5 + boost
                })

        # 2. Remove categories
        remove_categories = override.get("remove_categories", [])
        categories = [c for c in categories if c["name"] not in remove_categories]

        # 3. Set universe
        set_universe = override.get("set_universe")
        if set_universe:
            universe = set_universe

    # Re-sort by score
    categories.sort(key=lambda x: x["score"], reverse=True)

    return categories, universe, matched_rules


def apply_penalties(
    text: str,
    current_quality_score: float,
) -> tuple[float, List[str]]:
    """
    Apply penalty rules to quality score.

    Args:
        text: Content text
        current_quality_score: Current quality score (0-1)

    Returns:
        (
            modified_quality_score: float,
            matched_penalties: List[str]
        )
    """
    rules = load_labeling_rules()
    penalties = rules.get("penalties", [])

    quality_score = current_quality_score
    matched_penalties = []

    for penalty in penalties:
        penalty_name = penalty.get("name", "unknown")
        conditions = penalty.get("if", {})

        # Check if conditions match
        if not _check_conditions(text, conditions):
            continue

        matched_penalties.append(penalty_name)

        # Apply penalty
        penalty_value = penalty.get("penalty", 0.0)
        quality_score = max(0.0, quality_score + penalty_value)  # penalty is negative

    return quality_score, matched_penalties


def _check_conditions(text: str, conditions: Dict) -> bool:
    """
    Check if text matches condition rules.

    Args:
        text: Content text
        conditions: Dict with "regex_any" or "regex_all" keys

    Returns:
        True if conditions match
    """
    # regex_any: Match if ANY pattern matches
    regex_any = conditions.get("regex_any", [])
    if regex_any:
        for pattern in regex_any:
            try:
                if re.search(pattern, text, re.IGNORECASE):
                    return True
            except re.error as e:
                logger.warning(f"Invalid regex pattern: {pattern} - {e}")
                continue
        return False

    # regex_all: Match if ALL patterns match
    regex_all = conditions.get("regex_all", [])
    if regex_all:
        for pattern in regex_all:
            try:
                if not re.search(pattern, text, re.IGNORECASE):
                    return False
            except re.error as e:
                logger.warning(f"Invalid regex pattern: {pattern} - {e}")
                return False
        return True

    # No conditions = always match
    return True


def match_synonyms(
    text: str,
    taxonomy_manager,
) -> List[str]:
    """
    Match text against category synonyms from taxonomy.

    Args:
        text: Content text
        taxonomy_manager: TaxonomyManager instance

    Returns:
        List of matching category names
    """
    return taxonomy_manager.match_synonyms(text)


def apply_entity_rules(
    entities: Dict[str, List[str]],
    current_categories: List[Dict[str, float]],
    current_universe: str,
) -> tuple[List[Dict[str, float]], str]:
    """
    Apply entity-based rules to boost categories.

    Args:
        entities: Entity dict from NER
        current_categories: Current category list
        current_universe: Current universe

    Returns:
        (modified_categories, modified_universe)
    """
    categories = current_categories.copy()
    universe = current_universe

    # Crypto entities → Crypto & Web3 category
    if "CHAIN" in entities or "TICKER" in entities or "PROTOCOL" in entities:
        existing = next((c for c in categories if c["name"] == "Crypto & Web3"), None)
        if existing:
            existing["score"] = min(1.0, existing["score"] + 0.2)
        else:
            categories.append({"name": "Crypto & Web3", "score": 0.7})

        # Set universe to builder if not already
        if universe != "bridge":
            universe = "builder"

    # Design/code entities → respective categories
    if "DESIGN_TOOL" in entities:
        existing = next((c for c in categories if c["name"] == "Design & UI/UX"), None)
        if existing:
            existing["score"] = min(1.0, existing["score"] + 0.15)
        else:
            categories.append({"name": "Design & UI/UX", "score": 0.65})

    if "CODE_LANG" in entities:
        existing = next((c for c in categories if c["name"] == "Engineering & Code"), None)
        if existing:
            existing["score"] = min(1.0, existing["score"] + 0.15)
        else:
            categories.append({"name": "Engineering & Code", "score": 0.65})

    # Re-sort
    categories.sort(key=lambda x: x["score"], reverse=True)

    return categories, universe


def validate_and_filter_categories(
    categories: List[Dict[str, float]],
    taxonomy_manager,
    min_score: float = 0.25,
    max_categories: int = 5,
) -> List[Dict[str, float]]:
    """
    Validate categories against taxonomy and filter by score/count.

    Args:
        categories: Category list
        taxonomy_manager: TaxonomyManager instance
        min_score: Minimum score threshold
        max_categories: Maximum number of categories to keep

    Returns:
        Filtered and validated category list
    """
    valid_labels = set(taxonomy_manager.get_all_labels())

    # Filter by score and validate
    filtered = []
    for cat in categories:
        if cat["score"] >= min_score and cat["name"] in valid_labels:
            filtered.append(cat)

    # Limit count
    filtered = filtered[:max_categories]

    return filtered


def apply_all_rules(
    text: str,
    entities: Dict[str, List[str]],
    categories: List[Dict[str, float]],
    universe: str,
    quality_score: float,
    taxonomy_manager,
) -> Dict[str, any]:
    """
    Apply all rule types in sequence.

    Args:
        text: Content text
        entities: Entity dict
        categories: Initial categories from zero-shot
        universe: Initial universe
        quality_score: Initial quality score
        taxonomy_manager: TaxonomyManager instance

    Returns:
        {
            "categories": List[Dict],
            "universe": str,
            "quality_score": float,
            "applied_rules": List[str],
            "applied_penalties": List[str]
        }
    """
    # 1. Apply synonym matching
    synonym_matches = match_synonyms(text, taxonomy_manager)
    for cat_name in synonym_matches:
        existing = next((c for c in categories if c["name"] == cat_name), None)
        if existing:
            existing["score"] = min(1.0, existing["score"] + 0.15)
        else:
            categories.append({"name": cat_name, "score": 0.6})

    # 2. Apply entity rules
    categories, universe = apply_entity_rules(entities, categories, universe)

    # 3. Apply regex overrides
    categories, universe, matched_rules = apply_overrides(text, categories, universe)

    # 4. Apply penalties
    quality_score, matched_penalties = apply_penalties(text, quality_score)

    # 5. Validate and filter
    categories = validate_and_filter_categories(
        categories,
        taxonomy_manager,
        min_score=taxonomy_manager.get_threshold("min_category_confidence", 0.25),
        max_categories=5,
    )

    return {
        "categories": categories,
        "universe": universe,
        "quality_score": quality_score,
        "applied_rules": matched_rules,
        "applied_penalties": matched_penalties,
    }
