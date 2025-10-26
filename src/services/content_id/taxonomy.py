"""
Taxonomy management for content classification.
Loads hierarchical taxonomy from YAML and provides category/universe mapping.
"""
import yaml
from pathlib import Path
from typing import Dict, List, Set, Optional
from functools import lru_cache
from src.utils.logging import get_logger

logger = get_logger(__name__)

TAXONOMY_PATH = Path("config/taxonomy.yaml")


class TaxonomyManager:
    """Manages taxonomy loading, validation, and category/universe mapping."""

    def __init__(self, taxonomy_path: Path = TAXONOMY_PATH):
        self.taxonomy_path = taxonomy_path
        self.taxonomy = self._load_taxonomy()
        self.categories = self.taxonomy.get("categories", {})
        self.universes = self.taxonomy.get("universes", {})
        self.thresholds = self.taxonomy.get("thresholds", {})

        # Build lookups
        self.category_to_universe = self._build_category_universe_map()
        self.flattened_labels = self._build_flattened_labels()
        self.synonym_map = self._build_synonym_map()

        logger.info(f"Loaded taxonomy v{self.taxonomy.get('version')} with {len(self.flattened_labels)} labels")

    def _load_taxonomy(self) -> Dict:
        """Load taxonomy from YAML file."""
        if not self.taxonomy_path.exists():
            logger.error(f"Taxonomy file not found: {self.taxonomy_path}")
            return {}

        with open(self.taxonomy_path, "r") as f:
            taxonomy = yaml.safe_load(f)

        return taxonomy

    def _build_category_universe_map(self) -> Dict[str, str]:
        """Build mapping from category name to universe."""
        mapping = {}

        for category_name, category_data in self.categories.items():
            universe = category_data.get("universe")
            if universe:
                mapping[category_name] = universe

                # Add children
                for child in category_data.get("children", []):
                    mapping[child] = universe

        return mapping

    def _build_flattened_labels(self) -> List[str]:
        """Get flat list of all category labels (parent + children)."""
        labels = set()

        for category_name, category_data in self.categories.items():
            labels.add(category_name)

            # Add children
            for child in category_data.get("children", []):
                labels.add(child)

        return sorted(labels)

    def _build_synonym_map(self) -> Dict[str, List[str]]:
        """Build mapping from category to its synonyms."""
        mapping = {}

        for category_name, category_data in self.categories.items():
            synonyms = category_data.get("synonyms", [])
            if synonyms:
                mapping[category_name] = synonyms

        return mapping

    def get_universe(self, category: str) -> Optional[str]:
        """Get universe for a category."""
        return self.category_to_universe.get(category)

    def get_all_labels(self) -> List[str]:
        """Get all category labels."""
        return self.flattened_labels

    def match_synonyms(self, text: str) -> List[str]:
        """
        Match text against category synonyms.

        Args:
            text: Input text (lowercased)

        Returns:
            List of matching category names
        """
        text_lower = text.lower()
        matches = []

        for category, synonyms in self.synonym_map.items():
            for synonym in synonyms:
                # Simple substring match (could use regex for complex patterns)
                if synonym.lower() in text_lower:
                    matches.append(category)
                    break  # One match per category is enough

        return matches

    def get_parent_category(self, child: str) -> Optional[str]:
        """Get parent category for a child category."""
        for parent, data in self.categories.items():
            if child in data.get("children", []):
                return parent
        return None

    def get_threshold(self, key: str, default: float = 0.5) -> float:
        """Get threshold value from config."""
        return self.thresholds.get(key, default)

    def determine_universe(self, categories: List[Dict[str, float]]) -> tuple[str, float]:
        """
        Determine content universe from category scores.

        Args:
            categories: List of {"name": str, "score": float}

        Returns:
            (universe, confidence)
        """
        if not categories:
            return ("bridge", 0.0)

        # Aggregate scores by universe
        universe_scores = {"human": 0.0, "builder": 0.0, "bridge": 0.0}

        for cat_data in categories:
            cat_name = cat_data["name"]
            cat_score = cat_data["score"]

            universe = self.get_universe(cat_name)
            if universe:
                universe_scores[universe] += cat_score

        # Normalize
        total_score = sum(universe_scores.values())
        if total_score > 0:
            for u in universe_scores:
                universe_scores[u] /= total_score

        # Determine primary universe
        max_universe = max(universe_scores, key=universe_scores.get)
        max_score = universe_scores[max_universe]

        # Check if it's bridge (close scores between human and builder)
        bridge_threshold = self.get_threshold("bridge_threshold", 0.15)

        if max_universe in ["human", "builder"]:
            other_universe = "builder" if max_universe == "human" else "human"
            score_diff = abs(universe_scores[max_universe] - universe_scores[other_universe])

            if score_diff <= bridge_threshold:
                return ("bridge", (universe_scores["human"] + universe_scores["builder"]) / 2)

        return (max_universe, max_score)

    def validate_categories(self, categories: List[str]) -> List[str]:
        """
        Validate and filter categories.

        Args:
            categories: List of category names

        Returns:
            List of valid category names
        """
        valid = []
        all_labels = set(self.flattened_labels)

        for cat in categories:
            if cat in all_labels:
                valid.append(cat)
            else:
                logger.warning(f"Unknown category: {cat}")

        return valid


# Global singleton
_taxonomy_manager: Optional[TaxonomyManager] = None


@lru_cache(maxsize=1)
def get_taxonomy_manager() -> TaxonomyManager:
    """Get or create taxonomy manager singleton."""
    global _taxonomy_manager
    if _taxonomy_manager is None:
        _taxonomy_manager = TaxonomyManager()
    return _taxonomy_manager
