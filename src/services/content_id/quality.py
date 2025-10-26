"""
Content quality and safety signals.
Includes: toxicity, spam detection, readability, NSFW heuristics, PII detection, deduplication.
"""
from typing import Dict, List, Optional
import re
from functools import lru_cache
from src.utils.logging import get_logger
import yaml
from pathlib import Path

logger = get_logger(__name__)

# Lazy imports for optional dependencies
_profanity_checker = None
_presidio_analyzer = None
_minhash = None
_textstat = None

LABELING_RULES_PATH = Path("config/labeling_rules.yaml")


@lru_cache(maxsize=1)
def load_penalties_config() -> Dict:
    """Load penalty rules from labeling_rules.yaml."""
    if not LABELING_RULES_PATH.exists():
        return {}

    with open(LABELING_RULES_PATH, "r") as f:
        rules = yaml.safe_load(f)

    return rules.get("penalties", {})


def get_profanity_checker():
    """Lazy load profanity-check."""
    global _profanity_checker
    if _profanity_checker is None:
        try:
            from profanity_check import predict
            _profanity_checker = predict
            logger.info("Loaded profanity-check")
        except ImportError:
            logger.warning("profanity-check not available")
            _profanity_checker = lambda x: [0]  # No-op
    return _profanity_checker


def get_presidio_analyzer():
    """Lazy load presidio-analyzer for PII detection."""
    global _presidio_analyzer
    if _presidio_analyzer is None:
        try:
            from presidio_analyzer import AnalyzerEngine
            _presidio_analyzer = AnalyzerEngine()
            logger.info("Loaded presidio-analyzer")
        except ImportError:
            logger.warning("presidio-analyzer not available")
            _presidio_analyzer = None
    return _presidio_analyzer


def get_textstat():
    """Lazy load textstat for readability."""
    global _textstat
    if _textstat is None:
        try:
            import textstat as ts
            _textstat = ts
            logger.info("Loaded textstat")
        except ImportError:
            logger.warning("textstat not available")
            _textstat = None
    return _textstat


def get_minhash():
    """Lazy load datasketch for deduplication."""
    global _minhash
    if _minhash is None:
        try:
            from datasketch import MinHash
            _minhash = MinHash
            logger.info("Loaded datasketch")
        except ImportError:
            logger.warning("datasketch not available")
            _minhash = None
    return _minhash


# ========== TOXICITY ==========


def detect_toxicity(text: str) -> float:
    """
    Detect toxic/profane content.

    Args:
        text: Input text

    Returns:
        Toxicity score 0.0-1.0 (0=clean, 1=toxic)
    """
    if not text or len(text.strip()) < 3:
        return 0.0

    try:
        checker = get_profanity_checker()
        result = checker([text])[0]  # Returns 0 or 1
        return float(result)

    except Exception as e:
        logger.error(f"Toxicity detection failed: {e}")
        return 0.0


# ========== SPAM DETECTION ==========


def detect_spam(text: str) -> Dict[str, any]:
    """
    Detect spam signals using heuristics.

    Args:
        text: Input text

    Returns:
        {
            "is_spam": bool,
            "spam_score": float (0-1),
            "signals": List[str]  # Triggered signals
        }
    """
    if not text or len(text.strip()) < 5:
        return {"is_spam": False, "spam_score": 0.0, "signals": []}

    penalties = load_penalties_config()
    signals = []
    score = 0.0

    # Check each penalty pattern
    for penalty in penalties:
        penalty_name = penalty.get("name", "")
        patterns = penalty.get("if", {}).get("regex_any", [])
        penalty_value = penalty.get("penalty", 0.0)

        for pattern in patterns:
            try:
                if re.search(pattern, text, re.IGNORECASE):
                    signals.append(penalty_name)
                    score += abs(penalty_value)
                    break  # One match per penalty rule
            except re.error:
                logger.warning(f"Invalid regex in penalty {penalty_name}: {pattern}")

    # Additional heuristics
    # Excessive emojis
    emoji_pattern = r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]'
    emoji_count = len(re.findall(emoji_pattern, text))
    if emoji_count > 10:
        signals.append("excessive_emojis")
        score += 0.3

    # Excessive caps
    if len(text) > 20:
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text)
        if caps_ratio > 0.5:
            signals.append("excessive_caps")
            score += 0.2

    # Repeated characters
    if re.search(r'(.)\1{4,}', text):  # Same char 5+ times
        signals.append("repeated_chars")
        score += 0.15

    # Excessive URLs
    url_count = len(re.findall(r'https?://', text))
    if url_count > 3:
        signals.append("excessive_urls")
        score += 0.25

    # Clamp score
    spam_score = min(score, 1.0)
    is_spam = spam_score > 0.5

    return {
        "is_spam": is_spam,
        "spam_score": spam_score,
        "signals": signals,
    }


# ========== READABILITY ==========


def calculate_readability(text: str) -> Dict[str, float]:
    """
    Calculate readability metrics.

    Args:
        text: Input text

    Returns:
        {
            "flesch_reading_ease": float (0-100, higher=easier),
            "grade_level": float (US grade level),
            "complexity": str ("simple"|"medium"|"complex")
        }
    """
    if not text or len(text.strip()) < 20:
        return {
            "flesch_reading_ease": 100.0,
            "grade_level": 0.0,
            "complexity": "simple",
        }

    ts = get_textstat()
    if not ts:
        return {
            "flesch_reading_ease": 60.0,
            "grade_level": 8.0,
            "complexity": "medium",
        }

    try:
        flesch = ts.flesch_reading_ease(text)
        grade = ts.text_standard(text, float_output=True)

        # Determine complexity
        if flesch >= 70:
            complexity = "simple"
        elif flesch >= 50:
            complexity = "medium"
        else:
            complexity = "complex"

        return {
            "flesch_reading_ease": round(flesch, 2),
            "grade_level": round(grade, 1),
            "complexity": complexity,
        }

    except Exception as e:
        logger.error(f"Readability calculation failed: {e}")
        return {
            "flesch_reading_ease": 60.0,
            "grade_level": 8.0,
            "complexity": "medium",
        }


# ========== NSFW DETECTION ==========


def detect_nsfw(text: str) -> Dict[str, any]:
    """
    Detect NSFW content using keyword heuristics.

    Args:
        text: Input text

    Returns:
        {
            "is_nsfw": bool,
            "nsfw_score": float (0-1),
            "categories": List[str]  # ["violence", "sexual", etc.]
        }
    """
    if not text or len(text.strip()) < 5:
        return {"is_nsfw": False, "nsfw_score": 0.0, "categories": []}

    penalties = load_penalties_config()
    nsfw_patterns = {}

    # Load NSFW patterns from penalties
    for penalty in penalties:
        if "nsfw" in penalty.get("name", "").lower():
            category = penalty.get("category", "general")
            patterns = penalty.get("if", {}).get("regex_any", [])
            if category not in nsfw_patterns:
                nsfw_patterns[category] = []
            nsfw_patterns[category].extend(patterns)

    # Check patterns
    triggered_categories = []
    score = 0.0

    for category, patterns in nsfw_patterns.items():
        for pattern in patterns:
            try:
                if re.search(pattern, text, re.IGNORECASE):
                    triggered_categories.append(category)
                    score += 0.5
                    break
            except re.error:
                continue

    nsfw_score = min(score, 1.0)
    is_nsfw = nsfw_score > 0.3

    return {
        "is_nsfw": is_nsfw,
        "nsfw_score": nsfw_score,
        "categories": triggered_categories,
    }


# ========== PII DETECTION ==========


def detect_pii(text: str) -> Dict[str, any]:
    """
    Detect personally identifiable information.

    Args:
        text: Input text

    Returns:
        {
            "has_pii": bool,
            "pii_types": List[str],  # ["EMAIL", "PHONE_NUMBER", etc.]
            "count": int
        }
    """
    if not text or len(text.strip()) < 5:
        return {"has_pii": False, "pii_types": [], "count": 0}

    analyzer = get_presidio_analyzer()
    if not analyzer:
        # Fallback to simple regex
        pii_types = []
        if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text):
            pii_types.append("EMAIL")
        if re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text):
            pii_types.append("PHONE_NUMBER")

        return {
            "has_pii": len(pii_types) > 0,
            "pii_types": pii_types,
            "count": len(pii_types),
        }

    try:
        results = analyzer.analyze(text=text, language='en')
        pii_types = [r.entity_type for r in results]

        return {
            "has_pii": len(pii_types) > 0,
            "pii_types": list(set(pii_types)),
            "count": len(pii_types),
        }

    except Exception as e:
        logger.error(f"PII detection failed: {e}")
        return {"has_pii": False, "pii_types": [], "count": 0}


# ========== DEDUPLICATION ==========


def generate_minhash_signature(text: str, num_perm: int = 128) -> Optional[object]:
    """
    Generate MinHash signature for deduplication.

    Args:
        text: Input text
        num_perm: Number of permutations (higher=more accurate)

    Returns:
        MinHash object (can be compared with .jaccard())
    """
    MinHash = get_minhash()
    if not MinHash:
        return None

    if not text or len(text.strip()) < 10:
        return None

    try:
        minhash = MinHash(num_perm=num_perm)

        # Tokenize (simple word-based)
        words = re.findall(r'\w+', text.lower())

        for word in words:
            minhash.update(word.encode('utf-8'))

        return minhash

    except Exception as e:
        logger.error(f"MinHash generation failed: {e}")
        return None


def calculate_similarity(minhash1, minhash2) -> float:
    """
    Calculate Jaccard similarity between two MinHash signatures.

    Returns:
        Similarity score 0.0-1.0
    """
    if minhash1 is None or minhash2 is None:
        return 0.0

    try:
        return minhash1.jaccard(minhash2)
    except Exception as e:
        logger.error(f"Similarity calculation failed: {e}")
        return 0.0


# ========== COMBINED QUALITY ASSESSMENT ==========


def assess_quality(text: str) -> Dict[str, any]:
    """
    Run all quality checks and return combined assessment.

    Args:
        text: Input text

    Returns:
        {
            "toxicity_score": float,
            "spam": {...},
            "readability": {...},
            "nsfw": {...},
            "pii": {...},
            "overall_quality": float (0-1, 1=high quality),
            "flags": List[str]  # Quality issues
        }
    """
    toxicity = detect_toxicity(text)
    spam = detect_spam(text)
    readability = calculate_readability(text)
    nsfw = detect_nsfw(text)
    pii = detect_pii(text)

    # Calculate overall quality (inverted penalty)
    penalties = 0.0
    flags = []

    if toxicity > 0.5:
        penalties += 0.4
        flags.append("toxic")

    if spam["is_spam"]:
        penalties += 0.3
        flags.append("spam")

    if nsfw["is_nsfw"]:
        penalties += 0.3
        flags.append("nsfw")

    if pii["has_pii"]:
        penalties += 0.1
        flags.append("pii")

    # Bonus for good readability (Flesch 60-80 is ideal)
    flesch = readability["flesch_reading_ease"]
    if 60 <= flesch <= 80:
        penalties -= 0.1  # Bonus
    elif flesch < 30:
        penalties += 0.1  # Too complex

    overall_quality = max(0.0, 1.0 - penalties)

    return {
        "toxicity_score": toxicity,
        "spam": spam,
        "readability": readability,
        "nsfw": nsfw,
        "pii": pii,
        "overall_quality": round(overall_quality, 3),
        "flags": flags,
    }
