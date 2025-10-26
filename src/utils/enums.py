"""
Enumerations for content metadata and user interactions.
"""
from enum import Enum


class InteractionType(str, Enum):
    """User interaction types with semantic meaning."""
    LIKE = "like"          # Identification
    SAVE = "save"          # Regulation/healing
    COMMENT = "comment"    # Cognitive engagement
    SHARE = "share"        # Self-expression
    SKIP = "skip"          # Disinterest


class MediaType(str, Enum):
    """Content media types."""
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    LINK = "link"


class Universe(str, Enum):
    """Content universe classification."""
    HUMANVERSE = "humanverse"
    BUILDERVERSE = "builderverse"
    BRIDGE = "bridge"


class Intent(str, Enum):
    """Cognitive intent (Web3/builder content)."""
    TEACH = "teach"
    FLEX = "flex"
    QUESTION = "question"
    REFLECT = "reflect"
    MEME = "meme"


class CognitiveDepth(str, Enum):
    """Cognitive processing depth."""
    SURFACE = "surface"
    DEEP = "deep"


class EmotionTrigger(str, Enum):
    """Emotional trigger types."""
    CURIOSITY = "curiosity"
    VALIDATION = "validation"
    BELONGING = "belonging"
    AWE = "awe"
    RELIEF = "relief"


class Archetype(str, Enum):
    """User archetypes for initial feed mix."""
    PURE_NORMIE = "pure_normie"         # 10:90 builder:human
    BRIDGE = "bridge"                   # 30:70
    SMART_CURIOUS = "smart_curious"     # 50:50
    SEMI_WEB3 = "semi_web3"             # 70:30
    WEB3_NATIVE = "web3_native"         # 90:10
