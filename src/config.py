"""
Configuration management for the emotion-aware recommendation engine.
Reads environment variables and provides typed settings.
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Environment
    app_env: str = "dev"

    # Database
    database_url: str = "sqlite:///./emotionrec.db"

    # FAISS paths
    faiss_index_path: str = "./data/faiss.index"
    faiss_id_map_path: str = "./data/faiss_id_map.json"

    # Model names
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment"

    # Interaction weights
    weight_like: float = 1.0
    weight_save: float = 1.2
    weight_comment: float = 1.3
    weight_share: float = 1.5
    weight_skip: float = -1.0

    # Scoring parameters
    time_weight_multiplier: float = 0.3
    trust_bias_multiplier: float = 0.1
    fatigue_penalty_multiplier: float = 0.2
    diversity_serendipity_pct: int = 10
    max_topic_repetition: int = 3
    max_author_repetition: int = 2

    # Dual-feed
    bridge_content_min_pct: int = 10
    wrs_decay_rate: float = 0.95
    wrs_boost_rate: float = 1.05

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()


# Ensure data directory exists
DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)
