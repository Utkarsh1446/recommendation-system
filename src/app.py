"""
FastAPI application entry point for the emotion-aware recommendation engine.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.db import create_db_and_tables
from src.routers import health, ingest, interact, recommend, persona, classify
from src.utils.logging import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Emotion-Aware Recommendation Engine",
    description="Time-adaptive, cognitive-resonant content recommendations with dual-feed model, persona learning, and intelligent content classification",
    version="3.0.0",  # Updated version with classification system
)

# CORS middleware for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router)
app.include_router(ingest.router)
app.include_router(interact.router)
app.include_router(recommend.router)
app.include_router(persona.router)
app.include_router(classify.router)


@app.on_event("startup")
def on_startup():
    """Initialize database and load models on startup."""
    logger.info("Starting Emotion-Aware Recommendation Engine")
    create_db_and_tables()
    logger.info("Database initialized")

    # Preload ML models (triggers cache)
    from src.services.embeddings import get_embedding_model
    from src.services.emotions import get_emotion_classifier, get_sentiment_classifier
    from src.services.content_id.taxonomy import get_taxonomy_manager
    from src.services.content_id.zero_shot import get_zero_shot_classifier
    from src.services.content_id.keywords import get_keybert_model
    from src.services.content_id.ner import get_spacy_model

    get_embedding_model()
    get_emotion_classifier()
    get_sentiment_classifier()

    logger.info("Core ML models loaded")

    # Preload classification models
    get_taxonomy_manager()
    get_zero_shot_classifier()
    get_keybert_model()
    get_spacy_model()

    logger.info("Classification models loaded")

    # Preload multimodal models (optional - may take time)
    try:
        from src.services.content_id.multimodal import get_clip_model
        get_clip_model()
        logger.info("Multimodal (CLIP) model loaded")
    except Exception as e:
        logger.warning(f"Multimodal models not loaded: {e}")


@app.on_event("shutdown")
def on_shutdown():
    """Cleanup on shutdown."""
    logger.info("Shutting down Emotion-Aware Recommendation Engine")
