"""
Database session management.
Provides SQLModel engine and session factory.
"""
from sqlmodel import create_engine, Session, SQLModel
from src.config import get_settings

settings = get_settings()

# Create engine
# For PostgreSQL: use pool_pre_ping to handle disconnects
# For SQLite: connect_args needed for thread safety
connect_args = {"check_same_thread": False} if "sqlite" in settings.database_url else {}
engine = create_engine(
    settings.database_url,
    echo=settings.app_env == "dev",
    connect_args=connect_args,
)


def create_db_and_tables():
    """Create all tables defined in models."""
    SQLModel.metadata.create_all(engine)


def get_session():
    """Dependency for FastAPI to get database session."""
    with Session(engine) as session:
        yield session
