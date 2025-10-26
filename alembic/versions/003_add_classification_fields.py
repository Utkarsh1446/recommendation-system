"""Add classification fields to content_metadata

Revision ID: 003
Revises: 002
Create Date: 2025-01-26

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '003'
down_revision = '002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add classification and content understanding fields to content_metadata."""

    # Determine if we're using PostgreSQL or SQLite
    bind = op.get_bind()
    dialect_name = bind.dialect.name

    # Use appropriate JSON type
    if dialect_name == 'postgresql':
        json_type = postgresql.JSONB
    else:
        json_type = sa.JSON

    # Add classification fields
    op.add_column('content_metadata', sa.Column('categories', json_type, nullable=True))
    op.add_column('content_metadata', sa.Column('topics', json_type, nullable=True))
    op.add_column('content_metadata', sa.Column('keywords', json_type, nullable=True))
    op.add_column('content_metadata', sa.Column('entities', json_type, nullable=True))
    op.add_column('content_metadata', sa.Column('entity_tags', json_type, nullable=True))

    # Add language and quality fields
    op.add_column('content_metadata', sa.Column('language', sa.String(), nullable=True))
    op.add_column('content_metadata', sa.Column('quality_score', sa.Float(), nullable=True))
    op.add_column('content_metadata', sa.Column('toxicity_score', sa.Float(), nullable=True))
    op.add_column('content_metadata', sa.Column('spam_score', sa.Float(), nullable=True))
    op.add_column('content_metadata', sa.Column('nsfw_score', sa.Float(), nullable=True))
    op.add_column('content_metadata', sa.Column('has_pii', sa.Boolean(), nullable=True))
    op.add_column('content_metadata', sa.Column('quality_flags', json_type, nullable=True))
    op.add_column('content_metadata', sa.Column('readability', json_type, nullable=True))

    # Set defaults for existing rows
    op.execute("""
        UPDATE content_metadata
        SET
            categories = '[]',
            topics = '[]',
            keywords = '[]',
            entities = '{}',
            entity_tags = '[]',
            language = 'en',
            quality_score = 0.5,
            toxicity_score = 0.0,
            spam_score = 0.0,
            nsfw_score = 0.0,
            has_pii = false,
            quality_flags = '[]',
            readability = '{}'
        WHERE categories IS NULL
    """)


def downgrade() -> None:
    """Remove classification fields."""

    op.drop_column('content_metadata', 'readability')
    op.drop_column('content_metadata', 'quality_flags')
    op.drop_column('content_metadata', 'has_pii')
    op.drop_column('content_metadata', 'nsfw_score')
    op.drop_column('content_metadata', 'spam_score')
    op.drop_column('content_metadata', 'toxicity_score')
    op.drop_column('content_metadata', 'quality_score')
    op.drop_column('content_metadata', 'language')
    op.drop_column('content_metadata', 'entity_tags')
    op.drop_column('content_metadata', 'entities')
    op.drop_column('content_metadata', 'keywords')
    op.drop_column('content_metadata', 'topics')
    op.drop_column('content_metadata', 'categories')
