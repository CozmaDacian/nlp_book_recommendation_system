"""Database tables introduced by the work recommendation pipeline."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, Column, DateTime, ForeignKey, Numeric, Table, Text,
)

from ..constants import BGE_DIMENSIONS
from .platform import metadata

descriptions = Table(
    "book_descriptions", metadata,
    Column("release_id", BigInteger, ForeignKey("source_releases.id"), primary_key=True),
    Column("external_id", Text, primary_key=True),
    Column("work_id", BigInteger, ForeignKey("works.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("edition_id", BigInteger, ForeignKey("editions.id", ondelete="CASCADE")),
    Column("language_code", Text),
    Column("body", Text, nullable=False),
    Column("display_allowed", Boolean, nullable=False, server_default="false"),
)

interactions = Table(
    "research_interactions", metadata,
    Column("provider", Text, primary_key=True),
    Column("external_id", Text, primary_key=True),
    Column("release_id", BigInteger, ForeignKey("source_releases.id"), nullable=False),
    Column("reader_id", Text, nullable=False),
    Column("source_book_id", Text),
    Column("work_id", BigInteger, ForeignKey("works.id", ondelete="SET NULL"), index=True),
    Column("occurred_at", DateTime(timezone=True)),
    Column("rating", Numeric(8, 3), nullable=False),
    CheckConstraint("rating BETWEEN 1 AND 5"),
)

predictions = Table(
    "review_predictions", metadata,
    Column("review_id", BigInteger, ForeignKey("book_reviews.id", ondelete="CASCADE"), primary_key=True),
    Column("text_revision", Text, primary_key=True),
    Column("model_version", Text, primary_key=True),
    Column("label", Text, nullable=False),
    CheckConstraint("label IN ('negative', 'neutral', 'positive', 'mixed')"),
)

work_vectors = Table(
    "work_vectors", metadata,
    Column("job_id", BigInteger, ForeignKey("pipeline_jobs.id", ondelete="CASCADE"), primary_key=True),
    Column("work_id", BigInteger, ForeignKey("works.id", ondelete="CASCADE"), primary_key=True),
    Column("modality", Text, primary_key=True),
    Column("embedding", Vector(BGE_DIMENSIONS), nullable=False),
    CheckConstraint("modality IN ('description', 'theme', 'passage', 'review', 'content')"),
)
