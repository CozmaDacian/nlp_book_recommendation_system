from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, Column, DateTime, ForeignKey, Identity, Index, Integer,
    Numeric, Table, Text, UniqueConstraint, func,
)
from sqlalchemy.dialects.postgresql import JSONB

from ..constants import BGE_DIMENSIONS, BGE_MODEL, STYLE_DIMENSIONS

from .models import Base

metadata = Base.metadata

book_details = Table(
    "book_details", metadata,
    Column("work_id", BigInteger, ForeignKey("works.id", ondelete="CASCADE"), primary_key=True),
    Column("authors", JSONB, nullable=False, server_default="[]"),
    Column("year", Integer, index=True),
    Column("year_kind", Text),
    Column("source", Text),
    Column("annotations", JSONB, nullable=False, server_default="{}"),
    Column("manual_annotations", JSONB, nullable=False, server_default="{}"),
)

book_links = Table(
    "book_links", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("work_id", BigInteger, ForeignKey("works.id", ondelete="CASCADE"), nullable=False),
    Column("source", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("scope", Text),
    Column("language_code", Text),
    Column("url", Text, nullable=False),
    Column("revision", Text),
    Column("verification", JSONB(none_as_null=True)),
    UniqueConstraint("work_id", "url", name="uq_book_links_work_url"),
    CheckConstraint(
        "(kind = 'reference' AND scope IS NULL) OR "
        "(kind = 'text' AND scope IS NOT NULL AND scope IN ('book', 'chapter'))",
        name="ck_book_links_kind_scope",
    ),
)
Index("ix_book_links_work_id_id", book_links.c.work_id, book_links.c.id)

releases = Table(
    "source_releases", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("provider", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("artifact", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("source_url", Text, nullable=False),
    Column("terms_url", Text, nullable=False),
    Column("review_use", Text),
    Column("registered_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("provider", "version", name="uq_source_releases_provider_version"),
)

jobs = Table(
    "pipeline_jobs", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("kind", Text, nullable=False),
    Column("request_key", Text, nullable=False, unique=True),
    Column("payload", JSONB, nullable=False),
    Column("status", Text, nullable=False, index=True),
    Column("next_row", BigInteger, nullable=False),
    Column("attempts", Integer, nullable=False),
    Column("counts", JSONB, nullable=False),
    Column("available_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("lease_token", Text),
    Column("lease_until", DateTime(timezone=True)),
    Column("error", Text),
)

issues = Table(
    "import_issues", metadata,
    Column("job_id", BigInteger, ForeignKey("pipeline_jobs.id", ondelete="CASCADE"), primary_key=True),
    Column("row_number", BigInteger, primary_key=True),
    Column("external_id", Text),
    Column("reason", Text, nullable=False),
)

documents = Table(
    "text_documents", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("release_id", BigInteger, ForeignKey("source_releases.id"), nullable=False, index=True),
    Column("edition_id", BigInteger, ForeignKey("editions.id"), nullable=False, index=True),
    Column("external_id", Text, nullable=False),
    Column("language_code", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("text_sha256", Text, nullable=False),
    Column("is_excerpt", Boolean, nullable=False, server_default="false"),
    UniqueConstraint("release_id", "external_id", name="uq_text_documents_release_id_external_id"),
)

literary_profiles = Table(
    "literary_profiles", metadata,
    Column("document_id", BigInteger, ForeignKey("text_documents.id", ondelete="CASCADE"), primary_key=True),
    Column("version", Text, primary_key=True),
    Column("result", JSONB, nullable=False),
    Column("style_vector", Vector(STYLE_DIMENSIONS)),
    Column("theme_vector", Vector(BGE_DIMENSIONS)),
)

passages = Table(
    "text_passages", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("document_id", BigInteger, ForeignKey("text_documents.id", ondelete="CASCADE"), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("start_char", Integer, nullable=False),
    Column("end_char", Integer, nullable=False),
    Column("body", Text, nullable=False),
    UniqueConstraint("document_id", "ordinal", name="uq_text_passages_document_id_ordinal"),
)

reviews = Table(
    "book_reviews", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("release_id", BigInteger, ForeignKey("source_releases.id"), nullable=False),
    Column("provider", Text, nullable=False),
    Column("external_id", Text, nullable=False),
    Column("source_book_id", Text),
    Column("work_id", BigInteger, ForeignKey("works.id"), index=True),
    Column("edition_id", BigInteger, ForeignKey("editions.id")),
    Column("language_code", Text),
    Column("title", Text),
    Column("body", Text, nullable=False),
    Column("rating", Numeric(8, 3)),
    Column("reviewed_at", DateTime(timezone=True)),
    UniqueConstraint("provider", "external_id", name="uq_book_reviews_provider_external_id"),
)

builds = Table(
    "embedding_builds", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("job_id", BigInteger, ForeignKey("pipeline_jobs.id"), nullable=False, unique=True),
    Column("model", Text, nullable=False),
    Column("model_revision", Text, nullable=False),
    Column("passage_limit", BigInteger, nullable=False),
    Column("completed_at", DateTime(timezone=True)),
)

active_builds = Table(
    "active_embedding_builds", metadata,
    Column("model", Text, primary_key=True),
    Column("build_id", BigInteger, ForeignKey("embedding_builds.id"), nullable=False),
)

embeddings_bge_m3 = Table(
    "embeddings_bge_m3", metadata,
    Column("build_id", BigInteger, ForeignKey("embedding_builds.id", ondelete="CASCADE"), primary_key=True),
    Column("passage_id", BigInteger, ForeignKey("text_passages.id", ondelete="CASCADE"), primary_key=True),
    Column("embedding", Vector(BGE_DIMENSIONS), nullable=False),
)

embeddings_multilingual_e5_base = Table(
    "embeddings_multilingual_e5_base", metadata,
    Column("build_id", BigInteger, ForeignKey("embedding_builds.id", ondelete="CASCADE"), primary_key=True),
    Column("passage_id", BigInteger, ForeignKey("text_passages.id", ondelete="CASCADE"), primary_key=True),
    Column("embedding", Vector(768), nullable=False),
)

Index("ix_book_reviews_provider_book", reviews.c.provider, reviews.c.source_book_id)

vectors = {
    BGE_MODEL: embeddings_bge_m3,
}
