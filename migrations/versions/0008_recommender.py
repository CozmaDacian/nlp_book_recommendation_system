"""Add recommendation inputs, versioned reception, and work vectors."""

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE book_descriptions (
            release_id bigint NOT NULL REFERENCES source_releases(id),
            external_id text NOT NULL,
            work_id bigint NOT NULL REFERENCES works(id) ON DELETE CASCADE,
            edition_id bigint REFERENCES editions(id) ON DELETE CASCADE,
            language_code text,
            body text NOT NULL,
            display_allowed boolean NOT NULL DEFAULT false,
            PRIMARY KEY (release_id, external_id)
        )
    """)
    op.execute("CREATE INDEX ix_book_descriptions_work_id ON book_descriptions(work_id)")
    op.execute("""
        CREATE TABLE research_interactions (
            provider text NOT NULL,
            external_id text NOT NULL,
            release_id bigint NOT NULL REFERENCES source_releases(id),
            reader_id text NOT NULL,
            source_book_id text,
            work_id bigint REFERENCES works(id) ON DELETE SET NULL,
            occurred_at timestamptz,
            rating numeric(8,3) NOT NULL CHECK (rating BETWEEN 1 AND 5),
            PRIMARY KEY (provider, external_id)
        )
    """)
    op.execute("CREATE INDEX ix_research_interactions_work_id ON research_interactions(work_id)")
    op.execute("""
        CREATE TABLE review_predictions (
            review_id bigint NOT NULL REFERENCES book_reviews(id) ON DELETE CASCADE,
            text_revision text NOT NULL,
            model_version text NOT NULL,
            label text NOT NULL CHECK (label IN ('negative', 'neutral', 'positive', 'mixed')),
            PRIMARY KEY (review_id, text_revision, model_version)
        )
    """)
    op.execute("""
        CREATE TABLE work_vectors (
            job_id bigint NOT NULL REFERENCES pipeline_jobs(id) ON DELETE CASCADE,
            work_id bigint NOT NULL REFERENCES works(id) ON DELETE CASCADE,
            modality text NOT NULL CHECK (modality IN ('description', 'theme', 'passage', 'review', 'content')),
            embedding vector(1024) NOT NULL,
            PRIMARY KEY (job_id, work_id, modality)
        )
    """)


def downgrade():
    for table in ("work_vectors", "review_predictions", "research_interactions", "book_descriptions"):
        op.drop_table(table)
