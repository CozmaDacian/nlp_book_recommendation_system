"""Add compact author, year, and annotation data to the existing catalog."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE book_details (
            work_id bigint PRIMARY KEY REFERENCES works(id) ON DELETE CASCADE,
            authors jsonb NOT NULL DEFAULT '[]'::jsonb,
            year integer,
            year_kind text,
            source text,
            annotations jsonb NOT NULL DEFAULT '{}'::jsonb,
            manual_annotations jsonb NOT NULL DEFAULT '{}'::jsonb
        )
    """)
    op.create_index("ix_book_details_year", "book_details", ["year"])


def downgrade():
    op.drop_table("book_details")
