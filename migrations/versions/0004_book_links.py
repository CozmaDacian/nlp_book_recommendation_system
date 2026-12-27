"""Store source links separately from digitized book text."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "book_links",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("work_id", sa.BigInteger(), sa.ForeignKey("works.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("scope", sa.Text()),
        sa.Column("language_code", sa.Text()),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("revision", sa.Text()),
        sa.UniqueConstraint("work_id", "url", name="uq_book_links_work_url"),
        sa.CheckConstraint(
            "(kind = 'reference' AND scope IS NULL) OR "
            "(kind = 'text' AND scope IS NOT NULL AND scope IN ('book', 'chapter'))",
            name="ck_book_links_kind_scope",
        ),
    )
    op.create_index("ix_book_links_work_id_id", "book_links", ["work_id", "id"])


def downgrade():
    op.drop_table("book_links")
