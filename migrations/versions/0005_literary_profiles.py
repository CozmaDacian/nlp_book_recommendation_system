"""Store independently versioned literary style and theme vectors."""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "literary_profiles",
        sa.Column("document_id", sa.BigInteger(), sa.ForeignKey("text_documents.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("version", sa.Text(), primary_key=True),
        sa.Column("result", JSONB(), nullable=False),
        sa.Column("style_vector", Vector(16)),
        sa.Column("theme_vector", Vector(1024)),
    )


def downgrade():
    op.drop_table("literary_profiles")
