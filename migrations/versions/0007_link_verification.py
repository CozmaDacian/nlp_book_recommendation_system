"""Store source evidence and rights checks for book links."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("book_links", sa.Column("verification", postgresql.JSONB(), nullable=True))


def downgrade():
    op.drop_column("book_links", "verification")
