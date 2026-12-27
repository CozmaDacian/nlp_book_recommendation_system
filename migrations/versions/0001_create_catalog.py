"""Create the book catalog.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op


revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "works",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("title", sa.Text(), nullable=False),
    )
    op.create_table(
        "editions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("work_id", sa.BigInteger(), sa.ForeignKey("works.id"), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("language_code", sa.String(length=35)),
        sa.Column("isbn", sa.String(length=13)),
    )
    op.create_index("ix_editions_work_id", "editions", ["work_id"])
    op.create_table(
        "work_source_identifiers",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("work_id", sa.BigInteger(), sa.ForeignKey("works.id"), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.UniqueConstraint("source", "external_id", name="uq_work_source_external_id"),
    )
    op.create_index("ix_work_source_identifiers_work_id", "work_source_identifiers", ["work_id"])
    op.create_table(
        "edition_source_identifiers",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "edition_id", sa.BigInteger(), sa.ForeignKey("editions.id"), nullable=False
        ),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.UniqueConstraint("source", "external_id", name="uq_edition_source_external_id"),
    )
    op.create_index(
        "ix_edition_source_identifiers_edition_id", "edition_source_identifiers", ["edition_id"]
    )


def downgrade() -> None:
    op.drop_table("edition_source_identifiers")
    op.drop_table("work_source_identifiers")
    op.drop_table("editions")
    op.drop_table("works")
