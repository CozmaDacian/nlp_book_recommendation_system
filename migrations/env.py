
from os import environ

from alembic import context

from book_recommender.db.database import create_database_engine
from book_recommender.db.platform import metadata


def run_migrations() -> None:
    if context.is_offline_mode():
        context.configure(
            url=environ["DATABASE_URL"],
            target_metadata=metadata,
            literal_binds=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_database_engine()
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
