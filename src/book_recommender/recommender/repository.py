"""Read-only PostgreSQL inputs for the collaborative model."""

from collections.abc import Iterator
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.engine import Connection

from ..database.models import Edition, EditionSourceIdentifier
from ..database.recommendations import interactions
from .graph import Graph, Interaction, build_graph


def read_interactions(
    conn: Connection, *, before: datetime | None = None, provider: str = "goodreads"
) -> Iterator[Interaction]:
    statement = select(
        interactions.c.provider, interactions.c.reader_id, interactions.c.work_id,
        interactions.c.occurred_at, interactions.c.rating,
    ).where(
        interactions.c.provider == provider,
        interactions.c.work_id.is_not(None),
        interactions.c.occurred_at.is_not(None),
    )
    if before is not None:
        if before.utcoffset() is None:
            raise ValueError("Expected a timezone-aware cutoff")
        statement = statement.where(interactions.c.occurred_at < before)
    with conn.execute(statement.execution_options(yield_per=10_000)) as rows:
        for provider, reader, work, occurred, rating in rows:
            yield Interaction((provider, reader), work, occurred, float(rating))


def load_graph(
    conn: Connection, *, before: datetime | None = None, provider: str = "goodreads"
) -> Graph:
    catalog = select(Edition.work_id).join(
        EditionSourceIdentifier, EditionSourceIdentifier.edition_id == Edition.id
    ).where(EditionSourceIdentifier.source == provider).distinct()
    works = conn.scalars(catalog).all()
    return build_graph(read_interactions(conn, before=before, provider=provider), works)


def read_evidence(
    conn: Connection, work_id: int, *, before: datetime | None = None, review_limit: int = 20,
):
    """Load stable, distinct Goodreads text samples for a single work."""
    from sqlalchemy import func

    from ..database.platform import releases, reviews
    from ..database.recommendations import descriptions
    from .features import Evidence
    from .linguistic import normalize_language

    if before is not None and before.utcoffset() is None:
        raise ValueError("Expected a timezone-aware cutoff")

    if not 0 <= review_limit <= 20:
        raise ValueError("Expected a review limit between 0 and 20")

    synopses = conn.execute(select(
        descriptions.c.release_id, descriptions.c.external_id, descriptions.c.language_code, descriptions.c.body
    ).join(releases, releases.c.id == descriptions.c.release_id).where(
        descriptions.c.work_id == work_id, releases.c.provider == "goodreads-descriptions"
    ).order_by(descriptions.c.release_id.desc(), func.length(descriptions.c.body).desc(),
               descriptions.c.external_id))

    statement = select(
        reviews.c.id, reviews.c.language_code, reviews.c.body, reviews.c.rating,
    ).where(reviews.c.work_id == work_id, reviews.c.provider == "goodreads")
    if before is not None:
        statement = statement.join(interactions, (
            (interactions.c.provider == reviews.c.provider)
            & (interactions.c.external_id == reviews.c.external_id)
        )).where(reviews.c.reviewed_at < before, interactions.c.occurred_at < before)
    distinct = statement.distinct(reviews.c.body).order_by(reviews.c.body, reviews.c.id).subquery()
    # Cycle through rating buckets so the sample can include contrasting reception.
    ordered = select(
        distinct,
        func.row_number().over(
            partition_by=distinct.c.rating,
            order_by=(func.length(distinct.c.body).desc(), distinct.c.id),
        ).label("position"),
    ).subquery()
    sample = conn.execute(select(ordered).order_by(
        ordered.c.position, ordered.c.rating.desc().nulls_last(), ordered.c.id
    ).limit(review_limit))
    evidence = []
    languages = set()
    for synopsis in synopses:
        language = normalize_language(synopsis.language_code)
        if language in {"ro", "en", "und"} and language not in languages:
            languages.add(language)
            evidence.append(Evidence("description", f"{synopsis.release_id}:{synopsis.external_id}",
                                     language, synopsis.body))
    evidence.extend(Evidence("review", str(row.id), row.language_code or "und", row.body) for row in sample)
    return evidence
