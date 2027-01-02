"""Read-only inventory of a migrated catalog and its training inputs."""

from sqlalchemy import text


def collect_audit(conn):
    totals = conn.execute(text("""
        SELECT (SELECT count(*) FROM works) AS works,
               (SELECT count(*) FROM editions) AS editions,
               (SELECT count(*) FROM book_reviews WHERE work_id IS NOT NULL) AS linked_reviews,
               (SELECT count(*) FROM book_reviews WHERE work_id IS NULL) AS unlinked_reviews,
               (SELECT count(*) FROM book_descriptions) AS descriptions,
               (SELECT count(*) FROM text_passages) AS passages,
               (SELECT count(*) FROM import_issues) AS import_issues,
               (SELECT count(*) FROM embeddings_bge_m3 e JOIN active_embedding_builds b
                ON b.build_id=e.build_id WHERE b.model='bge-m3') AS active_passage_embeddings
    """)).mappings().one()
    coverage = conn.execute(text("""
        WITH languages AS (
            SELECT DISTINCT w.id, coalesce(e.language_code, 'und') AS lang
            FROM works w LEFT JOIN editions e ON e.work_id=w.id
        ), flags AS (
            SELECT l.lang, l.id,
                   EXISTS (SELECT FROM book_reviews r WHERE r.work_id=l.id) AS reviews,
                   EXISTS (SELECT FROM book_descriptions d WHERE d.work_id=l.id) AS descriptions,
                   EXISTS (SELECT FROM editions e JOIN text_documents d ON d.edition_id=e.id
                       JOIN text_passages p ON p.document_id=d.id WHERE e.work_id=l.id) AS passages,
                   EXISTS (SELECT FROM book_details d WHERE d.work_id=l.id AND
                       (jsonb_path_exists(d.annotations, '$.*.themes[*]') OR
                        jsonb_path_exists(d.manual_annotations, '$.themes[*]'))) AS themes,
                   EXISTS (SELECT FROM research_interactions i WHERE i.work_id=l.id
                       AND i.occurred_at IS NOT NULL AND i.rating>=4) AS graph
            FROM languages l
        ), groups AS (
            SELECT lang, reviews, descriptions, count(*) AS works,
                   count(*) FILTER (WHERE passages) AS with_passages,
                   count(*) FILTER (WHERE themes) AS with_themes,
                   count(*) FILTER (WHERE graph) AS with_graph_edges
            FROM flags GROUP BY lang, reviews, descriptions
        ), axes AS (
            SELECT lang, r.present AS reviews, d.present AS descriptions
            FROM (SELECT lang FROM languages UNION SELECT unnest(ARRAY['ro','en','und'])) langs
            CROSS JOIN (VALUES (true),(false)) r(present)
            CROSS JOIN (VALUES (true),(false)) d(present)
        )
        SELECT axes.*, coalesce(g.works,0) AS works, coalesce(g.with_passages,0) AS with_passages,
               coalesce(g.with_themes,0) AS with_themes, coalesce(g.with_graph_edges,0) AS with_graph_edges
        FROM axes LEFT JOIN groups g USING (lang,reviews,descriptions) ORDER BY 1,2,3
    """)).mappings()
    interaction = conn.execute(text("""
        SELECT count(*) AS rows, count(work_id) AS mapped, count(occurred_at) AS dated,
               count(*) FILTER (WHERE work_id IS NOT NULL AND occurred_at IS NOT NULL
                    AND rating>=4) AS dated_positive,
               count(*) FILTER (WHERE work_id IS NOT NULL AND occurred_at IS NOT NULL) -
                   count(DISTINCT (provider,reader_id,work_id,occurred_at,rating)) FILTER
                   (WHERE work_id IS NOT NULL AND occurred_at IS NOT NULL) AS duplicate_events,
               count(DISTINCT work_id) FILTER (
                   WHERE occurred_at IS NOT NULL AND rating>=4) AS works_with_positive_edges,
               count(DISTINCT (provider, reader_id, work_id)) FILTER (
                   WHERE work_id IS NOT NULL AND occurred_at IS NOT NULL
                   AND rating>=4) AS distinct_positive_pairs,
               (SELECT count(*) FROM (
                   SELECT provider, reader_id FROM research_interactions
                   WHERE work_id IS NOT NULL AND occurred_at IS NOT NULL AND rating>=4
                   GROUP BY provider, reader_id HAVING count(DISTINCT work_id)>1
               ) repeat) AS repeat_readers
        FROM research_interactions
    """)).mappings().one()
    return {
        "migration": conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one(),
        "totals": dict(totals), "coverage": [dict(row) for row in coverage],
        "interactions": dict(interaction),
        "releases": [dict(row) for row in conn.execute(text(
            "SELECT id,provider,version,artifact,sha256 FROM source_releases ORDER BY id"
        )).mappings()],
        "active_embeddings": [dict(row) for row in conn.execute(text("""
            SELECT a.model,b.id AS build_id,b.model_revision
            FROM active_embedding_builds a JOIN embedding_builds b ON b.id=a.build_id ORDER BY a.model
        """)).mappings()],
    }


def audit_summary(report):
    totals = report["totals"]
    lines = [f"Catalog schema {report['migration']}",
             f"{totals['works']} works, {totals['editions']} editions, {totals['descriptions']} descriptions",
             f"{totals['linked_reviews']} linked reviews, {totals['unlinked_reviews']} unlinked reviews",
             f"{totals['passages']} passages, {totals['active_passage_embeddings']} active passage vectors"]
    edges = report["interactions"]
    lines.append(f"{edges['distinct_positive_pairs']} distinct dated positive reader–work pairs"
                 f" across {edges['works_with_positive_edges']} works")
    for lang in ("ro", "en", "und"):
        rows = [row for row in report["coverage"] if row["lang"] == lang]
        lines.append(f"{lang}: {sum(r['works'] for r in rows)} works; "
                     f"{sum(r['with_graph_edges'] for r in rows)} with dated positive edges")
    return "\n".join(lines)
