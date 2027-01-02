# Romanian–English Book Recommender

A local research catalog for books, authors, genres, themes, writing style, full text, and reviews. A single Docker container runs PostgreSQL with pgvector, FastAPI, and BGE-M3.

## Run on Windows

Start Docker Desktop and run this from the repository root.

```powershell
docker compose up -d --build --wait db
```

PostgreSQL stays inside the container. Alembic applies any pending migrations before FastAPI starts. You can set `API_PORT` in `.env` if port 8080 is already in use.

Open [FastAPI docs](http://127.0.0.1:8080/docs) and choose **Try it out**. The API has no token and is for use on this machine.

| Route | What you can do |
| --- | --- |
| `GET /v1/books` | Browse books or search by title, author, or label. Filter with `author`, `year`, `lang`, `genre`, or `theme`. |
| `GET /v1/books?q=...&mode=semantic` | Find books by meaning with BGE-M3. Results include a matching excerpt. Use `lang=ro` or `lang=en` to limit the passage language. |
| `GET /v1/books/{book_id}` | Read a book's authors, year, languages, and labels. |
| `GET /v1/books/{book_id}/text` | Read a digitized text or writing sample. Choose a language with `lang`. The response marks samples with `is_excerpt`. |
| `GET /v1/books/{book_id}/links` | Browse source links and filter with `kind=reference`, `kind=text`, or `lang`. |
| `GET /v1/labels` | List every genre and theme currently used in the catalog. |
| `GET /v1/genres/{genre}/books` | Browse books in a genre and use `next_cursor` to continue. Genre names are case-insensitive. |
| `GET /v1/reviews` | Browse reviews. Use `book_id`, `lang`, or `source` to filter. Use `linked=false` to see reviews without a verified book link. |

For catalog and review pages, pass the returned `next_cursor` as `after`. Semantic search returns one ranked page. The first semantic search can take longer while BGE-M3 loads. The same pinned model revision and passage format allow the app to reuse existing vectors.

## Theme labels and embeddings from book text

After importing Romanian and English book texts, run:

```powershell
docker compose exec db gosu postgres python -m book_recommender.cli infer-themes
```

The job downloads the pinned
[multilingual mDeBERTa model](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c)
and scores a versioned bilingual theme vocabulary against representative
passages. The pinned BGE-M3 encoder embeds the passages that support those
labels. Generated profiles and catalog themes remain separately identifiable.
The confidence threshold is a pilot setting that needs evaluation on both languages.

Use `GET /v1/books/{book_id}/themes?lang=ro&include_vectors=true` to see labels,
supporting passage IDs, and the optional pooled theme vector. The endpoint
reports whether the source was an excerpt. Theme inference does not change
ranking weights.

## Similar-book recommendations

After importing texts and running the existing `embed` job, call
`GET /v1/books/{book_id}/similar?lang=ro` or send a request to
`POST /v1/recommendations`:

```json
{"liked_ids":[123,456],"excluded_ids":[789],"lang":"ro","limit":10}
```

The ranker pools actual book-passage embeddings by work and blends that ranking
with shared themes and genres. Each liked work contributes one vector regardless
of its passage count. An unreviewed work without a synopsis can be retrieved
from its passages. A work without embedded text can still match catalog labels.
The response gives the evidence that contributed to each recommendation.

Run the inventory with
`docker compose exec db python -m book_recommender.cli audit`.
Add `--summary` for terminal output. It includes a Romanian, English, and
unknown-language breakdown by review and description availability.

## LightGCN research core

Use the PostgreSQL catalog at migration `0008` or later. If the Goodreads
inputs are missing, place the UCSD mystery/thriller/crime book and review
archives under `data/goodreads`. Run these imports in order using the existing
`book-recommender import SOURCE VERSION ARTIFACT` command.

| SOURCE | ARTIFACT |
| --- | --- |
| `goodreads-catalog` | `goodreads/goodreads_books_mystery_thriller_crime.json.gz` |
| `goodreads-descriptions` | `goodreads/goodreads_books_mystery_thriller_crime.json.gz` |
| `goodreads-reviews` | `goodreads/goodreads_reviews_mystery_thriller_crime.json.gz` |
| `goodreads-interactions` | `goodreads/goodreads_reviews_mystery_thriller_crime.json.gz` |

For each import, use version `ucsd-mystery-thriller-crime-v1` and pass
`--research-use academic`. Set `--source-url` and `--terms-url` to the
[UCSD dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html).
Use `book-recommender audit` for availability and `book-recommender
lightgcn-graph` to count the Goodreads graph's readers, works and distinct positive edges.
The commands use the configured `DATABASE_URL` and `DATA_DIR`.

The model exposes sparse graph propagation and BPR loss in Python. Use
`load_graph(connection, before=cutoff)` to build a historical graph, then
construct `LightGCN(graph)`. Calling the model produces 64-dimensional reader
and work tensors. Ratings of four or five create edges. Any observed rating
excludes the work from that reader's negative samples. Books with no positive
edges have no collaborative evidence.

### Bilingual LightGCN experiments

Install the `semantic` extra for BGE-M3 and mDeBERTa. Install the `language`
extra and supply the fastText language identification model to detect language
in reviews that Goodreads leaves untagged.

```bash
book-recommender lightgcn-features 123 456 \
  --before 2017-01-01T00:00:00+00:00 \
  --language-model /path/to/lid.176.ftz > work-features.json
```

The feature command emits separate description and review embeddings and a
weighted shared content embedding. Its JSON also includes category scores,
model revisions and source references. It selects one description per
available English, Romanian or unknown language tag and up to 20 distinct
reviews across rating groups. For chronological evaluation, use the same
cutoff for `load_graph` and feature extraction. The review sample requires
both the creation date and latest known edit to precede the cutoff.
Descriptions are treated as static catalog metadata.

Pass `--liwc-en` and `--liwc-ro` with local licensed dictionaries in the
standard category/word `.dic` format. The Python adapter accepts a category
alias map so equivalent labels can be aligned across different dictionary
editions. The four sentiment scores are language-independent labels from one
multilingual model. Their accuracy requires validation in each language.

Use `book_recommender.recommender.scoring.compare_for_reader` with graph-aligned
reader and work embeddings and the historical profiles returned by
`FeatureExtractor.extract`. Pass the same weights and candidate set across
experiments. Previously observed works are excluded, and each result includes
its per-signal contributions.

| Configuration | Added signals |
| --- | --- |
| E1 | LightGCN |
| E2 | BGE-M3 descriptions and reviews |
| E3 | Literary themes |
| E4 | Review sentiment |
| E5 | Available LIWC categories |

## Book links

The `book_links` table associates source URLs with the existing book ID. Wikipedia links are references. Wikisource and Project Gutenberg links can point to a chapter or a book. A saved link can exist before any digitized text is imported locally.

Save verified links as JSONL under `data` and import them with the local CLI. Each row has `book_id`, `source`, `kind`, and `url`. For text links, add `scope` as `book` or `chapter`. Use `language` and `revision` when known.

```powershell
docker compose exec db python -m book_recommender.cli import-links research/verified-book-links.jsonl
docker compose exec db python -m book_recommender.cli seed-gutenberg-links
```

The Gutenberg command derives URLs from existing ebook IDs in the catalog. Both commands can be rerun and only add missing links.

## Metadata and imports

The local collection uses Project Gutenberg catalog records, Romanian and English ELTeC full texts, UCSD Goodreads academic research reviews, and Romanian and Italian RoIt-XMASA reviews. Goodreads reviews without supplied language labels have unknown language. RoIt-XMASA does not supply book IDs. Keep this data in the local research environment under its source terms.

Use the first-publication year where the source supplies it. The API marks an edition year as `edition`. Missing author, year, and style fields are left empty. The API combines source-supplied genres and themes with manual annotations.

Backfill metadata using the source files referenced by the existing import records. The backfill keeps existing book IDs, reviews, and texts. To annotate a book, create a UTF-8 CSV using the displayed book ID. Separate multiple labels within a column with `|`.

```csv
book_id,genres,themes,style
123,Historical Fiction,Family|Migration,Lyrical
```

Save source files and annotations in the repo's `data` directory. You can point Compose to a different directory with `DATA_ROOT` in `.env`.

```powershell
docker compose exec db python -m book_recommender.cli backfill
docker compose exec db python -m book_recommender.cli annotate /data/annotations.csv
docker compose exec db python -m book_recommender.cli --help
```

The CLI also supports synchronous dataset imports, BGE-M3 builds, and search evaluation. It keeps batch checkpoints for large existing source files. Set `TEST_DATABASE_URL` to a separate disposable PostgreSQL instance to run the test suite. Tests create and drop a uniquely named database within that instance.

Stop the app and PostgreSQL with `docker compose stop db`. The data volume persists.

## Dataset notebooks

Open the notebooks under `notebooks/texts_scrapping/` in Jupyter with a Python 3.12 kernel and start Docker Desktop. Each source has its own editable notebook. The database connection, models, and tables are in `src/book_recommender/database/`. Source parsing, acquisition, and matching live in `src/book_recommender/collection/`. Alembic migrations are in `migrations/`.

| Source | Notebook |
| --- | --- |
| Project Gutenberg writing excerpts | [Gutenberg](notebooks/texts_scrapping/01-gutenberg.ipynb) |
| Romanian Wikisource via Kaggle | [Wikisource](notebooks/texts_scrapping/02-wikisource-kaggle.ipynb) |
| Romanian Stories and Other Texts | [ROST](notebooks/texts_scrapping/03-rost.ipynb) |
| LUMRO Romanian novels | [LUMRO](notebooks/texts_scrapping/04-lumro.ipynb) |
| ELTeC Romanian and English | [ELTeC](notebooks/texts_scrapping/05-eltec.ipynb) |
| UCSD Goodreads reviews | [Goodreads](notebooks/texts_scrapping/06-goodreads.ipynb) |
| Amazon Books reviews | [Amazon Books](notebooks/texts_scrapping/07-amazon-books.ipynb) |
| PostgreSQL backup and restore | [Catalog transfer](notebooks/texts_scrapping/08-catalog-transfer.ipynb) |
| Audit Amazon–Gutenberg matches | [Matching audit](notebooks/texts_scrapping/09-amazon-gutenberg-matching.ipynb) |
| Discover Wikimedia text candidates | [Reviewed-book source discovery](notebooks/texts_scrapping/10-reviewed-books-source-discovery.ipynb) |
| Model-directed catalog search with MCP | [Multisource book search](notebooks/texts_scrapping/11-multisource-book-search.ipynb) |

Run the text notebooks before importing paired reviews. The paired review importers require a catalog work with stored passages. The Goodreads files and catalog backups are private research data. The RoIt-XMASA book reviews already in the catalog lack book IDs and remain unpaired.

## Link discovery and rights

The parallel search and rights audit are in notebooks 14 and 15. Notebook 16 prepares audited links and can import them by setting `RUN_IMPORT=True`. The API exposes each book's links at `/v1/books/{book_id}/links`, including available verification evidence. Catalog references can be restricted or have unknown rights. A Gutenberg public-domain claim applies to the US and needs review for other jurisdictions.

## Database export

PostgreSQL runs in the Compose `db` service. Its persistent volume is `nlp_book_recommendation_system_catalog-data`. Use [catalog transfer](notebooks/texts_scrapping/08-catalog-transfer.ipynb) to create a PostgreSQL custom-format backup or restore into a new database. Backups and raw datasets live under the ignored `data/` directory and can contain private research data. Do not publish them.

The public metadata manifest in `public_data/` contains source bibliographic metadata and rights claims only. It has no review text, user history, or database IDs.
