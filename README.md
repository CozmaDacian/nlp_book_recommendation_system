# Romanian–English Book Recommender

A local research catalog for books, authors, genres, themes, writing style, full text, and reviews. A single Docker container runs PostgreSQL with pgvector, FastAPI, and BGE-M3.

## Run on Windows

Start Docker Desktop and run this from the repository root.

```powershell
pwsh -File .\Start-Local.ps1
```

The start script builds and starts the container. PostgreSQL stays inside the container. Alembic applies any pending migrations before FastAPI starts. You can set `API_PORT` in `.env` if port 8080 is already in use.

Open [FastAPI docs](http://127.0.0.1:8080/docs) and choose **Try it out**. The API has no token and is for use on this machine.

| Route | What you can do |
| --- | --- |
| `GET /v1/books` | Browse books or search by title, author, or label. Filter with `author`, `year`, `lang`, `genre`, or `theme`. |
| `GET /v1/books?q=...&mode=semantic` | Find books by meaning with BGE-M3. Results include a matching excerpt. Use `lang=ro` or `lang=en` to limit the passage language. |
| `GET /v1/books/{book_id}` | Read a book's authors, year, languages, and labels. |
| `GET /v1/books/{book_id}/text` | Read digitized text when available. Choose a language with `lang`. |
| `GET /v1/books/{book_id}/links` | Browse source links and filter with `kind=reference`, `kind=text`, or `lang`. |
| `GET /v1/labels` | List every genre and theme currently used in the catalog. |
| `GET /v1/genres/{genre}/books` | Browse books in a genre and use `next_cursor` to continue. Genre names are case-insensitive. |
| `GET /v1/reviews` | Browse reviews. Use `book_id`, `lang`, or `source` to filter. Use `linked=false` to see reviews without a verified book link. |

For catalog and review pages, pass the returned `next_cursor` as `after`. Semantic search returns one ranked page. The first semantic search can take longer while BGE-M3 loads. The same pinned model revision and passage format allow the app to reuse existing vectors.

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

## Optional bilingual enrichment pilot

The [pilot guide](pilot/README.md) runs the local LM Studio agent with Wikipedia, Wikisource, and Project Gutenberg. It stages a test report and leaves the live catalog unchanged.

## Import approved Romanian texts from Kaggle

Download the [Romanian Wikisource Literature Corpus](https://www.kaggle.com/datasets/crischir/romanian-wikisource-literature-corpus) to `data/kaggle/`. Its rows include poems, sketches, and excerpts alongside books. The approved manifest chooses exact title and author matches and can attach a source edition to an existing book ID. Review the original text's rights and completeness before adding more entries to the manifest.

```powershell
docker compose exec -T db python -m book_recommender.kaggle_rom --help
# Run preparation with a local Python 3.12 environment. The container mounts data read-only.
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
python -m book_recommender.kaggle_rom data/kaggle/romanian-wikisource-literature-corpus.zip scripts/kaggle-rom-approved.json data/kaggle/approved-romanian-v1.jsonl
docker compose exec -T db python -m book_recommender.cli import wikisource-text kaggle-ro-2020-approved-v1 kaggle/approved-romanian-v1.jsonl --source-url https://www.kaggle.com/datasets/crischir/romanian-wikisource-literature-corpus --terms-url https://ro.wikisource.org/wiki/Wikisource:Drepturi_de_autor --research-use authorized
```

RoIt-XMASA supplies Romanian and Italian review text and star ratings. The labeled book splits lack book IDs. They remain unlinked until there is reliable evidence for a specific work. [RoIt-XMASA dataset](https://huggingface.co/datasets/avramandrei/RoIt-XMASA)

## Transfer the complete catalog

The custom-format PostgreSQL archive contains works, editions, books' full text and passages, reviews, source links, annotations, Alembic state, and the stored vectors. Keep the dump and its checksum together in private storage. The archive contains the academic-use Goodreads review dataset. It excludes the original download files and the model weights cache. Copy those folders separately if you need to repeat source imports or run entirely offline.

On the source machine, run from the repository root with the container running.

```powershell
pwsh -File .\scripts\Backup-Catalog.ps1
```

On the destination, clone or copy the repository, start Docker Desktop and run `.\Start-Local.ps1`. Copy the dump and its checksum to the destination. Restore into a fresh database and point Compose at it.

```powershell
pwsh -File .\scripts\Restore-Catalog.ps1 -BackupPath 'D:\transfer\catalog.dump'
# Set this in .env to persist the selection across sessions.
$env:CATALOG_DATABASE = 'catalog_restored'
docker compose up -d --force-recreate --wait db
```

The restore script refuses to reuse an existing database name. The original catalog stays intact. The restored catalog can reuse the saved vectors once the pinned BGE-M3 model weights are available on the destination.

## Run the literary pilot

Load the local LM Studio model as `bilingual-pilot` on port 1234. The sample and result files are private and belong under the ignored `data` folder. This run uses CPU stylometry and defers LIWC.

```powershell
New-Item -ItemType Directory -Force data/literary | Out-Null
docker compose exec -T db python -m book_recommender.literary_repository sample | Set-Content data/literary/sample.json -Encoding utf8
$env:PYTHONPATH = Join-Path (Get-Location).Path src
python scripts/Run-LiteraryPilot.py data/literary/sample.json data/literary/pilot.json
docker compose exec -T -e EMBEDDING_DEVICE=cpu -e BGE_MODEL_DIR=/data/runtime/bge-m3-5617a9f db python -m book_recommender.literary_repository persist literary/pilot.json
```

Set `BGE_MODEL_DIR` only when the pinned snapshot is present at that path. Otherwise omit the override so the encoder can use the configured model cache. Read a profile with `GET /v1/books/{book_id}/literary-profile?lang=ro&include_vectors=true`. The two vectors describe different signals. The style vector uses measured prose features from sampled passages. The theme vector encodes labels whose evidence passed the judge. An unsupported theme produces an empty vector field.
