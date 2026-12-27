# Bilingual text and metadata pilot

This pilot runs on Windows alongside the existing catalog container. It reads book metadata from localhost, uses the local model in LM Studio, and connects to a read-only Wikipedia MCP server over stdio. Its only output is a local report. It has no database write client and does not change the FastAPI schema, review links, or vector index.

## Run the pilot

Run these commands from the repository root with Docker Desktop and LM Studio available. The tested project-local Python uses only the standard library for this workflow. A standard Python 3.12 installation also works.

```powershell
lms load qwen3.5-4b --identifier bilingual-pilot --context-length 8192 --gpu max --yes
lms server start --port 1234
$python = '.\data\runtime\python-official\python.exe'
& $python -m unittest discover -s .\pilot -p test_pilot.py
& $python .\pilot\run_pilot.py --gutenberg-catalog .\data\gutenberg\pg_catalog.csv.gz --output .\data\bilingual-pilot.json
```

Use the already running LM Studio server if one is available on localhost. To use a different loaded model, pass its identifier as `--model`. If LM Studio uses API authentication, pass the token in the `LM_API_TOKEN` environment variable. The runner launches its MCP subprocess automatically and hands supported Wikipedia tool calls to it. It records when a bounded deterministic lookup is needed as a fallback. The same server can be configured manually as a stdio MCP in LM Studio with the Python executable and the absolute path to `pilot/wikipedia_mcp.py`.

## Test boundaries

- The sample has two live book cases and six synthetic cases. The synthetic review themes stay at suggestion status. Only book and author metadata goes to Wikipedia. Local model input and report results stay on the machine.
- Wikipedia provides short editorial evidence. Romanian Wikisource provides a bounded chapter extract. Project Gutenberg uses the existing CSV catalog and reads up to 12 KB from an official mirror to find one short paragraph. Both actual text results stay marked as fragments. A synthetic fixture tests complete chapter assembly.
- Title, author, language, and the chosen source edition are checked for the two curated live cases. Candidate discovery or approval for the rest of the catalog is outside this pilot. Explicit source genre headings are eligible proposals alongside model-generated labels. The judge rejects unmatched evidence quotes, allows abstention, and separates confidence scores from reader ratings.
- The JSON records source links, revisions or hashes, matching evidence IDs, and label scores. It omits review and excerpt bodies.
