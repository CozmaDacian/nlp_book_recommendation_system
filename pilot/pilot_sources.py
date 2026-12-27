"""Bounded public source adapters for the bilingual pilot."""

import hashlib
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import csv
import gzip

LANGUAGES = ("ro", "en")
USER_AGENT = "BookCatalogPilot/0.1 (https://github.com/CozmaDacian/nlp_book_recommendation_system)"
GUTENBERG_MIRROR = "https://gutenberg.pglaf.org/cache/epub"
GUTENBERG_TERMS = "https://www.gutenberg.org/policy/terms_of_use"
WIKISOURCE_TERMS = "https://ro.wikisource.org/wiki/Wikisource:Drepturi_de_autor"
EXCERPT_SIZE = 520
GUTENBERG_PREFIX = 12_288
TIMEOUT = 15
_last_request = 0.0
_json_cache = {}


def compact(value):
    return " ".join(value.split())


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def get_bytes(url, *, limit, headers=None, prefix=False):
    """Fetch a bounded response, allowing one retry for temporary server errors."""
    global _last_request
    for attempt in range(2):
        wait = 0.5 - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
            with urlopen(request, timeout=TIMEOUT) as response:
                body = response.read(limit if prefix else limit + 1)
                if len(body) > limit:
                    raise ValueError("Source response exceeded the pilot size limit")
                return body, response.geturl()
        except HTTPError as error:
            retry = error.headers.get("Retry-After", "1")
            if attempt or error.code not in {429, 502, 503, 504} or not retry.isdigit() or int(retry) > 10:
                raise ValueError(f"Source returned HTTP {error.code}") from error
            time.sleep(int(retry))
        except (URLError, TimeoutError) as error:
            if attempt:
                raise ValueError(f"Source request failed ({type(error).__name__})") from error
            time.sleep(1)


def mediawiki(host, parameters):
    query = urlencode({"format": "json", "formatversion": 2, "maxlag": 5, **parameters})
    url = f"https://{host}/w/api.php?{query}"
    if url not in _json_cache:
        for attempt in range(2):
            body, _ = get_bytes(url, limit=120_000)
            result = json.loads(body)
            if "error" not in result:
                _json_cache[url] = result["query"]
                break
            if result["error"].get("code") != "maxlag" or attempt:
                raise ValueError("MediaWiki API error: " + result["error"].get("code", "unknown"))
            time.sleep(5)
    return _json_cache[url]


def wikipedia_search(language, query):
    if language not in LANGUAGES or not isinstance(query, str) or not 1 <= len(query.strip()) <= 160:
        raise ValueError("Use ro or en and a short public title or author name")
    results = mediawiki(f"{language}.wikipedia.org", {
        "action": "query", "list": "search", "srsearch": query.strip(),
        "srnamespace": 0, "srlimit": 4, "srprop": "",
    })
    return [{"page_id": row["pageid"], "title": row["title"]} for row in results["search"]]


def wikipedia_article(language, page_id):
    if language not in LANGUAGES or type(page_id) is not int or page_id < 1:
        raise ValueError("Use ro or en and a positive Wikipedia page ID")
    host = f"{language}.wikipedia.org"
    page = mediawiki(host, {
        "action": "query", "prop": "extracts|revisions|info", "pageids": page_id,
        "explaintext": 1, "exintro": 1, "exchars": EXCERPT_SIZE, "rvprop": "ids",
    })["pages"][0]
    return wiki_evidence(page, host, language, "editorial")


def wiki_evidence(page, host, language, kind):
    if page.get("missing") or "invalid" in page or not page.get("revisions"):
        raise ValueError("Source page or revision is unavailable")
    revision = page["revisions"][0]["revid"]
    body = compact(page.get("extract", ""))[:EXCERPT_SIZE]
    if not body:
        raise ValueError("Source page supplied no excerpt")
    return {
        "kind": kind, "language": language, "title": page["title"], "page_id": page["pageid"],
        "revision": str(revision), "url": f"https://{host}/w/index.php?oldid={revision}",
        "text": body, "sha256": digest(body),
    }


def wikisource_fragment(language, page_title):
    if language not in LANGUAGES or not page_title:
        raise ValueError("Supply a Romanian or English Wikisource page title")
    host = f"{language}.wikisource.org"
    page = mediawiki(host, {
        "action": "query", "prop": "extracts|revisions", "titles": page_title, "redirects": 1,
        "explaintext": 1, "exchars": EXCERPT_SIZE, "rvprop": "ids",
    })["pages"][0]
    evidence = wiki_evidence(page, host, language, "fragment")
    if len(evidence["text"].split()) < 25:
        raise ValueError("Wikisource result is too short to use as a prose fragment")
    evidence["terms_url"] = WIKISOURCE_TERMS if language == "ro" else "https://en.wikisource.org/wiki/Wikisource:Copyright_policy"
    return evidence


def wikisource_genre(language, work_title):
    """Recognize the source's explicit novels category for this pilot work."""
    if language not in LANGUAGES or not work_title:
        raise ValueError("Supply a Romanian or English Wikisource work title")
    host = f"{language}.wikisource.org"
    page = mediawiki(host, {
        "action": "query", "prop": "categories|revisions", "titles": work_title,
        "redirects": 1, "rvprop": "ids", "cllimit": 20,
    })["pages"][0]
    wanted = "Categorie:Romane" if language == "ro" else "Category:Novels"
    if page.get("missing") or not page.get("revisions"):
        return None
    category = next((row["title"] for row in page.get("categories", []) if row["title"] == wanted), None)
    if category is None:
        return None
    revision = page["revisions"][0]["revid"]
    statement = ("Categorie Wikisource pentru operă: Romane" if language == "ro"
                 else "Wikisource category for the work: Novels")
    return {
        "kind": "editorial", "language": language, "title": page["title"],
        "revision": str(revision), "page_id": page["pageid"],
        "url": f"https://{host}/w/index.php?oldid={revision}",
        "text": statement, "sha256": digest(statement),
        "declared_genre": "roman" if language == "ro" else "novel", "source_field": category,
    }


def gutenberg_metadata(catalog_path, book_id, language):
    opener = gzip.open if Path(catalog_path).suffix == ".gz" else open
    with opener(catalog_path, "rt", encoding="utf-8-sig", newline="") as stream:
        row = next((row for row in csv.DictReader(stream) if row["Text#"] == str(book_id)), None)
    codes = set(re.split(r"[,;\s]+", row["Language"])) if row else set()
    if not row or row.get("Type") != "Text" or language not in codes:
        raise ValueError("Gutenberg catalog does not verify this ebook ID and language")
    return row


def gutenberg_genre(catalog_path, book_id, language):
    row = gutenberg_metadata(catalog_path, book_id, language)
    recognized = {"Detective and mystery stories": "detective fiction"}
    subject = next((part.strip() for part in row.get("Subjects", "").split(";")
                    if part.strip() in recognized), None)
    if subject is None:
        return None
    return {
        "kind": "editorial", "language": language, "title": row["Title"],
        "ebook_id": book_id, "url": f"https://www.gutenberg.org/ebooks/{book_id}",
        "text": subject, "sha256": digest(subject),
        "declared_genre": recognized[subject], "source_field": "Gutenberg subject heading",
    }


def gutenberg_fragment(catalog_path, book_id, language):
    if language not in LANGUAGES or type(book_id) is not int or book_id <= 0:
        raise ValueError("Supply a positive Gutenberg ebook ID and ro or en")
    row = gutenberg_metadata(catalog_path, book_id, language)
    url = f"{GUTENBERG_MIRROR}/{book_id}/pg{book_id}.txt"
    prefix, final_url = get_bytes(
        url, limit=GUTENBERG_PREFIX, prefix=True,
        headers={"Range": f"bytes=0-{GUTENBERG_PREFIX - 1}", "Accept-Encoding": "identity"},
    )
    if final_url != url:
        raise ValueError("Gutenberg fragment was redirected away from the approved mirror URL")
    decoded = prefix.decode("utf-8-sig", errors="ignore")
    boundary = re.search(r"(?im)^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}", decoded)
    if not boundary:
        raise ValueError("Could not verify the Gutenberg text boundary within the bounded response")
    # Keep one prose paragraph and skip the title page, chapter headers, and contents.
    paragraphs = [compact(part) for part in re.split(r"\r?\n\s*\r?\n", decoded[boundary.end():])]
    body = next((part[:EXCERPT_SIZE] for part in paragraphs if len(part.split()) >= 36
                 and len(re.findall(r"[.!?](?:\s|$)", part)) >= 2), None)
    if not body:
        raise ValueError("No prose paragraph was found within the pilot download limit")
    return {
        "kind": "fragment", "language": language, "title": row["Title"], "author": row["Authors"],
        "ebook_id": book_id, "url": f"https://www.gutenberg.org/ebooks/{book_id}", "mirror": final_url,
        "text": body, "sha256": digest(body), "terms_url": GUTENBERG_TERMS,
        "read_bytes": len(prefix),
    }
