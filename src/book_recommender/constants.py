"""Shared fixed values for the local book recommender."""

from datetime import timedelta

PAGE_SIZE = 25
MAX_PAGE_SIZE = 100
MAX_QUERY_LENGTH = 2_000
SOURCE_BATCH_SIZE = 200
PASSAGE_WORDS = 240
PASSAGE_STEP_WORDS = 200
JOB_LEASE = timedelta(minutes=5)
MAX_JOB_ATTEMPTS = 4
REVIEW_USES = ("academic", "authorized")
LOCAL_HOSTS = ("127.0.0.1", "localhost")
LANGUAGE_ALIASES = {"rum": "ro", "ron": "ro", "eng": "en", "ita": "it"}
TEI_NAMESPACE = {"t": "http://www.tei-c.org/ns/1.0"}
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
CATALOG_LABEL_FIELDS = ("genres", "themes")
BOOK_LABEL_FIELDS = (*CATALOG_LABEL_FIELDS, "style")
BOOK_LINK_KINDS = ("reference", "text")
BOOK_TEXT_LINK_SCOPES = ("book", "chapter")
GUTENBERG_EBOOK_URL = "https://www.gutenberg.org/ebooks/"
GOODREADS_GENRES = {
    "crime": "Crime",
    "historical-fiction": "Historical Fiction",
    "mystery": "Mystery",
    "poetry": "Poetry",
    "thriller": "Thriller",
    "suspense": "Suspense",
}

BGE_MODEL = "bge-m3"
BGE_REPOSITORY = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_DIMENSIONS = 1024
BGE_MAX_TOKENS = 8192
EMBEDDING_BATCH_SIZE = 8
PREPROCESSING_VERSION = "passage-v1"

LITERARY_PROFILE_VERSION = "literary-pilot-v1"
STYLE_DIMENSIONS = 16
