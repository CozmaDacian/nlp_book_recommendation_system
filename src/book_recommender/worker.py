
import logging

from sqlalchemy.exc import OperationalError

from .constants import EMBEDDING_BATCH_SIZE
from .embeddings import EmbeddingServiceError, run_build
from .ingest import run_import
from .jobs import LostClaim, claim, fail, heartbeat
from .themes import ThemeClassifier, run_themes

log = logging.getLogger(__name__)


def process_one(engine, embedder, *, kinds=("import", "embed", "themes"), batch_size=EMBEDDING_BATCH_SIZE,
                job_id=None, theme_classifier=None):
    job = claim(engine, kinds, job_id=job_id)
    if job is None:
        return False
    log.info("Started %s job %s, attempt %s", job.kind, job.id, job.attempts)
    try:
        with heartbeat(engine, job):
            if job.kind == "import":
                run_import(engine, job)
            elif job.kind == "themes":
                run_themes(engine, job, embedder, theme_classifier or ThemeClassifier())
            else:
                run_build(engine, job, embedder, batch_size)
        log.info("Completed job %s", job.id)
    except LostClaim:
        log.warning("Lost job %s; another worker can resume at the last checkpoint", job.id)
    except (EmbeddingServiceError, OperationalError):
        log.warning("Transient failure in job %s", job.id)
        fail(engine, job, "Database or embedding service unavailable", retryable=True)
    except Exception as error:
        log.error("Job %s failed (%s)", job.id, type(error).__name__)
        message = str(error) if isinstance(error, ValueError) else type(error).__name__
        fail(engine, job, message)
    return True
