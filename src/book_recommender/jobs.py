
"""Durable job claims and transactional checkpoints."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import Event, Thread
from uuid import uuid4

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from .constants import JOB_LEASE as LEASE, MAX_JOB_ATTEMPTS as MAX_ATTEMPTS
from .database.platform import jobs


class LostClaim(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc)


def enqueue(conn, kind, payload, request_key):
    stmt = insert(jobs).values(
        kind=kind, payload=payload, request_key=request_key,
        status="queued", attempts=0, next_row=0, counts={},
    ).on_conflict_do_nothing(index_elements=[jobs.c.request_key])
    conn.execute(stmt)
    return conn.execute(
        select(jobs).where(jobs.c.request_key == request_key)
    ).mappings().one()


def claim(engine, kinds, *, job_id=None):
    with engine.begin() as conn:
        current = conn.execute(select(func.clock_timestamp())).scalar_one()
        scope = jobs.c.kind.in_(kinds)
        if job_id is not None:
            scope = and_(scope, jobs.c.id == job_id)
        conn.execute(update(jobs).where(
            scope, jobs.c.status == "running",
            jobs.c.lease_until <= current, jobs.c.attempts >= MAX_ATTEMPTS,
        ).values(status="failed", lease_token=None, lease_until=None, error="Worker lease expired"))
        candidate = conn.execute(select(jobs).where(
            scope, jobs.c.attempts < MAX_ATTEMPTS,
            or_(
                and_(jobs.c.status == "queued", jobs.c.available_at <= current),
                and_(jobs.c.status == "running", jobs.c.lease_until <= current),
            ),
        ).order_by(jobs.c.id).limit(1).with_for_update(skip_locked=True)).mappings().first()
        if candidate is None:
            return None
        return conn.execute(update(jobs).where(jobs.c.id == candidate.id).values(
            status="running", lease_token=uuid4().hex, lease_until=current + LEASE,
            attempts=candidate.attempts + 1, error=None,
        ).returning(*jobs.c)).mappings().one()


def owns(job):
    return and_(
        jobs.c.id == job.id,
        jobs.c.status == "running",
        jobs.c.lease_token == job.lease_token,
        jobs.c.lease_until > now(),
    )


def lock_claim(conn, job):
    if conn.execute(
        select(jobs.c.id).where(owns(job)).with_for_update()
    ).scalar_one_or_none() is None:
        raise LostClaim(f"Job {job.id} is no longer claimed by this worker")


def checkpoint(conn, job, next_row, counts):
    result = conn.execute(update(jobs).where(owns(job)).values(
        next_row=next_row, counts=counts, lease_until=now() + LEASE
    ))
    if result.rowcount != 1:
        raise LostClaim(f"Job {job.id} lost its claim before checkpoint")


def finish(conn, job):
    lock_claim(conn, job)
    conn.execute(update(jobs).where(jobs.c.id == job.id).values(
        status="succeeded", lease_token=None, lease_until=None, error=None
    ))


def fail(engine, job, message, retryable=False):
    retry = retryable and job.attempts < MAX_ATTEMPTS
    with engine.begin() as conn:
        conn.execute(update(jobs).where(owns(job)).values(
            status="queued" if retry else "failed",
            error=message, lease_token=None, lease_until=None,
            available_at=now() + timedelta(seconds=2 ** job.attempts),
        ))


@contextmanager
def heartbeat(engine, job):
    stop = Event()

    def renew():
        while not stop.wait(45):
            try:
                with engine.begin() as conn:
                    result = conn.execute(update(jobs).where(owns(job)).values(
                        lease_until=now() + LEASE
                    ))
                    if result.rowcount != 1:
                        return
            except Exception:
                # The worker must still pass the lease check before any commit.
                continue

    thread = Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
