#!/usr/bin/env bash
set -euo pipefail

db_pid=
api_pid=
cleanup() {
    if [[ -n "$api_pid" ]]; then kill -TERM "$api_pid" 2>/dev/null || true; fi
    if [[ -n "$db_pid" ]]; then kill -INT "$db_pid" 2>/dev/null || true; fi
    wait || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

docker-entrypoint.sh postgres -c listen_addresses=127.0.0.1 &
db_pid=$!
until pg_isready -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -q; do
    kill -0 "$db_pid"
    sleep 1
done

install -d -o postgres -g postgres /model-cache
if [[ -f /data/runtime/bge-m3-5617a9f/pytorch_model.bin ]]; then
    export BGE_MODEL_DIR=/data/runtime/bge-m3-5617a9f
fi
gosu postgres python -m alembic upgrade head
gosu postgres python -m uvicorn book_recommender.api:app --host 0.0.0.0 --port 8080 &
api_pid=$!
wait -n "$db_pid" "$api_pid"
