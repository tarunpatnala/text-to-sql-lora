"""HTTP API: a schema and a question in, a checked SQL query out. It never runs the query."""

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, StringConstraints

from .model import SqlWriter
from .sandbox import Sandbox, SqlError

log = logging.getLogger("text_to_sql")

REQUESTS = Counter("sql_requests_total", "Requests by outcome", ["outcome"])
SECONDS = Histogram(
    "sql_generation_seconds", "Time to write one query", buckets=[0.25, 0.5, 1, 2, 4, 8, 16, 30]
)
MAX_PROMPT_TOKENS = 2048
MAX_SECONDS = 30.0


class SqlRequest(BaseModel):
    ddl: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)]
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]


class SqlResponse(BaseModel):
    sql: str
    valid: bool = Field(description="One read-only query that fits the tables given")
    error: str | None
    model_version: str


def create_app(writer: SqlWriter | None = None, max_waiting: int | None = None) -> FastAPI:
    waiting = threading.BoundedSemaphore(max_waiting or int(os.environ.get("MAX_WAITING", "4")))
    one_at_a_time = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        if threads := os.environ.get("TORCH_THREADS"):
            torch.set_num_threads(int(threads))
        app.state.writer = writer or SqlWriter(os.environ.get("MODEL_DIR", "artifacts/merged"))
        yield

    app = FastAPI(title="text-to-sql", lifespan=lifespan)

    @app.post("/sql")
    def write_sql(body: SqlRequest, request: Request) -> SqlResponse:
        model: SqlWriter = request.app.state.writer
        try:
            db = Sandbox(body.ddl)
        except SqlError as error:
            REQUESTS.labels("bad_schema").inc()
            raise HTTPException(422, f"schema was not accepted: {error}") from error
        with db:
            schema = db.schema()
            if not schema:
                raise HTTPException(422, "schema has no CREATE TABLE statement")
            if model.count_tokens(schema, body.question) > MAX_PROMPT_TOKENS:
                raise HTTPException(413, f"prompt is over {MAX_PROMPT_TOKENS} tokens")
            if not waiting.acquire(blocking=False):
                REQUESTS.labels("busy").inc()
                raise HTTPException(503, "busy, try again shortly", headers={"Retry-After": "5"})
            try:
                with one_at_a_time:
                    start = time.perf_counter()
                    sql = model.write([(schema, body.question)], max_seconds=MAX_SECONDS)[0]
                    seconds = time.perf_counter() - start
            except Exception as error:
                REQUESTS.labels("error").inc()
                log.exception("generation failed")
                raise HTTPException(500, "generation failed") from error
            finally:
                waiting.release()
            try:
                db.check(sql)
                problem = None
            except SqlError as error:
                problem = str(error)

        outcome = "invalid_sql" if problem else "ok"
        REQUESTS.labels(outcome).inc()
        SECONDS.observe(seconds)
        # Schemas and questions can be confidential, so neither is logged.
        log.info(
            json.dumps(
                {
                    "event": "sql",
                    "outcome": outcome,
                    "ms": round(seconds * 1000, 1),
                    "model_version": model.version,
                }
            )
        )
        return SqlResponse(
            sql=sql, valid=problem is None, error=problem, model_version=model.version
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Answers only after the model has loaded, because startup loads it."""
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
