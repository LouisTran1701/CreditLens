"""Serve only the trusted original-data artifact. No upload or persistence of files."""

import json
from collections import deque
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic

import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.diagnostics import sections
from api.runtime import trusted_path
from api.schemas import (
    EXAMPLE,
    Batch,
    BatchResult,
    Benchmark,
    Loan,
    ModelInfo,
    Prediction,
    SingleResult,
)
from src.config import BASE_DIR, MODEL_SLUG, RESULTS_DIR
from src.inference import load_artifact, score_loaded, verify_source
from src.schema import FEATURES

DIST = BASE_DIR / "frontend/dist"


def digest(path: Path):
    return sha256(path.read_bytes()).hexdigest()


def load_model(path: Path):
    bundle = load_artifact(path)
    verify_source(bundle)
    meta = bundle["metadata"]
    pipe = bundle["pipeline"]
    if (
        meta["features"] != FEATURES
        or bundle["model_slug"] != MODEL_SLUG
        or len(pipe[0].get_feature_names_out()) != 19
        or list(pipe.classes_) != [0, 1]
        or not 0 <= bundle["threshold"] <= 1
    ):
        raise ValueError("Invalid MLP artifact schema, training source or threshold")
    probe = score_loaded(pd.DataFrame([EXAMPLE]), bundle, indicators=True)
    if not probe.default_probability.between(0, 1).all():
        raise ValueError("Invalid MLP prediction")
    return bundle, ModelInfo(
        version=digest(path)[:12],
        threshold=bundle["threshold"],
        name=bundle["model_label"],
        source="Original labeled dataset",
        rows=meta["rows"],
    )


def research() -> Benchmark:
    records = {}
    models = []
    for file in sorted((RESULTS_DIR / "metrics").glob("*.json")):
        record = json.loads(file.read_text())
        records[record["model_slug"]] = record
        models.append({"name": record["model_label"], **record["test_at_opt"]})
    return Benchmark(
        source="Original research holdout · 4,000 loans",
        models=models,
        **sections(RESULTS_DIR / "insights.json", records),
        comparison=pd.read_csv(RESULTS_DIR / "refit_comparison.csv").to_dict("records"),
    )


def predict(bundle, loans: list[Loan], details: bool):
    rows = [loan.model_dump() for loan in loans]
    out = score_loaded(pd.DataFrame(rows), bundle, indicators=details)
    return [
        Prediction(
            score=score,
            label=label,
            missing=[k for k, v in row.items() if v is None],
            indicators=out.indicators.iat[i] if details else None,
        )
        for i, (row, score, label) in enumerate(
            zip(
                rows,
                out.default_probability,
                out["Predicted-Loan-Default"],
                strict=True,
            )
        )
    ]


def create_app(path: Path | None = None, *, requests_per_minute: int = 60):
    @asynccontextmanager
    async def lifespan(app):
        with trusted_path(path) as artifact:
            app.state.bundle, app.state.info = load_model(artifact)
        yield

    app = FastAPI(title="CreditLens", lifespan=lifespan)

    # Bound work across all clients on the single free worker, including direct
    # requests to Render. Do not rely on forwarding headers or store client IDs.
    recent: deque[float] = deque()

    @app.middleware("http")
    async def limit_predictions(request: Request, call_next):
        if request.method == "POST" and request.url.path.startswith("/api/predict"):
            now = monotonic()
            while recent and now - recent[0] >= 60:
                recent.popleft()
            if len(recent) >= requests_per_minute:
                return JSONResponse(
                    {"detail": "Prediction service is busy. Try again shortly."},
                    429,
                    headers={
                        "Retry-After": str(int(60 - (now - recent[0])) + 1),
                        "Cache-Control": "no-store",
                    },
                )
            recent.append(now)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # Avoid echoing the payload, especially non-finite JSON values.
        return JSONResponse(
            {
                "detail": [
                    {"loc": e["loc"], "msg": e["msg"], "type": e["type"]}
                    for e in exc.errors()
                ]
            },
            422,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    def health(response: Response) -> dict[str, bool]:
        response.headers["Cache-Control"] = "no-store"
        return {"ready": app.state.info is not None}

    @app.get("/api/model/info")
    def info() -> ModelInfo:
        return app.state.info

    @app.post("/api/predict")
    def single(loan: Loan, request: Request, response: Response) -> SingleResult:
        response.headers["Cache-Control"] = "no-store"
        return SingleResult(
            **predict(request.app.state.bundle, [loan], True)[0].model_dump(),
            version=info().version,
            threshold=info().threshold,
        )

    @app.post("/api/predict/batch")
    def batch(batch: Batch, request: Request, response: Response) -> BatchResult:
        response.headers["Cache-Control"] = "no-store"
        return BatchResult(
            results=predict(request.app.state.bundle, batch.loans, batch.indicators),
            version=info().version,
            threshold=info().threshold,
        )

    @app.get("/api/benchmark", response_model_exclude_none=True)
    def benchmark() -> Benchmark:
        return research()

    if (DIST / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"))

        @app.get("/", include_in_schema=False)
        @app.get("/simulator", include_in_schema=False)
        @app.get("/batch", include_in_schema=False)
        @app.get("/what-if", include_in_schema=False)
        @app.get("/insights", include_in_schema=False)
        def frontend():
            return FileResponse(
                DIST / "index.html", headers={"Cache-Control": "no-cache"}
            )

    return app


app = create_app()
