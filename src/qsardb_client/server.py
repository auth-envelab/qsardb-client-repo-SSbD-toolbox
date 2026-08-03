"""HTTP API that exposes accepted QsarDB client capabilities over REST.

This mirrors the ``qsardb-client`` CLI (catalogue refresh and remote
prediction) so a caller platform can integrate over HTTP instead of
shelling out to the CLI. It carries the same implementation scope as the
CLI: no SSbD scoring, hazard classification, or regulatory interpretation
is performed here.
"""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from qsardb_client.chemistry.standardize import (
    ChemistryNormalizationError,
    normalize_chemical_records,
)
from qsardb_client.export import ExportError, records_to_dataframe, records_to_dicts
from qsardb_client.io_utils import read_compounds_csv, read_models_json
from qsardb_client.predictor.catalog import PredictorCatalog, parse_predictor_catalog_html
from qsardb_client.predictor.remote import RemotePredictorClient
from qsardb_client.schemas import QsarDBModelRecord, QsarDBPredictionRecord


app = FastAPI(
    title="qsardb-client",
    description=(
        "QsarDB-native integration layer: predictor catalogue refresh and "
        "remote structure-callable predictions. Not an SSbD scoring service."
    ),
    version="0.1.0",
)

_CONTENT_TYPES = {
    "json": "application/json",
    "csv": "text/csv",
    "parquet": "application/vnd.apache.parquet",
}

_KNOWN_ERRORS = (
    OSError,
    ValueError,
    json.JSONDecodeError,
    ValidationError,
    ChemistryNormalizationError,
    ExportError,
)


class PredictJSONBody(BaseModel):
    """JSON-body equivalent of the multipart /predict inputs: one compound
    against a single model."""

    model_config = ConfigDict(extra="forbid")

    compound_id: str
    input_structure: str
    handle: str
    model_id: str
    endpoint: str
    model_type: str
    format: Literal["json", "csv", "parquet"] = "json"
    require_rdkit: bool = False
    concurrency: int = 2
    request_delay_seconds: float = 0.0
    retry_delay_seconds: float = 0.0
    retries: int = 2


def _serialize_records(
    records: list[QsarDBModelRecord] | list[QsarDBPredictionRecord],
    fmt: Literal["json", "csv", "parquet"],
) -> bytes:
    if fmt == "json":
        return json.dumps(records_to_dicts(records), indent=2).encode("utf-8")

    dataframe = records_to_dataframe(records)
    if fmt == "csv":
        return dataframe.to_csv(index=False).encode("utf-8")

    buffer = io.BytesIO()
    try:
        dataframe.to_parquet(buffer, index=False)
    except (ImportError, ValueError) as exc:
        raise ExportError(
            "Writing Parquet requires an optional pandas Parquet engine such as "
            "pyarrow or fastparquet. Install one of those engines and retry."
        ) from exc
    return buffer.getvalue()


def _file_response(payload: bytes, fmt: Literal["json", "csv", "parquet"], basename: str) -> Response:
    return Response(
        content=payload,
        media_type=_CONTENT_TYPES[fmt],
        headers={"Content-Disposition": f'attachment; filename="{basename}.{fmt}"'},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/catalog/refresh")
def catalog_refresh(
    format: Literal["json", "csv"] = Form("json"),
    html_file: Annotated[UploadFile | None, File()] = None,
) -> Response:
    """Fetch (or parse an uploaded copy of) the QsarDB predictor catalogue."""

    try:
        if html_file is not None:
            html = html_file.file.read().decode("utf-8")
            records = parse_predictor_catalog_html(html)
        else:
            records = PredictorCatalog().fetch_models()
        payload = _serialize_records(records, format)
    except _KNOWN_ERRORS as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(exc)) from exc

    return _file_response(payload, format, "models")


async def _run_predict(
    *,
    input_file: UploadFile,
    models: list[QsarDBModelRecord],
    format: Literal["json", "csv", "parquet"],
    require_rdkit: bool,
    concurrency: int,
    request_delay_seconds: float,
    retry_delay_seconds: float,
    retries: int,
) -> Response:
    try:
        compound_rows = read_compounds_csv(io.BytesIO(await input_file.read()))
    except _KNOWN_ERRORS as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(exc)) from exc

    return await _run_predict_records(
        compounds=compound_rows,
        models=models,
        format=format,
        require_rdkit=require_rdkit,
        concurrency=concurrency,
        request_delay_seconds=request_delay_seconds,
        retry_delay_seconds=retry_delay_seconds,
        retries=retries,
    )


async def _run_predict_records(
    *,
    compounds: list[dict[str, str]],
    models: list[QsarDBModelRecord],
    format: Literal["json", "csv", "parquet"],
    require_rdkit: bool,
    concurrency: int,
    request_delay_seconds: float,
    retry_delay_seconds: float,
    retries: int,
) -> Response:
    try:
        chemicals = normalize_chemical_records(compounds, require_rdkit=require_rdkit)

        async with RemotePredictorClient(
            retries=retries,
            retry_delay_seconds=retry_delay_seconds,
            request_delay_seconds=request_delay_seconds,
            concurrency=concurrency,
        ) as predictor:
            predictions = await predictor.predict_many(chemicals, models)

        payload = _serialize_records(predictions, format)
    except _KNOWN_ERRORS as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(exc)) from exc

    return _file_response(payload, format, "predictions")


def _parse_form_int(form, name: str, default: int) -> int:
    raw = form.get(name)
    if raw is None:
        return default
    try:
        return int(str(raw))
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail=f"Invalid value for {name}"
        ) from exc


def _parse_form_float(form, name: str, default: float) -> float:
    raw = form.get(name)
    if raw is None:
        return default
    try:
        return float(str(raw))
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail=f"Invalid value for {name}"
        ) from exc


def _parse_form_bool(form, name: str, default: bool) -> bool:
    raw = form.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


async def _predict_multipart(request: Request) -> Response:
    """Legacy multipart/form-data path: an uploaded compounds CSV against a
    single model, matching the CLI's `predict` command."""

    form = await request.form()

    input_file = form.get("input")
    if not isinstance(input_file, StarletteUploadFile):
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail="Missing file field: input"
        )

    required_fields: dict[str, str] = {}
    for name in ("handle", "model_id", "endpoint", "model_type"):
        value = form.get(name)
        if value is None or isinstance(value, StarletteUploadFile):
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail=f"Missing field: {name}"
            )
        required_fields[name] = str(value)

    format_value = str(form.get("format", "json"))
    if format_value not in ("json", "csv", "parquet"):
        raise HTTPException(status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail="Invalid format")

    try:
        model = QsarDBModelRecord(**required_fields)
    except _KNOWN_ERRORS as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(exc)) from exc

    return await _run_predict(
        input_file=input_file,
        models=[model],
        format=format_value,  # type: ignore[arg-type]
        require_rdkit=_parse_form_bool(form, "require_rdkit", False),
        concurrency=_parse_form_int(form, "concurrency", 2),
        request_delay_seconds=_parse_form_float(form, "request_delay_seconds", 0.0),
        retry_delay_seconds=_parse_form_float(form, "retry_delay_seconds", 0.0),
        retries=_parse_form_int(form, "retries", 2),
    )


@app.post("/predict")
async def predict(request: Request) -> Response:
    """Run a remote QsarDB prediction for one compound against a single model.

    Accepts either a JSON body (`compound_id`, `input_structure`, `handle`,
    `model_id`, `endpoint`, `model_type`) or the legacy multipart/form-data
    upload (a compounds CSV plus model fields), selected by the request's
    Content-Type.
    """

    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("application/json"):
        return await _predict_multipart(request)

    try:
        body = await request.json()
        payload = PredictJSONBody.model_validate(body)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    try:
        model = QsarDBModelRecord(
            handle=payload.handle,
            model_id=payload.model_id,
            endpoint=payload.endpoint,
            model_type=payload.model_type,
        )
    except _KNOWN_ERRORS as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(exc)) from exc

    return await _run_predict_records(
        compounds=[{"compound_id": payload.compound_id, "input_structure": payload.input_structure}],
        models=[model],
        format=payload.format,
        require_rdkit=payload.require_rdkit,
        concurrency=payload.concurrency,
        request_delay_seconds=payload.request_delay_seconds,
        retry_delay_seconds=payload.retry_delay_seconds,
        retries=payload.retries,
    )


@app.post("/predict/batch")
async def predict_batch(
    input: Annotated[UploadFile, File(description="Compounds CSV: compound_id,input_structure")],
    models: Annotated[UploadFile, File(description="Predictor models JSON array")],
    format: Literal["json", "csv", "parquet"] = Form("json"),
    require_rdkit: bool = Form(False),
    concurrency: int = Form(2),
    request_delay_seconds: float = Form(0.0),
    retry_delay_seconds: float = Form(0.0),
    retries: int = Form(2),
) -> Response:
    """Run remote QsarDB predictions for uploaded compounds against many models."""

    try:
        model_records = read_models_json(io.BytesIO(await models.read()))
    except _KNOWN_ERRORS as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(exc)) from exc

    return await _run_predict(
        input_file=input,
        models=model_records,
        format=format,
        require_rdkit=require_rdkit,
        concurrency=concurrency,
        request_delay_seconds=request_delay_seconds,
        retry_delay_seconds=retry_delay_seconds,
        retries=retries,
    )


def run() -> None:
    """Entry point for the ``qsardb-client-server`` console script."""

    import os

    import uvicorn

    uvicorn.run(
        "qsardb_client.server:app",
        host=os.environ.get("QSARDB_SERVER_HOST", "0.0.0.0"),
        port=int(os.environ.get("QSARDB_SERVER_PORT", "8000")),
    )


if __name__ == "__main__":
    run()
