from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from .contracts import QualityGate
from .gate import TorchQualityGate

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}

app = FastAPI(title="KYC Capture Quality Gate", version="0.1.0")


def load_configured_gate() -> QualityGate | None:
    model_path = os.getenv("KYC_MODEL_PATH")
    return TorchQualityGate(Path(model_path)) if model_path else None


def get_gate(request: Request) -> QualityGate:
    if not hasattr(request.app.state, "gate"):
        request.app.state.gate = load_configured_gate()
    if request.app.state.gate is None:
        raise HTTPException(status_code=503, detail="KYC_MODEL_PATH is not configured")
    return request.app.state.gate


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    if not hasattr(request.app.state, "gate"):
        request.app.state.gate = load_configured_gate()
    return {"status": "ok", "model_loaded": request.app.state.gate is not None}


@app.post("/v1/analyze")
async def analyze(
    request: Request, file: Annotated[UploadFile, File()]
) -> dict[str, object]:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are accepted")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MiB")
    try:
        with Image.open(io.BytesIO(content)) as source:
            source.verify()
        with Image.open(io.BytesIO(content)) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="Invalid image") from error
    return get_gate(request).analyze(image).to_dict()

