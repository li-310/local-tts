import re
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from tts_service import TTSError, TTSService, _safe_unlink

app = FastAPI(title="Local TTS")
service = TTSService()

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class TTSRequest(BaseModel):
    text: str
    speaker: str | None = None
    language: str | None = None
    instruct: str | None = Field(default=None, max_length=500)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=200)
    repetition_penalty: float | None = Field(default=None, ge=0.1, le=3.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)


def _get_request_id(request: Request) -> str:
    request_id = request.headers.get("x-request-id", "").strip()
    if request_id and _REQUEST_ID_RE.match(request_id):
        return request_id
    return uuid.uuid4().hex


def _http_error(
    error: TTSError,
    request_id: str | None = None,
) -> HTTPException:
    detail: dict[str, object] = {
        "error": error.error_code,
        "message": str(error),
    }
    if error.segment is not None:
        detail["segment"] = error.segment
    if request_id:
        detail["request_id"] = request_id
    headers = {"X-Request-ID": request_id} if request_id else None
    return HTTPException(
        status_code=error.status_code,
        detail=detail,
        headers=headers,
    )


@app.get("/api/health")
def health():
    return service.health_payload()


@app.get("/api/stats")
def stats():
    return service.get_stats()


@app.get("/api/voices")
def voices():
    try:
        return service.get_voices()
    except TTSError as exc:
        raise _http_error(exc) from exc


@app.get("/api/progress/{request_id}")
def progress(request_id: str):
    try:
        return service.get_progress(request_id)
    except TTSError as exc:
        raise _http_error(exc) from exc


@app.post("/api/cancel/{request_id}")
def cancel(request_id: str):
    try:
        return service.cancel(request_id)
    except TTSError as exc:
        raise _http_error(exc) from exc


@app.post("/api/generate")
def generate(req: TTSRequest, request: Request):
    request_id = _get_request_id(request)
    options = {
        "temperature": req.temperature,
        "top_p": req.top_p,
        "top_k": req.top_k,
        "repetition_penalty": req.repetition_penalty,
        "max_tokens": req.max_tokens,
    }
    try:
        result = service.submit(
            text=req.text,
            speaker=req.speaker,
            language=req.language,
            instruct=req.instruct,
            options=options,
            request_id=request_id,
        )
        headers = {
            "X-Request-ID": request_id,
            "X-Audio-Seconds": f"{result.get('audio_seconds', 0):.3f}",
            "X-Segments": str(result.get("segments", 0)),
            "X-Total-Ms": str(result.get("total_ms", "")),
        }
        return FileResponse(
            result["path"],
            media_type="audio/wav",
            filename="speech.wav",
            headers=headers,
            background=BackgroundTask(_safe_unlink, result["path"]),
        )
    except TTSError as exc:
        raise _http_error(exc, request_id) from exc


app.mount(
    "/",
    StaticFiles(directory="static", html=True),
    name="static",
)
