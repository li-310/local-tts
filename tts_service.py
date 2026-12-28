import logging
import os
import re
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"

DEFAULT_MAX_TEXT_LENGTH = int(os.getenv("TTS_MAX_TEXT_LENGTH", "5000"))
DEFAULT_MAX_SEGMENT_CHARS = int(os.getenv("TTS_MAX_SEGMENT_CHARS", "800"))
DEFAULT_QUEUE_SIZE = int(os.getenv("TTS_MAX_QUEUE_SIZE", "4"))
DEFAULT_QUEUE_TIMEOUT_SECONDS = float(os.getenv("TTS_QUEUE_TIMEOUT_SECONDS", "120"))
DEFAULT_PROGRESS_TTL_SECONDS = float(os.getenv("TTS_PROGRESS_TTL_SECONDS", "1800"))
DEFAULT_TEMPERATURE = float(os.getenv("TTS_DEFAULT_TEMPERATURE", "0.7"))
DEFAULT_TOP_P = float(os.getenv("TTS_DEFAULT_TOP_P", "0.9"))

DEFAULT_SPEAKER = "vivian"
DEFAULT_LANGUAGE = "auto"

_logger = logging.getLogger("uvicorn.error")

_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?；;])|(?<=\.)(?=\s|$)")
_CLAUSE_BOUNDARY = re.compile(r"(?<=[，,、：:])")


class TTSError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "tts_error",
        segment: Optional[int] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.segment = segment


@dataclass
class ProgressRecord:
    request_id: str
    text_length: int
    speaker: str
    language: str
    created_at: float = field(default_factory=time.monotonic)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    status: str = "queued"
    stage: str = "waiting"
    current_segment: int = 0
    completed_segments: int = 0
    total_segments: int = 0
    failed_segment: Optional[int] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    audio_seconds: Optional[float] = None
    rtf: Optional[float] = None
    peak_memory_gb: Optional[float] = None
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Job:
    request_id: str
    text: str
    speaker: Optional[str]
    language: Optional[str]
    instruct: Optional[str]
    options: dict[str, Any]
    enqueued_at: float = field(default_factory=time.monotonic)
    started: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    cancel_requested: bool = False
    result: Optional[dict[str, Any]] = None
    error: Optional[TTSError] = None


def split_text(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    segments: list[str] = []

    def split_long_sentence(sentence: str) -> list[str]:
        if len(sentence) <= max_chars:
            return [sentence]
        clauses = [c for c in _CLAUSE_BOUNDARY.split(sentence) if c and c.strip()]
        if len(clauses) <= 1:
            return [
                sentence[i : i + max_chars]
                for i in range(0, len(sentence), max_chars)
            ]
        chunks: list[str] = []
        current = ""
        for clause in clauses:
            if len(clause) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                for i in range(0, len(clause), max_chars):
                    piece = clause[i : i + max_chars]
                    if len(piece) == max_chars:
                        chunks.append(piece)
                    else:
                        current = piece
                continue
            if not current:
                current = clause
            elif len(current) + len(clause) <= max_chars:
                current += clause
            else:
                chunks.append(current)
                current = clause
        if current:
            chunks.append(current)
        return chunks

    for paragraph in normalized.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        sentences = [
            s for s in _SENTENCE_BOUNDARY.split(paragraph) if s and s.strip()
        ]
        if not sentences:
            continue
        current = ""
        for sentence in sentences:
            for piece in split_long_sentence(sentence.strip()):
                piece = piece.strip()
                if not piece:
                    continue
                if len(piece) >= max_chars:
                    if current:
                        segments.append(current)
                        current = ""
                    segments.append(piece[:max_chars])
                    continue
                if not current:
                    current = piece
                elif len(current) + len(piece) + 1 <= max_chars:
                    separator = (
                        " "
                        if current[-1].isascii()
                        and piece[0].isascii()
                        and (current[-1].isalnum() or current[-1] in ".!?")
                        else ""
                    )
                    current += separator + piece
                else:
                    segments.append(current)
                    current = piece
        if current:
            segments.append(current)

    return segments


def _to_numpy(audio: Any) -> np.ndarray:
    if isinstance(audio, np.ndarray):
        return audio
    try:
        return np.asarray(audio)
    except Exception:
        return np.array(audio.tolist())


def _write_wav(audio: Any, path: str, sample_rate: int) -> None:
    data = _to_numpy(audio)
    if data.ndim > 1:
        data = np.squeeze(data)
    if data.ndim != 1:
        data = data.reshape(-1)

    if np.issubdtype(data.dtype, np.floating):
        data = np.clip(data.astype(np.float32), -1.0, 1.0)
        pcm = (data * 32767.0).astype(np.int16)
    elif data.dtype != np.int16:
        pcm = data.astype(np.int16)
    else:
        pcm = data

    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


class TTSService:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        *,
        model_loader: Optional[Callable[[str], Any]] = None,
        max_text_length: Optional[int] = None,
        max_segment_chars: Optional[int] = None,
        queue_size: Optional[int] = None,
        queue_timeout: Optional[float] = None,
        progress_ttl: Optional[float] = None,
        default_temperature: Optional[float] = None,
        default_top_p: Optional[float] = None,
    ):
        self.model_id = model_id
        self._model_loader = model_loader
        self.default_temperature = (
            DEFAULT_TEMPERATURE
            if default_temperature is None
            else default_temperature
        )
        self.default_top_p = (
            DEFAULT_TOP_P if default_top_p is None else default_top_p
        )
        self.max_text_length = (
            DEFAULT_MAX_TEXT_LENGTH if max_text_length is None else max_text_length
        )
        self.max_segment_chars = (
            DEFAULT_MAX_SEGMENT_CHARS
            if max_segment_chars is None
            else max_segment_chars
        )
        self.queue_size = DEFAULT_QUEUE_SIZE if queue_size is None else queue_size
        self.queue_timeout = (
            DEFAULT_QUEUE_TIMEOUT_SECONDS
            if queue_timeout is None
            else queue_timeout
        )
        self.progress_ttl = (
            DEFAULT_PROGRESS_TTL_SECONDS
            if progress_ttl is None
            else progress_ttl
        )

        self._started_at = time.monotonic()

        self._model = None
        self._model_loading = False
        self._model_status = "not_loaded"
        self._model_error: Optional[str] = None
        self._model_load_ms: Optional[float] = None
        self._model_cond = threading.Condition()

        self._state_lock = threading.Condition()
        self._queue: deque[Job] = deque()
        self._active_job: Optional[Job] = None
        self._progress: dict[str, ProgressRecord] = {}
        self._jobs: dict[str, Job] = {}
        self._stats = {
            "succeeded": 0,
            "failed": 0,
            "cancelled": 0,
            "last_request_id": None,
            "last_total_ms": None,
            "last_audio_seconds": None,
            "last_rtf": None,
        }

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="tts-worker",
            daemon=True,
        )
        self._worker.start()

    def health_payload(self) -> dict[str, Any]:
        with self._model_cond:
            loaded = self._model is not None
            status = self._model_status
            error = self._model_error
        payload = {
            "status": "ok",
            "model_loaded": loaded,
            "model_status": status,
            "uptime_seconds": round(time.monotonic() - self._started_at, 2),
        }
        if error:
            payload["model_error"] = error
        return payload

    def get_stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._state_lock:
            self._cleanup_expired_locked(now)
            queue_depth = len(self._queue)
            active_request_id = (
                self._active_job.request_id if self._active_job else None
            )
            stats = dict(self._stats)
        with self._model_cond:
            model_status = self._model_status
            model_load_ms = self._model_load_ms
            model_error = self._model_error

        return {
            "uptime_seconds": round(now - self._started_at, 2),
            "queue_depth": queue_depth,
            "queue_capacity": self.queue_size,
            "active_request_id": active_request_id,
            "requests_total": stats["succeeded"]
            + stats["failed"]
            + stats["cancelled"],
            "succeeded": stats["succeeded"],
            "failed": stats["failed"],
            "cancelled": stats["cancelled"],
            "last_request_id": stats["last_request_id"],
            "last_total_ms": stats["last_total_ms"],
            "last_audio_seconds": stats["last_audio_seconds"],
            "last_rtf": stats["last_rtf"],
            "model_status": model_status,
            "model_load_ms": model_load_ms,
            "model_error": model_error,
            "progress_ttl_seconds": self.progress_ttl,
        }

    def get_voices(self) -> dict[str, Any]:
        model = self._ensure_model()
        speakers = list(model.get_supported_speakers())
        languages = list(model.get_supported_languages())
        speaker = DEFAULT_SPEAKER if DEFAULT_SPEAKER in speakers else (
            speakers[0] if speakers else DEFAULT_SPEAKER
        )
        language = (
            DEFAULT_LANGUAGE if DEFAULT_LANGUAGE in languages else (
                languages[0] if languages else DEFAULT_LANGUAGE
            )
        )
        model_size = getattr(getattr(model, "config", None), "tts_model_size", None)
        return {
            "speakers": speakers,
            "languages": languages,
            "defaults": {"speaker": speaker, "language": language},
            "capabilities": {
                "instruct": model_size != "0b6",
                "streaming": False,
            },
        }

    def submit(
        self,
        *,
        text: str,
        speaker: Optional[str] = None,
        language: Optional[str] = None,
        instruct: Optional[str] = None,
        options: Optional[dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            raise TTSError(
                "Text cannot be empty",
                status_code=400,
                error_code="empty_text",
            )
        if len(text) > self.max_text_length:
            raise TTSError(
                f"Text is too long (max {self.max_text_length} characters)",
                status_code=400,
                error_code="text_too_long",
            )
        if (
            instruct is not None
            and len(instruct.strip()) == 0
        ):
            instruct = None
        if instruct is not None:
            instruct = instruct.strip()

        request_id = (request_id or "").strip() or uuid.uuid4().hex
        now = time.monotonic()
        speaker_value = (speaker or "").strip().lower() or None
        language_value = (language or "").strip().lower() or None
        job = Job(
            request_id=request_id,
            text=text,
            speaker=speaker_value,
            language=language_value,
            instruct=instruct,
            options=dict(options or {}),
        )

        with self._state_lock:
            self._cleanup_expired_locked(now)
            existing = self._progress.get(request_id)
            if existing is not None and existing.finished_at is None:
                raise TTSError(
                    "Request ID is already in progress",
                    status_code=409,
                    error_code="duplicate_request_id",
                )
            if len(self._queue) >= self.queue_size:
                raise TTSError(
                    "Server is busy; queue is full",
                    status_code=429,
                    error_code="queue_full",
                )
            record = ProgressRecord(
                request_id=request_id,
                text_length=len(text),
                speaker=speaker_value or DEFAULT_SPEAKER,
                language=language_value or DEFAULT_LANGUAGE,
            )
            self._progress[request_id] = record
            self._jobs[request_id] = job
            self._queue.append(job)
            self._state_lock.notify_all()

        if not job.started.wait(timeout=self.queue_timeout):
            with self._state_lock:
                index = self._find_job_index_locked(job)
                if index is not None and not job.started.is_set():
                    del self._queue[index]
                    error = TTSError(
                        "Timed out waiting in queue",
                        status_code=504,
                        error_code="queue_timeout",
                    )
                    job.error = error
                    self._finish_error_locked(job, error)
                    job.done.set()
                    self._state_lock.notify_all()
                    raise error
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result or {}

    def get_progress(self, request_id: str) -> dict[str, Any]:
        now = time.monotonic()
        with self._state_lock:
            self._cleanup_expired_locked(now)
            record = self._progress.get(request_id)
            if record is None:
                raise TTSError(
                    f"Unknown request_id: {request_id}",
                    status_code=404,
                    error_code="request_not_found",
                )
            job = self._jobs.get(request_id)
            queue_index = None
            if job is not None and record.status == "queued":
                queue_index = self._find_job_index_locked(job)
            return self._snapshot_locked(record, queue_index, now)

    def cancel(self, request_id: str) -> dict[str, Any]:
        with self._state_lock:
            self._cleanup_expired_locked(time.monotonic())
            record = self._progress.get(request_id)
            job = self._jobs.get(request_id)
            if record is None or job is None:
                raise TTSError(
                    f"Unknown request_id: {request_id}",
                    status_code=404,
                    error_code="request_not_found",
                )
            if record.status in ("succeeded", "failed", "cancelled"):
                return {"status": record.status, "cancelled": False}
            job.cancel_requested = True
            index = self._find_job_index_locked(job)
            if index is not None:
                del self._queue[index]
                error = TTSError(
                    "Generation cancelled",
                    status_code=409,
                    error_code="cancelled",
                )
                job.error = error
                self._finish_error_locked(job, error)
                job.started.set()
                job.done.set()
                self._state_lock.notify_all()
                return {"status": "cancelled", "cancelled": True}
            return {"status": "cancelling", "cancelled": False}

    def _ensure_model(self):
        with self._model_cond:
            while self._model_loading:
                self._model_cond.wait()
            if self._model is not None:
                return self._model
            self._model_loading = True
            self._model_status = "loading"
            self._model_error = None

        load_start = time.perf_counter()
        try:
            if self._model_loader is not None:
                model = self._model_loader(self.model_id)
            else:
                from mlx_audio.tts.utils import load_model

                model = load_model(self.model_id)
        except Exception as exc:
            with self._model_cond:
                self._model_loading = False
                self._model_status = "error"
                self._model_error = str(exc)
                self._model_cond.notify_all()
            _logger.warning(
                "model load failed model_id=%s error=%s",
                self.model_id,
                exc,
            )
            raise TTSError(
                f"Model load failed: {exc}",
                status_code=503,
                error_code="model_load_failed",
            ) from exc

        load_ms = (time.perf_counter() - load_start) * 1000
        with self._model_cond:
            self._model = model
            self._model_loading = False
            self._model_status = "ready"
            self._model_error = None
            self._model_load_ms = round(load_ms, 2)
            self._model_cond.notify_all()
        _logger.info(
            "model loaded model_id=%s load_ms=%s",
            self.model_id,
            self._model_load_ms,
        )
        return model

    def _worker_loop(self) -> None:
        while True:
            with self._state_lock:
                while not self._queue:
                    self._state_lock.wait()
                job = self._queue.popleft()
                self._active_job = job
                job.started.set()
                record = self._progress.get(job.request_id)
                if record is not None:
                    now = time.monotonic()
                    record.status = "running"
                    record.started_at = now
                    with self._model_cond:
                        loaded = self._model is not None
                    record.stage = "loading_model" if not loaded else "preparing"
                    record.timings["queue_ms"] = round(
                        (now - record.created_at) * 1000, 2
                    )
                self._state_lock.notify_all()

            try:
                result = self._process_job(job)
            except TTSError as exc:
                job.error = exc
                with self._state_lock:
                    self._finish_error_locked(job, exc)
                    self._active_job = None
                    self._state_lock.notify_all()
            except Exception as exc:
                error = TTSError(
                    f"TTS generation failed: {exc}",
                    status_code=500,
                    error_code="generation_failed",
                )
                job.error = error
                with self._state_lock:
                    self._finish_error_locked(job, error)
                    self._active_job = None
                    self._state_lock.notify_all()
            else:
                job.result = result
                with self._state_lock:
                    self._finish_success_locked(job, result)
                    self._active_job = None
                    self._state_lock.notify_all()
            finally:
                job.started.set()
                job.done.set()

    def _process_job(self, job: Job) -> dict[str, Any]:
        if job.cancel_requested:
            raise TTSError("Generation cancelled", status_code=409, error_code="cancelled")

        load_start = time.perf_counter()
        model = self._ensure_model()
        model_load_ms = (time.perf_counter() - load_start) * 1000
        self._update_progress(
            job.request_id,
            stage="preparing",
            timings={"model_load_ms": round(model_load_ms, 2)},
        )
        self._raise_if_cancelled(job)

        speakers = list(model.get_supported_speakers())
        languages = list(model.get_supported_languages())
        supported_speakers = [s.lower() for s in speakers]
        supported_languages = [l.lower() for l in languages]

        speaker = job.speaker or DEFAULT_SPEAKER
        if speaker not in supported_speakers:
            if job.speaker is None and supported_speakers:
                speaker = (
                    DEFAULT_SPEAKER
                    if DEFAULT_SPEAKER in supported_speakers
                    else supported_speakers[0]
                )
            else:
                raise TTSError(
                    f"Unsupported speaker '{speaker}'. Available: {speakers}",
                    status_code=400,
                    error_code="invalid_speaker",
                )

        language = job.language or DEFAULT_LANGUAGE
        if language not in supported_languages:
            if job.language is None and supported_languages:
                language = (
                    DEFAULT_LANGUAGE
                    if DEFAULT_LANGUAGE in supported_languages
                    else supported_languages[0]
                )
            else:
                raise TTSError(
                    f"Unsupported language '{language}'. Available: {languages}",
                    status_code=400,
                    error_code="invalid_language",
                )

        segment_limit = self.max_segment_chars
        max_tokens_budget = job.options.get("max_tokens")
        if max_tokens_budget is None:
            generate_config = getattr(model, "generate_config", None)
            if isinstance(generate_config, dict):
                max_tokens_budget = generate_config.get(
                    "max_new_tokens"
                ) or generate_config.get("max_tokens")
        if max_tokens_budget is not None:
            segment_limit = min(
                segment_limit,
                max(20, int(max_tokens_budget) // 4),
            )
        segments = split_text(job.text, segment_limit)
        if not segments:
            raise TTSError(
                "Text cannot be empty",
                status_code=400,
                error_code="empty_text",
            )

        self._update_progress(
            job.request_id,
            speaker=speaker,
            language=language,
            status="running",
            stage="synthesizing",
            current_segment=0,
            completed_segments=0,
            total_segments=len(segments),
        )

        chunks: list[np.ndarray] = []
        sample_rate: Optional[int] = None
        inference_total = 0.0
        peak_memory: Optional[float] = None

        temperature = job.options.get("temperature")
        if temperature is None:
            temperature = self.default_temperature
        top_p = job.options.get("top_p")
        if top_p is None:
            top_p = self.default_top_p

        for index, segment in enumerate(segments, start=1):
            self._raise_if_cancelled(job)
            self._update_progress(job.request_id, current_segment=index)
            started = time.perf_counter()
            try:
                results = list(
                    model.generate_custom_voice(
                        text=segment,
                        speaker=speaker,
                        language=language,
                        instruct=job.instruct,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=job.options.get("top_k"),
                        repetition_penalty=job.options.get("repetition_penalty"),
                        max_tokens=job.options.get("max_tokens"),
                    )
                )
            except Exception as exc:
                inference_total += time.perf_counter() - started
                self._update_progress(
                    job.request_id,
                    timings={"inference_ms": round(inference_total * 1000, 2)},
                )
                raise TTSError(
                    f"TTS generation failed at segment {index}/{len(segments)}: {exc}",
                    status_code=500,
                    error_code="generation_failed",
                    segment=index,
                ) from exc

            inference_total += time.perf_counter() - started
            self._update_progress(
                job.request_id,
                timings={"inference_ms": round(inference_total * 1000, 2)},
            )

            if not results:
                raise TTSError(
                    f"No audio generated at segment {index}/{len(segments)}",
                    status_code=500,
                    error_code="empty_audio",
                    segment=index,
                )

            result = results[0]
            audio = getattr(result, "audio", None)
            if audio is None:
                raise TTSError(
                    f"No audio generated at segment {index}/{len(segments)}",
                    status_code=500,
                    error_code="empty_audio",
                    segment=index,
                )
            audio_np = _to_numpy(audio)
            if audio_np.size == 0:
                raise TTSError(
                    f"No audio generated at segment {index}/{len(segments)}",
                    status_code=500,
                    error_code="empty_audio",
                    segment=index,
                )
            result_sample_rate = getattr(result, "sample_rate", None)
            if result_sample_rate is None:
                result_sample_rate = getattr(model, "sample_rate", 24000)
            result_sample_rate = int(result_sample_rate)
            if sample_rate is None:
                sample_rate = result_sample_rate
            elif sample_rate != result_sample_rate:
                raise TTSError(
                    "Sample rate mismatch across generated segments",
                    status_code=500,
                    error_code="sample_rate_mismatch",
                    segment=index,
                )
            chunks.append(audio_np)
            self._update_progress(job.request_id, completed_segments=index)

            result_peak = getattr(result, "peak_memory_usage", None)
            if result_peak is not None:
                result_peak = float(result_peak)
                peak_memory = (
                    result_peak
                    if peak_memory is None
                    else max(peak_memory, result_peak)
                )

        self._raise_if_cancelled(job)
        merge_started = time.perf_counter()
        self._update_progress(job.request_id, stage="merging")
        if len(chunks) == 1:
            merged = chunks[0]
        else:
            merged = np.concatenate([chunk.reshape(-1) for chunk in chunks])
        merge_ms = (time.perf_counter() - merge_started) * 1000

        output_path: Optional[str] = None
        try:
            fd, output_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            _write_wav(merged, output_path, sample_rate or 24000)
        except Exception as exc:
            if output_path:
                _safe_unlink(output_path)
            raise TTSError(
                f"Failed to write audio: {exc}",
                status_code=500,
                error_code="audio_write_failed",
            ) from exc

        if job.cancel_requested:
            _safe_unlink(output_path)
            raise TTSError(
                "Generation cancelled",
                status_code=409,
                error_code="cancelled",
            )

        audio_samples = int(merged.size)
        audio_seconds = audio_samples / float(sample_rate or 24000)
        inference_ms = round(inference_total * 1000, 2)
        rtf = (
            round(audio_seconds / inference_total, 3)
            if inference_total > 0
            else None
        )
        return {
            "path": output_path,
            "sample_rate": sample_rate or 24000,
            "audio_seconds": round(audio_seconds, 3),
            "segments": len(segments),
            "rtf": rtf,
            "peak_memory_gb": round(peak_memory, 3)
            if peak_memory is not None
            else None,
            "timings": {
                "inference_ms": inference_ms,
                "merge_ms": round(merge_ms, 2),
            },
        }

    def _raise_if_cancelled(self, job: Job) -> None:
        if job.cancel_requested:
            raise TTSError(
                "Generation cancelled",
                status_code=409,
                error_code="cancelled",
            )

    def _update_progress(self, request_id: str, **fields: Any) -> None:
        with self._state_lock:
            record = self._progress.get(request_id)
            if record is None:
                return
            for key, value in fields.items():
                if key == "timings":
                    record.timings.update(value)
                else:
                    setattr(record, key, value)

    def _finish_success_locked(self, job: Job, result: dict[str, Any]) -> None:
        record = self._progress.get(job.request_id)
        now = time.monotonic()
        if record is not None:
            record.status = "succeeded"
            record.stage = "succeeded"
            record.current_segment = record.total_segments
            record.completed_segments = record.total_segments
            record.finished_at = now
            record.error = None
            record.error_code = None
            record.failed_segment = None
            record.audio_seconds = result.get("audio_seconds")
            record.rtf = result.get("rtf")
            record.peak_memory_gb = result.get("peak_memory_gb")
            record.timings.update(result.get("timings", {}))
            record.timings["total_ms"] = round(
                (now - record.created_at) * 1000, 2
            )
            result["timings"] = dict(record.timings)
            result["total_ms"] = record.timings["total_ms"]
        self._stats["succeeded"] += 1
        self._stats["last_request_id"] = job.request_id
        if record is not None:
            self._stats["last_total_ms"] = record.timings.get("total_ms")
            self._stats["last_audio_seconds"] = record.audio_seconds
            self._stats["last_rtf"] = record.rtf
            _logger.info(
                "request_id=%s status=succeeded model_id=%s speaker=%s language=%s "
                "text_length=%s segments=%s queue_ms=%s model_load_ms=%s "
                "inference_ms=%s merge_ms=%s total_ms=%s audio_seconds=%s "
                "rtf=%s peak_memory_gb=%s",
                job.request_id,
                self.model_id,
                record.speaker,
                record.language,
                record.text_length,
                result.get("segments"),
                record.timings.get("queue_ms"),
                record.timings.get("model_load_ms"),
                record.timings.get("inference_ms"),
                record.timings.get("merge_ms"),
                record.timings.get("total_ms"),
                record.audio_seconds,
                record.rtf,
                record.peak_memory_gb,
            )

    def _finish_error_locked(self, job: Job, error: TTSError) -> None:
        record = self._progress.get(job.request_id)
        now = time.monotonic()
        status = "cancelled" if error.error_code == "cancelled" else "failed"
        if record is not None:
            record.status = status
            record.stage = status
            record.finished_at = now
            record.error = str(error)
            record.error_code = error.error_code
            record.failed_segment = error.segment
            record.timings["total_ms"] = round(
                (now - record.created_at) * 1000, 2
            )
        self._stats[status] += 1
        self._stats["last_request_id"] = job.request_id
        if record is not None:
            self._stats["last_total_ms"] = record.timings.get("total_ms")
            self._stats["last_audio_seconds"] = record.audio_seconds
            self._stats["last_rtf"] = record.rtf
            log = _logger.info if status == "cancelled" else _logger.warning
            log(
                "request_id=%s status=%s model_id=%s speaker=%s language=%s "
                "text_length=%s segments=%s failed_segment=%s queue_ms=%s "
                "model_load_ms=%s inference_ms=%s merge_ms=%s total_ms=%s "
                "error_type=%s error=%s",
                job.request_id,
                status,
                self.model_id,
                record.speaker,
                record.language,
                record.text_length,
                record.total_segments,
                record.failed_segment,
                record.timings.get("queue_ms"),
                record.timings.get("model_load_ms"),
                record.timings.get("inference_ms"),
                record.timings.get("merge_ms"),
                record.timings.get("total_ms"),
                error.error_code,
                str(error),
            )

    def _snapshot_locked(
        self,
        record: ProgressRecord,
        queue_index: Optional[int],
        now: float,
    ) -> dict[str, Any]:
        elapsed = (record.finished_at or now) - record.created_at
        timings = dict(record.timings)
        queue_ahead = queue_index if queue_index is not None else None
        queue_position = (
            queue_index + 1 if queue_index is not None else None
        )
        progress_percent = None
        if record.total_segments > 0:
            progress_percent = round(
                record.completed_segments / record.total_segments * 100, 1
            )
        return {
            "request_id": record.request_id,
            "status": record.status,
            "stage": record.stage,
            "text_length": record.text_length,
            "speaker": record.speaker,
            "language": record.language,
            "queue_position": queue_position,
            "queue_ahead": queue_ahead,
            "current_segment": record.current_segment,
            "completed_segments": record.completed_segments,
            "total_segments": record.total_segments,
            "progress_percent": progress_percent,
            "failed_segment": record.failed_segment,
            "error": record.error,
            "error_code": record.error_code,
            "elapsed_ms": round(elapsed * 1000, 2),
            "timings": timings,
            "audio_seconds": record.audio_seconds,
            "rtf": record.rtf,
            "peak_memory_gb": record.peak_memory_gb,
        }

    def _find_job_index_locked(self, job: Job) -> Optional[int]:
        for index, item in enumerate(self._queue):
            if item is job:
                return index
        return None

    def _cleanup_expired_locked(self, now: float) -> None:
        expired = [
            request_id
            for request_id, record in self._progress.items()
            if record.finished_at is not None
            and now - record.finished_at > self.progress_ttl
        ]
        for request_id in expired:
            self._progress.pop(request_id, None)
            self._jobs.pop(request_id, None)
