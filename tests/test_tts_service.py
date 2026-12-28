import os
import threading
import time
import unittest
import wave
from types import SimpleNamespace

import numpy as np

from tts_service import TTSError, TTSService, split_text


class FakeModel:
    sample_rate = 24000
    config = SimpleNamespace(tts_model_size="1b7")

    def __init__(
        self,
        *,
        fail_substring=None,
        block_event=None,
        entered_event=None,
        sample_rate=24000,
    ):
        self.calls = []
        self.fail_substring = fail_substring
        self.block_event = block_event
        self.entered_event = entered_event
        self.sample_rate = sample_rate
        self._sample_rate_override = sample_rate

    def get_supported_speakers(self):
        return ["vivian", "serena", "ono_anna"]

    def get_supported_languages(self):
        return ["auto", "chinese", "english"]

    def generate_custom_voice(
        self,
        text,
        speaker=None,
        language="auto",
        instruct=None,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=None,
        max_tokens=None,
    ):
        self.calls.append(
            {
                "text": text,
                "speaker": speaker,
                "language": language,
                "instruct": instruct,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
                "max_tokens": max_tokens,
            }
        )
        if self.entered_event is not None:
            self.entered_event.set()
        if self.block_event is not None:
            if not self.block_event.wait(timeout=5):
                raise RuntimeError("test timeout waiting for release")
        if self.fail_substring and self.fail_substring in text:
            raise RuntimeError("fake failure")
        yield SimpleNamespace(
            audio=np.full(2400, 0.1, dtype=np.float32),
            sample_rate=self.sample_rate,
            peak_memory_usage=0.42,
        )


class SplitTextTests(unittest.TestCase):
    def test_split_preserves_content_and_limits_length(self):
        original = "Hello world. This is a test.\n第二段内容。第三句！最后一句？"
        segments = split_text(original, 14)
        self.assertTrue(segments)
        self.assertTrue(all(len(segment) <= 14 for segment in segments))
        self.assertEqual(
            "".join("".join(segments).split()),
            "".join(original.split()),
        )

    def test_split_long_clause_falls_back_to_hard_limit(self):
        original = "长" * 25 + "，" + "短句。"
        segments = split_text(original, 8)
        self.assertTrue(all(len(segment) <= 8 for segment in segments))
        self.assertEqual(
            "".join("".join(segments).split()),
            "".join(original.split()),
        )

    def test_split_ignores_blank_input(self):
        self.assertEqual(split_text("  \n\n  ", 10), [])


class TTSServiceTests(unittest.TestCase):
    def make_service(self, model=None, **kwargs):
        fake = model or FakeModel()
        service = TTSService(
            model_loader=lambda _model_id: fake,
            **kwargs,
        )
        self.addCleanup(lambda: setattr(fake, "block_event", None))
        return service, fake

    def test_submit_generates_segmented_wav_and_tracks_progress(self):
        service, fake = self.make_service(max_segment_chars=10)
        request_id = "req-success"
        result = service.submit(
            text="第一句话。第二句话。第三句话。",
            speaker="Vivian",
            language="Chinese",
            instruct="  温柔  ",
            options={
                "temperature": 0.5,
                "top_p": 0.9,
                "top_k": 20,
                "repetition_penalty": 1.1,
                "max_tokens": 512,
            },
            request_id=request_id,
        )
        self.addCleanup(lambda: os.path.exists(result["path"]) and os.unlink(result["path"]))

        self.assertGreaterEqual(result["segments"], 2)
        self.assertEqual(len(fake.calls), result["segments"])
        for call in fake.calls:
            self.assertLessEqual(len(call["text"]), 10)
            self.assertEqual(call["speaker"], "vivian")
            self.assertEqual(call["language"], "chinese")
            self.assertEqual(call["instruct"], "温柔")
            self.assertEqual(call["temperature"], 0.5)
            self.assertEqual(call["top_p"], 0.9)
            self.assertEqual(call["top_k"], 20)
            self.assertEqual(call["repetition_penalty"], 1.1)
            self.assertEqual(call["max_tokens"], 512)

        self.assertTrue(os.path.exists(result["path"]))
        with wave.open(result["path"], "rb") as wav:
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(
                wav.getnframes(),
                2400 * result["segments"],
            )

        progress = service.get_progress(request_id)
        self.assertEqual(progress["status"], "succeeded")
        self.assertEqual(progress["stage"], "succeeded")
        self.assertEqual(progress["total_segments"], result["segments"])
        self.assertEqual(progress["current_segment"], result["segments"])
        self.assertEqual(progress["completed_segments"], result["segments"])
        self.assertEqual(progress["progress_percent"], 100.0)
        self.assertAlmostEqual(
            progress["audio_seconds"],
            result["segments"] * 0.1,
            places=3,
        )
        self.assertIn("inference_ms", progress["timings"])
        self.assertIn("merge_ms", progress["timings"])
        self.assertIn("total_ms", progress["timings"])
        self.assertIn("queue_ms", progress["timings"])
        self.assertEqual(progress["peak_memory_gb"], 0.42)
        self.assertIsNotNone(progress["rtf"])

        stats = service.get_stats()
        self.assertEqual(stats["succeeded"], 1)
        self.assertEqual(stats["failed"], 0)
        self.assertEqual(stats["last_request_id"], request_id)
        self.assertEqual(stats["model_status"], "ready")

    def test_default_sampling_options_are_stable(self):
        service, fake = self.make_service()
        result = service.submit(text="你好", request_id="req-defaults")
        self.addCleanup(lambda: os.path.exists(result["path"]) and os.unlink(result["path"]))
        call = fake.calls[0]
        self.assertEqual(call["temperature"], service.default_temperature)
        self.assertEqual(call["top_p"], service.default_top_p)
        self.assertEqual(service.default_temperature, 0.7)
        self.assertEqual(service.default_top_p, 0.9)

    def test_invalid_speaker_returns_400_and_marks_progress_failed(self):
        service, _ = self.make_service()
        with self.assertRaises(TTSError) as ctx:
            service.submit(
                text="你好",
                speaker="not-a-speaker",
                request_id="req-invalid-speaker",
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.error_code, "invalid_speaker")
        progress = service.get_progress("req-invalid-speaker")
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["error_code"], "invalid_speaker")

    def test_model_load_failure_returns_503_and_health_reports_error(self):
        def failing_loader(_model_id):
            raise RuntimeError("weights missing")

        service = TTSService(model_loader=failing_loader)
        with self.assertRaises(TTSError) as ctx:
            service.submit(text="你好", request_id="req-load-fail")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.error_code, "model_load_failed")
        health = service.health_payload()
        self.assertEqual(health["model_status"], "error")
        self.assertFalse(health["model_loaded"])
        self.assertIn("weights missing", health["model_error"])
        self.assertEqual(
            service.get_progress("req-load-fail")["status"],
            "failed",
        )

    def test_generation_failure_reports_segment(self):
        fake = FakeModel(fail_substring="坏")
        service, _ = self.make_service(fake, max_segment_chars=6)
        with self.assertRaises(TTSError) as ctx:
            service.submit(
                text="好句子。坏句子。",
                request_id="req-gen-fail",
            )
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.error_code, "generation_failed")
        self.assertIsNotNone(ctx.exception.segment)
        progress = service.get_progress("req-gen-fail")
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["failed_segment"], ctx.exception.segment)

    def test_queue_full_and_queue_position(self):
        release = threading.Event()
        entered = threading.Event()
        fake = FakeModel(block_event=release, entered_event=entered)
        service, _ = self.make_service(fake, queue_size=1)
        results = {}

        first = threading.Thread(
            target=lambda: results.setdefault(
                "first",
                service.submit(text="你好", request_id="req-1"),
            )
        )
        first.start()
        self.assertTrue(entered.wait(timeout=3))

        second = threading.Thread(
            target=lambda: results.setdefault(
                "second",
                service.submit(text="你好", request_id="req-2"),
            )
        )
        second.start()

        deadline = time.time() + 3
        while time.time() < deadline:
            if service.get_progress("req-2")["status"] == "queued":
                break
            time.sleep(0.02)
        progress = service.get_progress("req-2")
        self.assertEqual(progress["status"], "queued")
        self.assertEqual(progress["queue_position"], 1)
        self.assertEqual(progress["queue_ahead"], 0)

        with self.assertRaises(TTSError) as ctx:
            service.submit(text="你好", request_id="req-3")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.error_code, "queue_full")

        release.set()
        first.join(timeout=5)
        second.join(timeout=5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(
            service.get_progress("req-1")["status"],
            "succeeded",
        )
        self.assertEqual(
            service.get_progress("req-2")["status"],
            "succeeded",
        )
        for key in ("first", "second"):
            path = results[key]["path"]
            if os.path.exists(path):
                os.unlink(path)

    def test_cancel_queued_job(self):
        release = threading.Event()
        entered = threading.Event()
        fake = FakeModel(block_event=release, entered_event=entered)
        service, _ = self.make_service(fake, queue_size=1)
        errors = {}

        first = threading.Thread(
            target=lambda: service.submit(text="你好", request_id="req-active")
        )
        first.start()
        self.assertTrue(entered.wait(timeout=3))

        def submit_queued():
            try:
                service.submit(text="你好", request_id="req-queued")
            except TTSError as exc:
                errors["queued"] = exc

        second = threading.Thread(target=submit_queued)
        second.start()

        deadline = time.time() + 3
        while time.time() < deadline:
            if service.get_progress("req-queued")["status"] == "queued":
                break
            time.sleep(0.02)

        response = service.cancel("req-queued")
        self.assertTrue(response["cancelled"])
        self.assertEqual(response["status"], "cancelled")
        second.join(timeout=5)
        self.assertFalse(second.is_alive())
        self.assertIn("queued", errors)
        self.assertEqual(errors["queued"].error_code, "cancelled")
        self.assertEqual(
            service.get_progress("req-queued")["status"],
            "cancelled",
        )

        release.set()
        first.join(timeout=5)

    def test_unknown_progress_returns_404(self):
        service, _ = self.make_service()
        with self.assertRaises(TTSError) as ctx:
            service.get_progress("missing")
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
