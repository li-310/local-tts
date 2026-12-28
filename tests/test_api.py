import os
import unittest
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

import app as app_module


class FakeModel:
    sample_rate = 24000
    config = SimpleNamespace(tts_model_size="1b7")

    def get_supported_speakers(self):
        return ["vivian", "serena"]

    def get_supported_languages(self):
        return ["auto", "chinese", "english"]

    def generate_custom_voice(self, text, **kwargs):
        yield SimpleNamespace(
            audio=np.full(1200, 0.1, dtype=np.float32),
            sample_rate=24000,
            peak_memory_usage=0.2,
        )


class APITests(unittest.TestCase):
    def setUp(self):
        self.original_service = app_module.service
        self.service = app_module.TTSService(
            model_loader=lambda _model_id: FakeModel(),
        )
        app_module.service = self.service
        self.client = TestClient(app_module.app)

    def tearDown(self):
        app_module.service = self.original_service

    def test_health_does_not_load_model(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["model_status"], "not_loaded")
        self.assertFalse(payload["model_loaded"])

    def test_voices_returns_model_capabilities(self):
        response = self.client.get("/api/voices")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["speakers"], ["vivian", "serena"])
        self.assertIn("chinese", payload["languages"])
        self.assertEqual(payload["defaults"]["speaker"], "vivian")
        self.assertTrue(payload["capabilities"]["instruct"])

    def test_generate_progress_headers_and_stats(self):
        request_id = "api-req-1"
        response = self.client.post(
            "/api/generate",
            headers={"X-Request-ID": request_id},
            json={
                "text": "你好世界。",
                "speaker": "Vivian",
                "language": "Chinese",
                "instruct": "平静",
                "temperature": 0.6,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(response.headers["x-request-id"], request_id)
        self.assertEqual(response.headers["x-segments"], "1")
        self.assertTrue(response.content.startswith(b"RIFF"))

        progress = self.client.get(f"/api/progress/{request_id}")
        self.assertEqual(progress.status_code, 200)
        payload = progress.json()
        self.assertEqual(payload["status"], "succeeded")
        self.assertEqual(payload["total_segments"], 1)
        self.assertEqual(payload["current_segment"], 1)

        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["succeeded"], 1)
        self.assertEqual(stats["requests_total"], 1)

    def test_empty_text_returns_400_with_error_code(self):
        response = self.client.post(
            "/api/generate",
            headers={"X-Request-ID": "api-empty"},
            json={"text": "   "},
        )
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertEqual(detail["error"], "empty_text")
        self.assertEqual(detail["request_id"], "api-empty")

    def test_invalid_speaker_returns_400_and_progress_failed(self):
        request_id = "api-bad-speaker"
        response = self.client.post(
            "/api/generate",
            headers={"X-Request-ID": request_id},
            json={"text": "你好", "speaker": "nobody"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"]["error"],
            "invalid_speaker",
        )
        progress = self.client.get(f"/api/progress/{request_id}").json()
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["error_code"], "invalid_speaker")

    def test_invalid_numeric_parameter_returns_422(self):
        response = self.client.post(
            "/api/generate",
            json={"text": "你好", "temperature": 99},
        )
        self.assertEqual(response.status_code, 422)

    def test_unknown_progress_returns_404(self):
        response = self.client.get("/api/progress/does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"]["error"],
            "request_not_found",
        )

    def test_cancel_unknown_returns_404(self):
        response = self.client.post("/api/cancel/does-not-exist")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
