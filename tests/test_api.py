import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from scripts.summarize import summarize


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "version": "char-v3", "execution": "api-test", "run_id": "test-run",
            "model_sha256": "0" * 64, "code_ref": "test-code",
        }
        directory = self.enterContext(TemporaryDirectory())
        self.log = Path(directory) / "nested" / "audit.jsonl"
        self.enterContext(patch.dict(os.environ, {"ROUTER_LOG": str(self.log)}))
        self.model = object()
        self.enterContext(patch("app.main.load_release", return_value=(self.model, self.meta)))
        self.predict = self.enterContext(patch("app.main.predict"))
        self.predict.return_value = {"label": "refund", "confidence": 0.72}
        self.client = self.enterContext(TestClient(app))

    def records(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def test_health_and_version(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        version = self.client.get("/version")
        self.assertEqual(version.status_code, 200)
        for key, value in self.meta.items():
            self.assertEqual(version.json()[key], value)
        rows = self.records()
        self.assertEqual([r["route"] for r in rows], ["/health", "/version"])
        self.assertNotEqual(rows[0]["request_id"], rows[1]["request_id"])
        self.predict.assert_not_called()

    def test_prediction_and_private_log(self):
        text = "Хочу вернуть деньги CONFIDENTIAL"
        response = self.client.post("/predict?token=PRIVATE_QUERY", json={"text": text})
        self.assertEqual(response.status_code, 200)
        self.predict.assert_called_once_with(self.model, text)
        data = response.json()
        self.assertEqual(data["label"], "refund")
        self.assertEqual(data["confidence"], 0.72)
        self.assertEqual(data["version"], "char-v3")
        self.assertEqual(response.headers["x-request-id"], data["request_id"])
        row, = self.records()
        for key in ("request_id", "label", "confidence", "version"):
            self.assertEqual(row[key], data[key])
        self.assertEqual(row["run_id"], "test-run")
        self.assertEqual(row["execution"], "api-test")
        self.assertEqual(row["status"], 200)
        self.assertEqual(row["input_chars"], len(text))
        self.assertGreaterEqual(row["latency_ms"], row["inference_ms"])
        self.assertGreater(row["input_bytes"], len(text))
        self.client.get("/PRIVATE_PATH")
        log = self.log.read_text(encoding="utf-8")
        for marker in ("CONFIDENTIAL", "PRIVATE_QUERY", "PRIVATE_PATH"):
            self.assertNotIn(marker, log)

    def test_invalid_requests_never_call_model(self):
        for text in ("", "  ", 42, None, [], {}, "А" * 501, "000", "заявка\x00SECRET", "ok\nSECRET"):
            with self.subTest(text=text):
                response = self.client.post("/predict", json={"text": text})
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("SECRET", response.text)
                self.assertIn("request_id", response.json())
        self.assertEqual(self.client.post("/predict").status_code, 422)
        self.assertEqual(self.client.post("/predict", json={"text": "a", "extra": "SECRET"}).status_code, 422)
        self.assertEqual(self.client.post("/predict", content=b"{", headers={"Content-Type": "application/json"}).status_code, 422)
        self.assertNotIn("SECRET", self.log.read_text(encoding="utf-8"))
        self.predict.assert_not_called()

    def test_bad_encoding_and_unknown_route(self):
        for response, code in [
            (self.client.post("/predict", content=bytes([255]), headers={"Content-Type": "application/json"}), 400),
            (self.client.get("/predict"), 405),
            (self.client.get("/unknown"), 404),
        ]:
            self.assertEqual(response.status_code, code)
            self.assertEqual(response.json()["request_id"], response.headers["x-request-id"])
            self.assertEqual(response.json()["version"], self.meta["version"])
        self.predict.assert_not_called()

    def test_body_limit_including_chunked_upload(self):
        for content in (b"X" * 4097, iter([b"X" * 3000, b"Y" * 2000])):
            response = self.client.post("/predict", content=content)
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.headers["x-request-id"], response.json()["request_id"])
        self.predict.assert_not_called()
        self.assertEqual([r["status"] for r in self.records()], [413, 413])

    def test_model_failure_and_summary(self):
        self.predict.side_effect = RuntimeError("PRIVATE_ERROR")
        response = self.client.post("/predict", json={"text": "PRIVATE_REQUEST"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("PRIVATE", response.text + self.log.read_text(encoding="utf-8"))
        self.client.get("/health")
        self.client.post("/predict", json={"text": ""})
        report = summarize(self.records())
        self.assertEqual(report["requests"], 3)
        self.assertEqual(report["errors_4xx"], 1)
        self.assertEqual(report["errors_5xx"], 1)
        self.assertEqual(report["predict"]["inference"]["n"], 1)
        self.assertEqual(report["predict"]["labels"], {})


if __name__ == "__main__":
    unittest.main()
