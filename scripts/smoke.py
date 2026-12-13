"""Проверка работающего сервиса. Требуется только стандартная библиотека."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def smoke(url, expected):
    checks = []

    def request(route, status, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(url.rstrip("/") + route, data=data, headers={"Content-Type": "application/json"})
        try:
            response = urlopen(req, timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            if response.status != status:
                raise RuntimeError(f"{route} вернул {response.status}, ожидался {status}")
            result = json.load(response)
            uid = response.headers.get("X-Request-ID")
            if not uid or uid != result["request_id"] or any(c["request_id"] == uid for c in checks):
                raise RuntimeError(f"{route} вернул некорректный request_id")
            if result["version"] != expected:
                raise RuntimeError(f"{route}: ожидалась версия {expected}")
            checks.append({"route": route, "status": status, "request_id": uid})
            return result

    if request("/health", 200)["status"] != "ok":
        raise RuntimeError("Сервис не готов")
    version = request("/version", 200)
    prediction = request("/predict", 200, {"text": "Хочу вернуть деньги за курс"})
    if prediction["label"] != "refund" or not 0 <= prediction["confidence"] <= 1:
        raise RuntimeError("Ошибка классификации контрольного запроса")
    request("/predict", 422, {"text": "   "})
    return {
        "ok": True, "checks": checks, "version": version["version"],
        "execution": version["execution"], "run_id": version["run_id"],
        "code_ref": version["code_ref"], "model_sha256": version["model_sha256"],
        "label": prediction["label"], "confidence": prediction["confidence"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--expect", required=True)
    args = parser.parse_args()
    print(json.dumps(smoke(args.url, args.expect)))
