"""Лимит тела до разбора JSON и одна строка журнала на запрос."""
import json
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

MAX_BYTES = 4096
ROUTES = {"/health", "/predict", "/version"}


def error_response(scope, status, message):
    return JSONResponse({
        "detail": message,
        "request_id": scope["state"]["request_id"],
        "version": scope["app"].state.meta["version"],
    }, status_code=status)


async def read_body(scope, receive):
    """Проверяем и заголовок, и реальный размер, в том числе при передаче по частям."""
    length = Headers(scope=scope).get("content-length", "0")
    if len(length) <= 16 and length.isascii() and length.isdecimal() and int(length) > MAX_BYTES:
        return None, int(length)
    data = bytearray()
    while True:
        event = await receive()
        if event["type"] == "http.disconnect":
            raise ConnectionAbortedError
        chunk = event.get("body", b"")
        if len(data) + len(chunk) > MAX_BYTES:
            return None, len(data) + len(chunk)
        data.extend(chunk)
        if not event.get("more_body"):
            return bytes(data), len(data)


class RequestAudit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        started = perf_counter()
        state = scope.setdefault("state", {})
        state["request_id"] = uuid4().hex
        service = scope["app"].state
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": state["request_id"],
            "method": scope["method"] if scope["method"] in {"GET", "POST"} else "OTHER",
            "route": scope["path"] if scope["path"] in ROUTES else "other",
            "version": service.meta["version"],
            "execution": service.meta["execution"],
            "run_id": service.meta["run_id"],
            "status": 500,
            "input_bytes": 0,
        }

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                record["status"] = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = state["request_id"]
            await send(message)

        try:
            body, record["input_bytes"] = await read_body(scope, receive)
            if body is None:
                error = error_response(scope, 413, "Размер запроса превышает 4096 байт.")
                return await error(scope, receive, send_with_id)

            # Передаем проверенное тело в FastAPI ровно один раз.
            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                message = {"type": "http.request", "body": body, "more_body": False}
                body = None
                return message

            await self.app(scope, replay, send_with_id)
        except ConnectionAbortedError:
            record["status"] = 499
        finally:
            record["latency_ms"] = round(1000 * (perf_counter() - started), 4)
            for key in ("input_chars", "inference_ms", "label", "confidence"):
                record[key] = state.get(key)
            with service.log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
