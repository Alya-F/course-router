"""Сервис загружает один проверенный выпуск при старте."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from app.telemetry import RequestAudit, error_response
from router.model import check_text, load_release, predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.meta = load_release()
    app.state.log = Path(os.getenv("ROUTER_LOG", ".state/requests.jsonl"))
    app.state.log.parent.mkdir(parents=True, exist_ok=True)
    app.state.log.touch(exist_ok=True)
    yield


app = FastAPI(title="Маршрутизатор обращений", lifespan=lifespan)
app.add_middleware(RequestAudit)


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: StrictStr = Field(min_length=1, max_length=500, examples=["Хочу вернуть деньги за курс"])

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return check_text(value)


class Reply(BaseModel):
    request_id: str
    version: str


class Health(Reply):
    status: Literal["ok"]


class Version(Reply):
    model_sha256: str
    execution: str
    run_id: str | None
    code_ref: str


class Prediction(Reply):
    label: Literal["refund", "certificate", "order", "course"]
    confidence: float = Field(ge=0, le=1)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    message = {400: "Не удалось прочитать тело запроса.", 404: "Маршрут не найден.",
               405: "Метод не поддерживается."}.get(exc.status_code, "Ошибка запроса.")
    response = error_response(request.scope, exc.status_code, message)
    if exc.headers and "Allow" in exc.headers:
        response.headers["Allow"] = exc.headers["Allow"]
    return response


@app.exception_handler(RequestValidationError)
async def bad_input(request: Request, exc: RequestValidationError):
    # Стандартный ответ валидатора может содержать исходное обращение.
    return error_response(
        request.scope, 422,
        "Ожидается только поле text со строкой из 1–500 символов "
        "с буквами и без управляющих символов.",
    )


@app.get("/health")
def health(request: Request) -> Health:
    return Health(status="ok", version=app.state.meta["version"], request_id=request.state.request_id)


@app.get("/version")
def version(request: Request) -> Version:
    return Version(**app.state.meta, request_id=request.state.request_id)


@app.post("/predict", response_model=Prediction)
def classify(ticket: Ticket, request: Request):
    request.state.input_chars = len(ticket.text)
    start = perf_counter()
    try:
        result = predict(app.state.model, ticket.text)
        reply = Prediction(**result, version=app.state.meta["version"], request_id=request.state.request_id)
    except Exception:
        # Не возвращаем текст исключения библиотеки или вход модели.
        return error_response(request.scope, 503, "Модель временно недоступна.")
    finally:
        request.state.inference_ms = round(1000 * (perf_counter() - start), 4)
    request.state.label = reply.label
    request.state.confidence = reply.confidence
    return reply
