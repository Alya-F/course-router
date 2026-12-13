"""Сквозной прогон. Каждый запуск получает свой ID, старые выпуски остаются на диске."""
import json
import os
import shutil
from uuid import uuid4

from fastapi.testclient import TestClient
from sklearn.model_selection import StratifiedKFold, cross_validate

from app.main import app
from pipeline import stages
from pipeline.quality import dataset
from pipeline.tracking import REGISTRY, connect
from router.files import home, read, sha, write
from router.model import CONFIG, load_release, train
from scripts.summarize import summarize


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def train_cv(training, variant):
    # cross_validate клонирует Pipeline. На каждом разбиении словарь обучается заново.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
    metrics = cross_validate(
        train(training, variant), [r["text"] for r in training], [r["label"] for r in training],
        cv=cv, scoring=["accuracy", "neg_log_loss"], error_score="raise",
    )
    return {"accuracy_by_fold": metrics["test_accuracy"].tolist(),
            "accuracy": float(metrics["test_accuracy"].mean()),
            "log_loss": round(float(-metrics["test_neg_log_loss"].mean()), 6)}


def verify_logged_model(folder, client, mlflow, cases):
    tracking = read(folder / "tracking.json")
    run = client.get_run(tracking["run_id"])
    report = read(folder / "report.json")
    require(run.info.status == "FINISHED" and run.data.metrics["accuracy"] == report["accuracy"],
            "В MLflow не совпали статус или метрика")
    registered = folder / "registry.json"
    registry = read(registered) if registered.exists() else None
    if registry:
        version = registry["registry_version"]
        saved = client.get_model_version(REGISTRY, version)
        require(saved.status == "READY" and saved.run_id == run.info.run_id, "Нет связи с Registry")
        restored = mlflow.sklearn.load_model(f"models:/{REGISTRY}/{version}")
        texts = [c["text"] for c in cases if c["category"] != "invalid"]
        expected = [p["label"] for p in report["predictions"] if p["category"] != "invalid"]
        require(restored.predict(texts).tolist() == expected, "Модель из Registry дала другие ответы")
    return {
        **tracking, "status": run.info.status, "start_time_ms": run.info.start_time,
        "params": run.data.params, "metrics": run.data.metrics,
        "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
        "artifacts": sorted(a.path for path in ("evaluation", "model", "service")
                            for a in client.list_artifacts(run.info.run_id, path)),
        "registry": registry, "registry_predictions_verified": len(texts) if registry else 0,
    }


def api_check(meta, cases):
    """Каждый вход TestClient заново запускает lifespan и читает active.json."""
    folder = home() / "runs" / meta["execution"]
    rows = read(folder / "report.json")["predictions"]
    checks = []
    with TestClient(app) as client:
        require(client.get("/health").json()["status"] == "ok", "Сервис недоступен")
        version = client.get("/version").json()
        for key in ("version", "execution", "run_id", "model_sha256", "code_ref"):
            require(version[key] == meta[key], f"Расхождение версии по {key}")
        for case, ref in zip(cases, rows, strict=True):
            result = client.post("/predict", json={"text": case["text"]})
            status = 422 if case["category"] == "invalid" else 200
            answer = result.json()
            require(result.status_code == status and answer["version"] == meta["version"],
                    f"Неверный статус или версия {case['id']}")
            require(answer["request_id"] == result.headers["x-request-id"], "Нет связи с логом")
            require(answer.get("label", "reject") == ref["label"], "Прогноз API отличается от оценки")
            checks.append({"id": case["id"], "status": result.status_code, "request_id": answer["request_id"]})
    return {"execution": meta["execution"], "version": meta["version"],
            "model_sha256": meta["model_sha256"], "checks": checks}


def main():
    batch = uuid4().hex[:10]
    training, cases = dataset()
    folders, reports, released = {}, {}, {}
    log = home() / "runs" / f"demo-{batch}.jsonl"
    os.environ["ROUTER_LOG"] = str(log)
    for variant in ("baseline", "stable", "candidate", "regression"):
        execution = f"{batch}-{variant}"
        folder = home() / "runs" / execution
        folders[variant] = folder
        stages.prepare(variant, execution, track=True)
        report = stages.evaluate(variant, execution)
        if variant == "regression":
            previous = sha(home() / "active.json")
            try:
                stages.validate(variant, execution)
            except stages.Blocked:
                require(previous == sha(home() / "active.json") and not (home() / "releases" / execution).exists(),
                        "Блокировка повлияла на выпуск")
            else:
                raise RuntimeError("Деградация не вызвала блокировку")
        else:
            stages.validate(variant, execution)
            if variant in ("stable", "candidate"):
                released[variant] = stages.publish(variant, execution)
        reports[variant] = {"inputs": read(folder / "inputs.json"), "report": report,
                            "gate": read(folder / "gate.json")}
        if variant != "regression":
            reports[variant]["train_cv"] = train_cv(training, variant)
        print(variant, report["correct"], "/", report["total"], "gate", reports[variant]["gate"]["passed"])

    # Сначала проверяем фактически выбранный выпуск. Затем откат и восстановление.
    checks = [api_check(released["candidate"], cases)]
    for variant in ("stable", "candidate"):
        meta = stages.activate(released[variant]["execution"])
        checks.append(api_check(meta, cases))
    require(checks[0]["model_sha256"] == checks[2]["model_sha256"], "Не восстановлена исходная модель")
    records = [json.loads(s) for s in log.read_text(encoding="utf-8").splitlines()]
    by_id = {r["request_id"]: r for r in records}
    require(len(records) == len(by_id) == 3 * (len(cases) + 2), "Неполный журнал")
    mlflow, client = connect()
    for name, meta in released.items():
        subset = [r for r in records if r["execution"] == meta["execution"]]
        require(all(r["run_id"] == meta["run_id"] for r in subset), "Потеряна связь запроса с MLflow")
        for item in checks:
            if item["execution"] == meta["execution"]:
                for check in item["checks"]:
                    row = by_id[check["request_id"]]
                    require(row["status"] == check["status"] and row["execution"] == meta["execution"],
                            "Журнал не совпал с ответом")
        client.log_dict(meta["run_id"], {"requests": subset}, "service/requests.json")

    tracking = {k: verify_logged_model(v, client, mlflow, cases) for k, v in folders.items()}
    active = load_release()[1]
    require(active == released["candidate"], "Выбран не кандидат")
    output = home() / "evidence"
    write(output / "evaluation.json", reports)
    write(output / "mlflow.json", tracking)
    write(output / "release.json", {"active": active, "previous": released["stable"],
                                   "client": "FastAPI TestClient", "sequence": checks})
    shutil.copyfile(log, output / "requests.jsonl")
    write(output / "summary.json", summarize(records))
    print("Registry, все 20 входов API и откат проверены. Итоговый выпуск:", active["execution"])
    print("MLflow run:", active["run_id"], "Registry:", active["registry_version"])


if __name__ == "__main__":
    main()
