"""Файлы одного запуска неизменяемы при повторе. У каждой попытки есть свой ID."""
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import joblib

from pipeline.lineage import provenance
from pipeline.quality import dataset, decision, score
from router.files import check_id, home, read, sha, write
from router.model import release, train


class Blocked(Exception):
    """Отдельный исход: метрики посчитаны, но модель выпускать нельзя."""


def prepare(variant, execution, track=False):
    training, cases = dataset()
    folder = home() / "runs" / check_id(execution)
    metadata = provenance(variant, execution, track)
    metadata.update(train_count=len(training), eval_count=len(cases))
    path = folder / "inputs.json"
    if path.exists() and read(path) != metadata:
        raise ValueError("ID занят другим запуском. Выберите новый --execution")
    if not path.exists():
        write(path, metadata)
    return metadata


def inputs(variant, execution):
    folder = home() / "runs" / check_id(execution)
    meta = read(folder / "inputs.json")
    current = provenance(variant, execution, meta["track"])
    if any(meta[key] != value for key, value in current.items()):
        raise ValueError("Изменились входы. Начните новый запуск с prepare")
    return folder, meta


def evaluate(variant, execution):
    folder, meta = inputs(variant, execution)
    report_path = folder / "report.json"
    model_path = folder / "model.joblib"
    if report_path.exists():
        return checked_report(folder)
    training, cases = dataset()
    start = perf_counter()
    model = train(training, variant)
    train_ms = round((perf_counter() - start) * 1000, 4)
    joblib.dump(model, model_path, compress=3)
    report = score(joblib.load(model_path), cases)
    report.update(version=meta["model"]["version"], model_sha256=sha(model_path),
                  model_bytes=model_path.stat().st_size, train_ms=train_ms,
                  n_features=len(model[0].vocabulary_), inputs_sha256=sha(folder / "inputs.json"))
    write(report_path, report)
    return report


def checked_report(folder):
    report = read(folder / "report.json")
    if (report["model_sha256"] != sha(folder / "model.joblib")
            or report["inputs_sha256"] != sha(folder / "inputs.json")):
        raise ValueError("После оценки изменились модель или исходная конфигурация")
    return report


def validate(variant, execution):
    folder, meta = inputs(variant, execution)
    report = checked_report(folder)
    # Независимый пересчет ловит правку метрик между evaluate и validate.
    _, cases = dataset()
    fresh = score(joblib.load(folder / "model.joblib"), cases)
    if any(fresh[k] != report[k] for k in fresh if k != "predictions"):
        raise ValueError("Повторная оценка модели расходится с отчетом")
    def outcomes(rows):
        return [{k: v for k, v in row.items() if k != "latency_ms"} for row in rows]
    if outcomes(fresh["predictions"]) != outcomes(report["predictions"]):
        raise ValueError("В отчете изменены ответы модели")
    if report["version"] != meta["model"]["version"]:
        raise ValueError("В отчете другая версия")
    gate = decision(report)
    gate["report_sha256"] = sha(folder / "report.json")
    path = folder / "gate.json"
    if path.exists() and read(path) != gate:
        raise ValueError("Отчет изменился после валидации")
    write(path, gate)
    if meta["track"] and not (folder / "tracking.json").exists():
        from pipeline.tracking import log_run
        write(folder / "tracking.json", log_run(folder, meta, report, gate))
    if not gate["passed"]:
        raise Blocked(f"Версия {report['version']} заблокирована: {gate['checks']}")
    return gate


def activate(execution):
    """Откат возможен только к уже опубликованному и целому артефакту."""
    _, meta = release(execution)
    write(home() / "active.json", meta)
    return meta


def publish(variant, execution):
    folder, meta = inputs(variant, execution)
    report = checked_report(folder)
    gate = read(folder / "gate.json")
    expected = {**decision(report), "report_sha256": sha(folder / "report.json")}
    if gate != expected or not expected["passed"]:
        raise Blocked("Нет действительного разрешения на выпуск")
    root = home() / "releases"
    destination = root / execution
    if destination.exists():
        _, previous = release(execution)
        if previous["model_sha256"] != report["model_sha256"]:
            raise ValueError("Другой выпуск с тем же ID")
        # Запоздалый повтор старой задачи не должен отменять последующий выпуск.
        return previous

    tracking = {"run_id": None}
    if meta["track"]:
        from pipeline.tracking import register
        tracking = register(folder, read(folder / "tracking.json"))
    result = {
        "execution": execution, "version": report["version"], "code_ref": meta["code_ref"],
        "model_sha256": report["model_sha256"], "gate_sha256": sha(folder / "gate.json"), **tracking,
    }
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staging = Path(temp)
        for name in ("model.joblib", "inputs.json", "report.json", "gate.json"):
            shutil.copyfile(folder / name, staging / name)
        write(staging / "release.json", result)
        staging.rename(destination)
    return activate(execution)


def run(variant, execution, track=False):
    prepare(variant, execution, track)
    evaluate(variant, execution)
    validate(variant, execution)
    return publish(variant, execution)
