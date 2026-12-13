"""Запуск из корня проекта: .airflow-venv/bin/python scripts/airflow_demo.py."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/airflow.json"
STAGES = ("prepare", "evaluate", "validate", "publish")


def setup(home):
    # Миграция должна выполняться только в учебной базе проекта.
    for key in list(os.environ):
        if key.startswith("AIRFLOW__"):
            del os.environ[key]
    airflow_home = ROOT / ".state/airflow"
    airflow_home.mkdir(exist_ok=True, parents=True)
    home.mkdir(exist_ok=False, parents=True)
    os.environ.update(
        AIRFLOW_HOME=str(airflow_home),
        AIRFLOW_CONFIG=str(airflow_home / "airflow.cfg"),
        AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=f"sqlite:///{airflow_home}/airflow.db",
        AIRFLOW__CORE__DAGS_FOLDER=str(ROOT / "dags"),
        AIRFLOW__CORE__LOAD_EXAMPLES="False",
        AIRFLOW__CORE__EXECUTOR="SequentialExecutor",
        ROUTER_HOME=str(home),
    )
    subprocess.run([sys.executable, "-m", "airflow", "db", "migrate"], cwd=ROOT, check=True)


def snapshot(home):
    """Хеш каждого сохраненного файла, включая метаданные старых выпусков."""
    root = home / "releases"
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def checked_run(dag, home, variant, execution):
    pointer = home / "active.json"
    before = pointer.read_bytes() if pointer.exists() else None
    old_files = snapshot(home)
    run = dag.test(run_conf={"variant": variant, "execution": execution})
    tasks = {ti.task_id: ti.state for ti in run.get_task_instances()}

    # Сверяем фактические состояния с ожидаемыми. Любая другая ошибка прерывает демо.
    blocked = variant == "regression"
    expected = dict.fromkeys(STAGES, "success")
    if blocked:
        expected.update(validate="failed", publish="upstream_failed")
    if tasks != expected or run.state != ("failed" if blocked else "success"):
        raise RuntimeError(f"Неожиданный результат {run.run_id}: {run.state}, {tasks}")
    folder = home / "runs" / execution
    inputs = json.loads((folder / "inputs.json").read_bytes())
    evaluation = json.loads((folder / "report.json").read_bytes())
    gate = json.loads((folder / "gate.json").read_bytes())
    passed = gate["passed"]
    if not isinstance(passed, bool) or passed == blocked:
        raise RuntimeError("Решение о выпуске расходится с результатом DAG")

    files = snapshot(home)
    if any(files.get(name) != digest for name, digest in old_files.items()):
        raise RuntimeError("Старый выпуск изменен или удален")
    after = pointer.read_bytes()
    active = json.loads(after)
    if blocked:
        if before != after or old_files != files or (home / "releases" / execution).exists():
            raise RuntimeError("Заблокированная модель повлияла на выпуск")
    elif active["execution"] != execution or active["model_sha256"] != files[f"{execution}/model.joblib"]:
        raise RuntimeError("Активная версия не совпадает с опубликованной моделью")

    return {
        "execution": execution,
        "variant": variant,
        "version": evaluation["version"],
        "code_ref": inputs["code_ref"],
        "source_sha256": inputs["source_sha256"],
        "inputs_sha256": inputs["inputs"],
        "accuracy": evaluation["accuracy"],
        "dag_run_id": run.run_id,
        "state": run.state,
        "tasks": {stage: tasks[stage] for stage in STAGES},
        "gate_passed": passed,
        "gate_checks": gate["checks"],
        "active_before": json.loads(before)["execution"] if before else None,
        "active_after": active["execution"],
        "active_version": active["version"],
        "models_sha256": {
            name.split("/")[0]: digest for name, digest in files.items() if name.endswith("/model.joblib")
        },
        "previous_files_verified": len(old_files),
    }


def main():
    batch = uuid4().hex[:12]
    home = ROOT / ".state/airflow-demo" / batch
    setup(home)

    # Airflow читает переменные окружения при импорте, поэтому сначала setup().
    sys.path.insert(0, str(ROOT / "dags"))
    import airflow
    from course_router import dag

    edges = sorted((t.task_id, dst) for t in dag.tasks for dst in t.downstream_task_ids)
    if edges != sorted(zip(STAGES, STAGES[1:])):
        raise RuntimeError(f"Ошибка в зависимостях DAG: {edges}")
    runs = [
        checked_run(dag, home, variant, f"af-{batch}-{i}")
        for i, variant in enumerate(("candidate", "regression", "candidate"), 1)
    ]
    same = ("version", "code_ref", "source_sha256", "inputs_sha256", "accuracy")
    if len({r["dag_run_id"] for r in runs}) != 3 or any(runs[0][k] != runs[2][k] for k in same):
        raise RuntimeError("Не удалось подтвердить повторный прогон той же версии")

    report = {"airflow_version": airflow.__version__, "dag_id": dag.dag_id, "edges": edges, "runs": runs}
    OUTPUT.parent.mkdir(exist_ok=True)
    temp = OUTPUT.with_suffix(f".{batch}.tmp")
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)
    print("Ожидаемая блокировка и два успешных запуска проверены. Отчет в artifacts/airflow.json")


if __name__ == "__main__":
    main()
