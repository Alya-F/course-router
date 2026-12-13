"""Один ручной DAG. Airflow управляет зависимостями, ML работает в своей .venv."""

import hashlib
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.python import PythonOperator

ROOT = Path(__file__).resolve().parents[1]


def run_stage(stage, dag_run):
    conf = dag_run.conf or {}
    variant = conf.get("variant", "candidate")
    # Без явного execution все задачи одного DagRun вычисляют один и тот же ID.
    run_hash = hashlib.sha256(dag_run.run_id.encode()).hexdigest()[:20]
    execution = conf.get("execution", f"af-{run_hash}")
    if variant not in ("baseline", "stable", "candidate", "regression"):
        raise AirflowFailException("Неизвестный вариант модели")
    if not isinstance(execution, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", execution):
        raise AirflowFailException("Некорректный идентификатор запуска")

    command = [
        str(ROOT / ".venv/bin/python"), "-m", "pipeline", stage,
        f"--execution={execution}", f"--variant={variant}",
    ]
    result = subprocess.run(command, cwd=ROOT, timeout=300)
    if stage == "validate" and result.returncode == 2:
        raise AirflowFailException(f"Выпуск {execution} заблокирован по качеству")
    result.check_returncode()


with DAG(
    dag_id="course_router",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
) as dag:
    prepare, evaluate, validate, publish = [
        PythonOperator(
            task_id=stage,
            python_callable=run_stage,
            op_kwargs={"stage": stage},
            retries=0,
            do_xcom_push=False,
        )
        for stage in ("prepare", "evaluate", "validate", "publish")
    ]
    prepare >> evaluate >> validate >> publish
