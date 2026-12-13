#!/usr/bin/env bash
# Тот же сценарий выполняется в GitHub Actions. Рабочий выпуск не меняется.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
mkdir -p .state
ROUTER_HOME=$(mktemp -d "$PWD/.state/check.XXXXXXXX")
export ROUTER_HOME OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -m unittest discover -s tests -v
"$py" -m pipeline run --variant candidate --execution ci-good
result=0
"$py" -m pipeline run --variant regression --execution ci-bad || result=$?
[[ "$result" == 2 ]] || { echo "Не подтверждена ожидаемая блокировка, код $result"; exit 1; }
"$py" - <<'PY'
from router.files import home, read
from router.model import load_release
gate = read(home() / "runs/ci-bad/gate.json")
if (gate["passed"] or (home() / "releases/ci-bad").exists()
        or load_release()[1]["execution"] != "ci-good"):
    raise RuntimeError("Выпуск не защищен")
print("Quality gate: кандидат выпущен, деградация остановлена, активная версия сохранена.")
PY
