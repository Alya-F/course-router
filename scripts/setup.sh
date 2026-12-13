#!/usr/bin/env bash
# Два независимых окружения, общая версия Python. Системные пакеты не меняются.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-python3.12}"
# Стандартное расположение локального Python 3.12 у uv на Apple Silicon.
mac_python="$HOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12"
if [[ -z "${PYTHON_BIN:-}" && -x "$mac_python" ]] && ! command -v python3.12 >/dev/null; then
  py="$mac_python"
fi
if [[ ! -x .venv/bin/python || ! -x .airflow-venv/bin/python ]]; then
  "$py" -c 'import sys; assert sys.version_info[:2] == (3,12), "Нужен Python 3.12"'
  [[ -x .venv/bin/python ]] || "$py" -m venv .venv
  [[ -x .airflow-venv/bin/python ]] || "$py" -m venv .airflow-venv
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
for env in .venv .airflow-venv; do
  req=requirements.txt
  if [[ "$env" == .airflow-venv ]]; then req=requirements-airflow.txt; fi
  "$env/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,12); print(sys.version)'
  "$env/bin/python" -m pip install -q --retries 3 -r "$req"
  "$env/bin/python" -m pip check
done
echo "Готово. Оба окружения установлены."
if command -v docker >/dev/null 2>&1; then
  docker version --format 'Docker Server {{.Server.Version}}' || echo 'Проверьте запуск Docker Desktop'
fi
