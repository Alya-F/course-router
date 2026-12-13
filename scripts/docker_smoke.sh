#!/usr/bin/env bash
# Никаких внешних портов: проверяем HTTP по loopback внутри своего контейнера.
set -euo pipefail
cd "$(dirname "$0")/.."
image=course-router:1.0.0
ref=$(git rev-parse HEAD 2>/dev/null || true)
mkdir -p artifacts .state
tmp=$(mktemp -d .state/docker.XXXXXXXX)
container=""
cleanup() {
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null || true; fi
  rm -f "$tmp"/{candidate,rollback,restored,result}.json
  rmdir "$tmp" || true
}
trap cleanup EXIT
docker version --format 'Docker Server {{.Server.Version}}'
docker build --build-arg "CODE_REF=$ref" -t "$image" .
container=$(docker run -d --cpus=1 --memory=768m "$image")
smoke() {
  local kind="$1" expected="$2" i
  for i in {1..45}; do
    if docker exec "$container" python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=2)" 2>/dev/null; then
      docker exec "$container" python scripts/smoke.py --expect "$expected" > "$tmp/$kind.json"
      echo "$kind $expected OK"
      return 0
    fi
    sleep 1
  done
  docker logs --tail 30 "$container"
  return 1
}
smoke candidate char-v3
docker exec "$container" python -m pipeline activate --execution previous
docker restart -t 5 "$container" >/dev/null
smoke rollback char-v2
docker exec "$container" python -m pipeline activate --execution selected
docker restart -t 5 "$container" >/dev/null
smoke restored char-v3
python3 - "$tmp" "$image" "$(docker inspect --format '{{.Image}}' "$container")" "$(docker version --format '{{.Server.Version}}')" <<'PY'
import json
import sys
from pathlib import Path
folder = Path(sys.argv[1])
runs = [json.loads((folder / f"{step}.json").read_bytes()) for step in ("candidate", "rollback", "restored")]
if [s["execution"] for s in runs] != ["selected", "previous", "selected"] or runs[0]["model_sha256"] != runs[2]["model_sha256"]:
    raise RuntimeError("Откат или восстановление не подтверждены")
report = dict(tag=sys.argv[2], image_id=sys.argv[3], engine=sys.argv[4], cpu_limit=1, memory_mib=768, runs=runs)
path = folder / "result.json"
path.write_text(json.dumps(report, indent=2) + "\n")
path.replace("artifacts/docker.json")
PY
echo "Готово. Проверены выпуск, откат и восстановление в Docker."
