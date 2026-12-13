import argparse
import json
import sys
from uuid import uuid4

from pipeline import stages
from router.model import CONFIG
from router.files import home, read


def main():
    parser = argparse.ArgumentParser(description="Оценка, проверка и публикация модели поддержки")
    parser.add_argument("step", choices=["prepare", "evaluate", "validate", "publish", "run", "activate"])
    parser.add_argument("--variant", choices=CONFIG["variants"], default="candidate")
    parser.add_argument("--execution")
    parser.add_argument("--track", action="store_true", help="включить локальный MLflow при подготовке")
    args = parser.parse_args()
    if args.step != "run" and not args.execution:
        parser.error("Нужен --execution")
    if args.track and args.step not in ("run", "prepare"):
        parser.error("--track задается для prepare или run")
    execution = args.execution or (args.variant + "-" + uuid4().hex[:12])
    try:
        if args.step == "activate":
            result = stages.activate(execution)
        elif args.step in ("run", "prepare"):
            result = getattr(stages, args.step)(args.variant, execution, args.track)
        else:
            result = getattr(stages, args.step)(args.variant, execution)
        if args.step in ("run", "publish", "activate"):
            pointer = home() / "active.json"
            active = read(pointer)["execution"] if pointer.exists() else None
            result = {**result, "active_execution": active}
            if active != execution:
                print("Выпуск уже существует. Для явного переключения используйте activate.", file=sys.stderr)
        print(json.dumps(result, ensure_ascii=False))
    except stages.Blocked as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
