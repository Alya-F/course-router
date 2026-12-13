"""Сигналы на окне последних запросов одной версии. Метки приходят отдельно."""
import argparse
import json
from pathlib import Path

from router.model import LABELS
from scripts.summarize import timings


def signals(log, verified, execution):
    rows = [r for r in log if r["execution"] == execution and r["route"] == "/predict"]
    recent = rows[-20:]
    labels = {}
    for pair in verified:
        if pair["label"] not in LABELS or pair["request_id"] in labels:
            raise ValueError("Неверная или повторная метка оператора")
        labels[pair["request_id"]] = pair["label"]
    labeled = [r for r in rows if r["status"] == 200 and r["request_id"] in labels][-20:]
    accuracy = None
    if len(labeled) == 20:
        accuracy = sum(r["label"] == labels[r["request_id"]] for r in labeled) / 20
    errors = sum(500 <= r["status"] < 600 for r in recent)
    latency = timings([r["latency_ms"] for r in recent])
    alerts = []
    if accuracy is not None and accuracy < 0.8:
        alerts.append("check_quality")
    if len(recent) == 20 and errors >= 2:
        alerts.append("check_failures")
    if len(recent) == 20 and latency["p95_ms"] > 250:
        alerts.append("check_latency")
    return {"execution": execution, "requests": len(recent), "errors_5xx": errors,
            "verified": len(labeled), "accuracy": accuracy, "latency": latency, "alerts": alerts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    def rows(path):
        return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]
    print(json.dumps(signals(rows(args.log), rows(args.labels) if args.labels else [], args.execution), indent=2))
