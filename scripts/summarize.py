"""Сводка по JSONL. p95 — наблюдение с рангом ceil(0,95 × n)."""
import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean


def timings(values):
    if not values:
        return None
    return {
        "n": len(values),
        "mean_ms": round(mean(values), 4),
        "p95_ms": sorted(values)[ceil(0.95 * len(values)) - 1],
        "max_ms": max(values),
    }


def summarize(rows):
    predictions = [r for r in rows if r["route"] == "/predict"]
    return {
        "requests": len(rows),
        "versions": dict(Counter(r["version"] for r in rows)),
        "statuses": dict(Counter(str(r["status"]) for r in rows)),
        "errors_4xx": sum(400 <= r["status"] < 500 for r in rows),
        "errors_5xx": sum(500 <= r["status"] < 600 for r in rows),
        "latency": timings([r["latency_ms"] for r in rows]),
        "predict": {
            "requests": len(predictions),
            "latency": timings([r["latency_ms"] for r in predictions]),
            "inference": timings([r["inference_ms"] for r in predictions if r["inference_ms"] is not None]),
            "max_input_bytes": max((r["input_bytes"] for r in predictions), default=0),
            "labels": dict(Counter(r["label"] for r in predictions if r["label"])),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    print(json.dumps(summarize(rows), indent=2))
