"""Общий протокол для CLI, CI и DAG. HTTP использует ту же проверку текста."""
import csv
import json
from collections import Counter
from time import perf_counter

from router.files import ROOT, read
from router.model import LABELS, check_text, predict

POLICY = read(ROOT / "eval/policy.json")


def dataset():
    with (ROOT / "data/train.csv").open(encoding="utf-8", newline="") as stream:
        training = list(csv.DictReader(stream))
    cases = [json.loads(s) for s in (ROOT / "eval/cases.jsonl").read_text(encoding="utf-8").splitlines()]
    if Counter(row["label"] for row in training) != {label: 20 for label in LABELS}:
        raise ValueError("Неверный состав train-1")
    expected = Counter(c["expected"] for c in cases)
    if expected != {**dict.fromkeys(LABELS, POLICY["valid_per_class"]), "reject": POLICY["invalid_count"]}:
        raise ValueError("Неверный состав eval")
    if {c["category"] for c in cases} != {"normal", "boundary", "invalid"}:
        raise ValueError("Неверные категории eval")
    if any((c["expected"] == "reject") != (c["category"] == "invalid") for c in cases):
        raise ValueError("Разметка отказов расходится с категорией")
    ids, phrases = set(), set()
    for row in training + cases:
        if not row["id"] or row["id"] in ids:
            raise ValueError("Отсутствует ID или найден дубликат")
        ids.add(row["id"])
        if row.get("category") == "invalid":
            continue
        key = "".join(c for c in check_text(row["text"]).casefold() if c.isalnum())
        if key in phrases:
            raise ValueError("Повтор текста внутри набора или пересечение с train")
        phrases.add(key)
    return training, cases


def score(model, cases):
    matrix = {label: dict.fromkeys(LABELS + ["reject"], 0) for label in LABELS}
    predictions = []
    rejected = 0
    for case in cases:
        expected = case["expected"]
        start = perf_counter()
        try:
            text = check_text(case["text"])
        except ValueError:
            response = {"label": "reject", "confidence": None}
        else:
            response = predict(model, text)
        latency = round((perf_counter() - start) * 1000, 5)
        actual = response["label"]
        if expected == "reject":
            rejected += int(actual == "reject")
        else:
            matrix[expected][actual] += 1
        predictions.append({
            "id": case["id"], "category": case["category"], "expected": expected,
            **response, "correct": actual == expected, "latency_ms": latency,
        })
    recall = {k: row[k] / sum(row.values()) for k, row in matrix.items()}
    correct = sum(matrix[k][k] for k in LABELS)
    total = sum(sum(row.values()) for row in matrix.values())
    return {
        "accuracy": correct / total, "correct": correct, "total": total,
        "recall": recall, "invalid_rejection": rejected / (len(cases) - total),
        "matrix": matrix, "predictions": predictions,
    }


def decision(report):
    checks = {
        "accuracy": report["accuracy"] >= POLICY["min_accuracy"],
        "recall": all(report["recall"][k] >= POLICY["min_class_recall"] for k in LABELS),
        "invalid": report["invalid_rejection"] == POLICY["required_invalid_rejection"],
    }
    return {"passed": all(checks.values()), "checks": checks, "policy": POLICY}
