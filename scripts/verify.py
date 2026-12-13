"""Сверка среза для сдачи или новых результатов. Не изменяет исходные файлы."""
import argparse
import json
from collections import Counter

from pipeline.lineage import code_version
from pipeline.quality import POLICY, dataset, decision
from router.files import ROOT, home, read, sha
from router.model import LABELS
from scripts.summarize import summarize


def check(ok, where):
    if not ok:
        raise ValueError(f"Расхождение: {where}")


def verify(live=False):
    bundle = ROOT / "artifacts"
    evidence = home() / "evidence" if live else bundle
    _, cases = dataset()
    evaluation = read(evidence / "evaluation.json")
    tracking = read(evidence / "mlflow.json")
    release = read(evidence / "release.json")
    logs = [json.loads(s) for s in (evidence / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    history = read(bundle / "airflow.json")
    docker = read(bundle / "docker.json")
    _, source = code_version()
    check(len(set(t["run_id"] for t in tracking.values())) == 4, "MLflow ID")
    for name in ("baseline", "stable", "candidate", "regression"):
        info = evaluation[name]
        report, meta, gate = info["report"], info["inputs"], info["gate"]
        check(meta["source_sha256"] == source, name + " / исходники")
        check(all(sha(ROOT / f) == h for f, h in meta["inputs"].items()), name + " / данные")
        rows = report["predictions"]
        matrix = Counter()
        for case, r in zip(cases, rows, strict=True):
            check((r["id"], r["expected"], r["category"]) ==
                  (case["id"], case["expected"], case["category"]), "разметка")
            check(r["correct"] == (r["expected"] == r["label"]), "оценка")
            matrix[r["expected"], r["label"]] += 1
        for label in LABELS:
            row = report["matrix"][label]
            check(all(row[k] == matrix[label, k] for k in LABELS + ["reject"]), "матрица")
            check(row[label] / sum(row.values()) == report["recall"][label], "полнота")
        correct = sum(matrix[x, x] for x in LABELS)
        check(correct == report["correct"] and report["total"] == 16 and
              report["accuracy"] == correct / 16, "accuracy")
        check(report["invalid_rejection"] == matrix["reject", "reject"] / 4, "отказы")
        check(gate["policy"] == POLICY and gate["passed"] == decision(report)["passed"]
              == (name != "regression"), name + " / gate")
        run = tracking[name]
        check(run["status"] == "FINISHED" and run["metrics"]["accuracy"] == report["accuracy"]
              and run["tags"]["model_sha256"] == report["model_sha256"]
              and run["tags"]["code_ref"] == meta["code_ref"]
              and run["tags"]["eval_sha256"] == meta["inputs"]["eval/cases.jsonl"], name + " / MLflow")
        check("evaluation/report.json" in run["artifacts"] and "model/MLmodel" in run["artifacts"], "артефакты")
        if name in ("stable", "candidate"):
            ref = release["active" if name == "candidate" else "previous"]
            check(run["registry"]["run_id"] == ref["run_id"] == run["run_id"]
                  and run["registry"]["registry_version"] == ref["registry_version"]
                  and run["registry_predictions_verified"] == 16
                  and ref["model_sha256"] == report["model_sha256"]
                  and "service/requests.json" in run["artifacts"], "Registry")
    check(summarize(logs) == read(evidence / "summary.json"), "сводка")
    by_id = {r["request_id"]: r for r in logs}
    check(len(by_id) == len(logs) == 66, "число запросов")
    for variant, batch in zip(("candidate", "stable", "candidate"), release["sequence"], strict=True):
        report = evaluation[variant]["report"]
        check(batch["model_sha256"] == report["model_sha256"], "откат API")
        for r, entry in zip(report["predictions"], batch["checks"], strict=True):
            row = by_id[entry["request_id"]]
            check(r["id"] == entry["id"] and row["run_id"] == tracking[variant]["run_id"]
                  and row["version"] == report["version"] and (row["label"] or "reject") == r["label"]
                  and row["status"] == entry["status"] == (422 if r["label"] == "reject" else 200),
                  "запрос API")
    first, blocked, last = history["runs"]
    check(first["state"] == last["state"] == "success" and blocked["state"] == "failed"
          and blocked["tasks"]["publish"] == "upstream_failed"
          and blocked["tasks"]["validate"] == "failed"
          and blocked["active_after"] == first["execution"] == blocked["active_before"]
          and last["active_after"] == last["execution"]
          and all(r["source_sha256"] == source for r in history["runs"]), "Airflow")
    d = docker["runs"]
    check([x["version"] for x in d] == ["char-v3", "char-v2", "char-v3"]
          and d[0]["model_sha256"] == d[2]["model_sha256"]
          and all(x["ok"] and [t["status"] for t in x["checks"]] == [200, 200, 200, 422] for x in d),
          "Docker")
    print("Сверены данные, прогнозы, MLflow, Registry, API, журнал, Airflow и Docker.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="использовать новые результаты scripts.demo")
    verify(parser.parse_args().live)
