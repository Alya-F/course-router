"""Классификатор читает только текст. Базы покупателей и функций записи здесь нет."""
import unicodedata

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from router.files import ROOT, check_id, home, read, sha

LABELS = ["refund", "certificate", "order", "course"]
CONFIG = read(ROOT / "router/config.json")


def check_text(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 500:
        raise ValueError("Нужна строка длиной от 1 до 500 символов")
    if not any(c.isalpha() for c in value) or any(unicodedata.category(c).startswith("C") for c in value):
        raise ValueError("Нужен текст с буквами без управляющих символов")
    return value.strip()


def train(rows, variant):
    cfg = CONFIG["variants"][variant]
    features = TfidfVectorizer(
        analyzer=cfg["analyzer"], ngram_range=tuple(cfg["ngram_range"]),
        lowercase=True, sublinear_tf=True, norm="l2",
    )
    if "strategy" in cfg:
        classifier = DummyClassifier(strategy=cfg["strategy"])
    else:
        classifier = LogisticRegression(C=cfg["C"], solver="lbfgs", max_iter=500, random_state=CONFIG["seed"])
    model = Pipeline([("tfidf", features), ("classifier", classifier)])
    return model.fit([row["text"] for row in rows], [row["label"] for row in rows])


def predict(model, text):
    scores = model.predict_proba([text])[0]
    best = int(scores.argmax())
    return {"label": str(model.classes_[best]), "confidence": round(float(scores[best]), 6)}


def release(execution):
    directory = home() / "releases" / check_id(execution)
    meta = read(directory / "release.json")
    path = directory / "model.joblib"
    inputs = read(directory / "inputs.json")
    report = read(directory / "report.json")
    gate = read(directory / "gate.json")
    valid = (
        meta["execution"] == inputs["execution"] == execution
        and meta["version"] == inputs["model"]["version"] == report["version"]
        and meta["code_ref"] == inputs["code_ref"]
        and meta["model_sha256"] == report["model_sha256"] == sha(path)
        and report["inputs_sha256"] == sha(directory / "inputs.json")
        and gate["passed"] is True and gate["report_sha256"] == sha(directory / "report.json")
        and meta["gate_sha256"] == sha(directory / "gate.json")
    )
    if not valid:
        raise ValueError("Нарушена целостность выпуска")
    return path, meta


def load_release():
    active = read(home() / "active.json")
    path, meta = release(active["execution"])
    if active != meta:
        raise ValueError("Указатель активной версии не совпадает с выпуском")
    # joblib допускает исполнение кода. Разрешены только свои локальные выпуски.
    return joblib.load(path), meta
