"""Связываем выпуск с исходниками, данными, конфигурацией и окружением."""
import hashlib
import os
import platform
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version

from router.files import ROOT, sha
from router.model import CONFIG
from pipeline.quality import POLICY


def code_version():
    files = sorted(p for directory in ("router", "pipeline", "app", "dags", "scripts")
                   for p in (ROOT / directory).glob("*.py"))
    files.extend(sorted(ROOT.glob("requirements*.txt")))
    manifest = "".join(f"{p.relative_to(ROOT)} {sha(p)}\n" for p in files)
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = os.getenv("CODE_REF") or f"sha256-{digest}"
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,90}", commit):
        raise ValueError("Некорректный CODE_REF")
    return commit, digest


def provenance(variant, execution, track):
    code_ref, source_hash = code_version()
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "mlflow",
                 "pandas", "fastapi", "starlette", "pydantic", "uvicorn", "httpx", "pyarrow", "SQLAlchemy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {
        "execution": execution, "variant": variant, "track": track,
        "command": f"python -m pipeline run --variant {variant} --execution={execution}" + (" --track" if track else ""),
        "code_ref": code_ref, "source_sha256": source_hash,
        "python": platform.python_version(), "platform": platform.system() + "-" + platform.machine(),
        "packages": packages,
        "inputs": {name: sha(ROOT / name) for name in
                   ("data/train.csv", "eval/cases.jsonl", "eval/policy.json", "router/config.json")},
        "train_version": POLICY["train_version"], "eval_version": POLICY["eval_version"],
        "seed": CONFIG["seed"], "model": CONFIG["variants"][variant],
        "features": {"tfidf": True, "norm": "l2", "lowercase": True, "sublinear_tf": True},
        "estimator": ({"class": "DummyClassifier"} if variant == "regression" else
                      {"class": "LogisticRegression", "solver": "lbfgs", "max_iter": 500}),
    }
