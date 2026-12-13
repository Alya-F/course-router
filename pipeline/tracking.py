"""MLflow хранит параметры и модель локально. Работа по сети не требуется."""
import os

import joblib

from router.files import ROOT, home, read, write

EXPERIMENT = "course-support-routing"
REGISTRY = "CourseTicketRouter"


def connect():
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    os.environ.setdefault("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "false")
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{home() / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow, MlflowClient()


def log_run(folder, meta, report, gate):
    mlflow, client = connect()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment:
        exp_id = experiment.experiment_id
    else:
        exp_id = client.create_experiment(EXPERIMENT, artifact_location=(home() / "mlartifacts").as_uri())

    tags = {
        "code_ref": meta["code_ref"], "source_sha256": meta["source_sha256"],
        "train_version": meta["train_version"], "eval_version": meta["eval_version"],
        "eval_sha256": meta["inputs"]["eval/cases.jsonl"], "model_sha256": report["model_sha256"],
        "execution": meta["execution"], "gate": "pass" if gate["passed"] else "blocked",
    }
    with mlflow.start_run(experiment_id=exp_id, run_name=meta["execution"], tags=tags) as run:
        mlflow.log_params({
            **meta["model"], **meta["features"], **meta["estimator"],
            "seed": meta["seed"], "python": meta["python"], "sklearn": meta["packages"]["scikit-learn"],
            "train_sha256": meta["inputs"]["data/train.csv"],
            "min_accuracy": gate["policy"]["min_accuracy"],
        })
        mlflow.log_metrics({
            "accuracy": report["accuracy"], "invalid_rejection": report["invalid_rejection"],
            "train_ms": report["train_ms"], "model_bytes": report["model_bytes"],
            "n_features": report["n_features"],
            **{f"recall_{key}": value for key, value in report["recall"].items()},
        })
        for name in ("inputs.json", "report.json", "gate.json"):
            mlflow.log_artifact(str(folder / name), artifact_path="evaluation")
        # В Registry попадает Pipeline с обученными TF-IDF и классификатором.
        model = joblib.load(folder / "model.joblib")
        example = ["Как получить сертификат?"]
        mlflow.sklearn.log_model(
            model, artifact_path="model",
            signature=mlflow.models.infer_signature(example, model.predict(example)),
            pip_requirements=(ROOT / "requirements-model.txt").read_text().splitlines(),
        )
        return {"experiment": EXPERIMENT, "experiment_id": exp_id, "run_id": run.info.run_id}


def register(folder, tracking):
    mlflow, client = connect()
    receipt = folder / "registry.json"
    if receipt.exists():
        return read(receipt)
    run_id = tracking["run_id"]
    logged = client.get_run(run_id)
    if (logged.info.status != "FINISHED" or logged.data.tags["gate"] != "pass"
            or logged.data.tags["model_sha256"] != read(folder / "report.json")["model_sha256"]
            or logged.data.tags["execution"] != folder.name):
        raise ValueError("MLflow run не совпадает с допущенной моделью")
    version = mlflow.register_model(f"runs:/{run_id}/model", REGISTRY)
    saved = client.get_model_version(REGISTRY, str(version.version))
    if saved.run_id != run_id or saved.status != "READY":
        raise RuntimeError("Registry не подтвердил версию")
    result = {**tracking, "registry_name": REGISTRY, "registry_version": str(version.version)}
    write(receipt, result)
    return result
