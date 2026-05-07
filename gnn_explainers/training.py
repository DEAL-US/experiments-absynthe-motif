from __future__ import annotations

import copy
import csv
import json
import os
import re
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn

from gnn_explainers.data import GraphSample, load_graphs, split_graphs
from gnn_explainers.model import build_model
from gnn_explainers.utils import set_seed


def require_mlflow() -> Any:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "MLflow is not installed. Install dependencies with "
            "'.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
        ) from exc
    return mlflow


def resolve_mlflow_tracking_uri(args) -> tuple[str, str]:
    if args.mlflow_tracking_uri:
        return args.mlflow_tracking_uri, "argument"

    env_tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_tracking_uri:
        return env_tracking_uri, "environment"

    return "sqlite:///mlflow.db", "default"


def resolve_mlflow_experiment(args) -> tuple[str, str]:
    if args.mlflow_experiment:
        return args.mlflow_experiment, "argument"

    env_experiment = os.getenv("MLFLOW_EXPERIMENT_NAME")
    if env_experiment:
        return env_experiment, "environment"

    return "graphml-gnn", "default"


def configure_mlflow(args, mlflow_module: Any) -> tuple[str, str, str, str]:
    tracking_uri, tracking_uri_source = resolve_mlflow_tracking_uri(args)
    experiment_name, experiment_source = resolve_mlflow_experiment(args)

    mlflow_module.set_tracking_uri(tracking_uri)
    mlflow_module.set_experiment(experiment_name)
    return tracking_uri, tracking_uri_source, experiment_name, experiment_source


def log_mlflow_metrics(
    mlflow_module: Any,
    metrics: dict[str, float | int | None],
    step: int | None = None,
) -> None:
    payload = {
        key: float(value)
        for key, value in metrics.items()
        if value is not None and not isinstance(value, bool)
    }
    if not payload:
        return

    if step is None:
        mlflow_module.log_metrics(payload)
        return

    mlflow_module.log_metrics(payload, step=step)


def create_optimizer(args, model: nn.Module) -> torch.optim.Optimizer:
    optimizer_name = args.optimizer.lower()

    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def compute_class_weights(
    samples: Iterable[GraphSample],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for sample in samples:
        counts += torch.bincount(sample.y, minlength=num_classes).to(torch.float32)

    if (counts == 0).any():
        raise ValueError(
            "At least one class is missing from the training split. "
            "Change the seed or provide more graphs."
        )

    weights = counts.sum() / (num_classes * counts)
    return weights.to(device)


def compute_binary_auroc(scores: torch.Tensor, targets: torch.Tensor) -> float | None:
    scores = scores.to(torch.float32).cpu()
    targets = targets.to(torch.bool).cpu()

    num_pos = int(targets.sum().item())
    num_neg = int((~targets).sum().item())
    if num_pos == 0 or num_neg == 0:
        return None

    sorted_indices = torch.argsort(scores, descending=True)
    sorted_scores = scores[sorted_indices]
    sorted_targets = targets[sorted_indices].to(torch.float32)

    true_positives = torch.cumsum(sorted_targets, dim=0)
    false_positives = torch.cumsum(1.0 - sorted_targets, dim=0)

    distinct_score_mask = torch.ones_like(sorted_scores, dtype=torch.bool)
    distinct_score_mask[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    threshold_indices = torch.nonzero(distinct_score_mask, as_tuple=False).squeeze(1)

    tpr = torch.cat(
        [
            torch.tensor([0.0], dtype=torch.float32),
            true_positives[threshold_indices] / num_pos,
        ]
    )
    fpr = torch.cat(
        [
            torch.tensor([0.0], dtype=torch.float32),
            false_positives[threshold_indices] / num_neg,
        ]
    )
    return float(torch.trapz(tpr, fpr).item())


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _forward(model: nn.Module, sample: GraphSample, device: torch.device) -> torch.Tensor:
    return model(
        sample.x.to(device),
        sample.edge_index.to(device),
        edge_weight=sample.edge_weight.to(device),
    )


def evaluate(
    model: nn.Module,
    samples: list[GraphSample],
    loss_fn: nn.Module,
    num_classes: int,
    label_names: list[str],
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_nodes = 0
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    with torch.no_grad():
        for sample in samples:
            logits = _forward(model, sample, device)
            targets = sample.y.to(device)
            loss = loss_fn(logits, targets)

            total_loss += float(loss.item()) * sample.num_nodes
            total_nodes += sample.num_nodes
            all_logits.append(logits.cpu())
            all_targets.append(targets.cpu())

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    preds = logits.argmax(dim=1)
    probs = torch.softmax(logits, dim=1)

    accuracy = float((preds == targets).float().mean().item())
    per_class: dict[str, dict[str, float | int | None]] = {}
    macro_f1 = 0.0
    auroc_values: list[float] = []

    for class_idx, label_name in enumerate(label_names):
        pred_mask = preds == class_idx
        true_mask = targets == class_idx

        tp = int((pred_mask & true_mask).sum().item())
        fp = int((pred_mask & ~true_mask).sum().item())
        fn = int((~pred_mask & true_mask).sum().item())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        auroc = compute_binary_auroc(probs[:, class_idx], true_mask)

        macro_f1 += f1
        if auroc is not None:
            auroc_values.append(auroc)
        per_class[label_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auroc": auroc,
            "support": int(true_mask.sum().item()),
        }

    macro_f1 /= num_classes
    macro_auroc = sum(auroc_values) / len(auroc_values) if auroc_values else None

    return {
        "loss": total_loss / max(total_nodes, 1),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_auroc": macro_auroc,
        "per_class": per_class,
        "num_nodes": total_nodes,
    }


def train_epoch(
    model: nn.Module,
    samples: list[GraphSample],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_nodes = 0

    for sample in samples:
        optimizer.zero_grad()
        logits = _forward(model, sample, device)
        targets = sample.y.to(device)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * sample.num_nodes
        total_nodes += sample.num_nodes

    return total_loss / max(total_nodes, 1)


def save_artifacts(
    artifact_dir: Path,
    artifact_stem: str,
    model: nn.Module,
    label_to_id: dict[str, int],
    config: dict[str, object],
    summary: dict[str, object],
) -> tuple[Path, Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / f"{artifact_stem}.pt"
    summary_path = artifact_dir / f"{artifact_stem}_summary.json"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "label_to_id": label_to_id,
            "config": config,
        },
        model_path,
    )

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return model_path, summary_path


def sanitize_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    if not sanitized:
        return "run"
    return sanitized


def build_artifact_stem(dataset_dir: Path, model_name: str) -> str:
    stem = sanitize_name(dataset_dir.name)
    if not stem:
        stem = "dataset"
    return f"{stem}_{sanitize_name(model_name)}"


def build_training_config(args, device: torch.device) -> dict[str, object]:
    perturbations = getattr(args, "perturbations", None)
    return {
        "dataset_dir": str(args.dataset_dir),
        "perturbations": None if perturbations is None else list(perturbations),
        "model": args.model,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "patience": args.patience,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "device": str(device),
    }


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{device_name}', but CUDA is not available. "
            "Use '--device auto' or '--device cpu'."
        )
    return torch.device(device_name)


def collect_split_metrics(split_name: str, metrics: dict[str, object]) -> dict[str, float | int | None]:
    return {
        f"{split_name}_loss": float(metrics["loss"]),
        f"{split_name}_accuracy": float(metrics["accuracy"]),
        f"{split_name}_macro_f1": float(metrics["macro_f1"]),
        f"{split_name}_macro_auroc": (
            None
            if metrics["macro_auroc"] is None
            else float(metrics["macro_auroc"])
        ),
        f"{split_name}_num_nodes": int(metrics["num_nodes"]),
    }


def build_sweep_search_space(args) -> dict[str, list[object]]:
    return {
        "model": list(args.sweep_models),
        "hidden_dim": list(args.sweep_hidden_dims),
        "num_layers": list(args.sweep_num_layers),
        "dropout": list(args.sweep_dropouts),
        "lr": list(args.sweep_lrs),
        "optimizer": list(args.sweep_optimizers),
        "weight_decay": list(args.sweep_weight_decays),
        "seed": list(args.sweep_seeds),
    }


def write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def write_sweep_results(artifact_dir: Path, results: list[dict[str, object]]) -> tuple[Path, Path]:
    json_path = write_json(artifact_dir / "sweep_results.json", results)
    csv_path = artifact_dir / "sweep_results.csv"
    fieldnames = sorted({key for row in results for key in row})

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in fieldnames})

    return json_path, csv_path


def build_trial_run_name(trial_index: int, trial: dict[str, object]) -> str:
    parts = [
        str(trial["model"]),
        f"h{trial['hidden_dim']}",
        f"l{trial['num_layers']}",
        f"d{trial['dropout']}",
        f"lr{trial['lr']}",
        f"wd{trial['weight_decay']}",
        str(trial["optimizer"]),
        f"s{trial['seed']}",
    ]
    suffix = "_".join(sanitize_name(part) for part in parts)
    return f"trial_{trial_index:03d}__{suffix}"


def run_training(
    args,
    *,
    use_mlflow: bool = False,
    run_name: str | None = None,
    nested_run: bool = False,
    artifact_dir: Path | None = None,
) -> dict[str, object]:
    set_seed(args.seed)
    device = resolve_device(args.device)
    artifact_dir = artifact_dir or args.artifact_dir

    mlflow_module: Any | None = None
    run_context = nullcontext()
    if use_mlflow:
        mlflow_module = require_mlflow()
        tracking_uri, tracking_uri_source, experiment_name, experiment_source = (
            configure_mlflow(args, mlflow_module)
        )
        if not nested_run:
            print(f"MLflow tracking URI: {tracking_uri} ({tracking_uri_source})")
            print(f"MLflow experiment: {experiment_name} ({experiment_source})")
        run_context = mlflow_module.start_run(run_name=run_name, nested=nested_run)

    with run_context:
        dataset_names = getattr(args, "dataset_names", None)
        perturbations = getattr(args, "perturbations", None)
        samples, label_to_id = load_graphs(
            args.dataset_dir,
            include=dataset_names,
            perturbations=perturbations,
        )
        label_names = [
            label for label, _ in sorted(label_to_id.items(), key=lambda item: item[1])
        ]

        train_samples, val_samples, test_samples = split_graphs(
            samples,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

        model = build_model(
            args.model,
            in_dim=1,
            hidden_dim=args.hidden_dim,
            out_dim=len(label_to_id),
            num_layers=args.num_layers,
            dropout=args.dropout,
        ).to(device)

        class_weights = compute_class_weights(train_samples, len(label_to_id), device=device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = create_optimizer(args, model)
        config = build_training_config(args, device)

        best_state = copy.deepcopy(model.state_dict())
        best_val_metrics: dict[str, object] | None = None
        best_epoch = 0
        epochs_without_improvement = 0

        print(f"Loaded {len(samples)} graphs from {args.dataset_dir}.")
        loaded_dataset_names = sorted({sample.name.split("/", 1)[0] for sample in samples})
        print("Dataset:", ", ".join(loaded_dataset_names))
        # print("Label mapping:", label_to_id)
        print("Model:", args.model)
        print("Optimizer:", args.optimizer)
        print("Device:", device)
        # print(
        #     "Split:",
        #     {
        #         "train": [sample.name for sample in train_samples],
        #         "val": [sample.name for sample in val_samples],
        #         "test": [sample.name for sample in test_samples],
        #     },
        # )
        # print("All node features are fixed to 1.0.")

        if mlflow_module is not None:
            mlflow_module.set_tags(
                {
                    "mode": "sweep_trial" if nested_run else "train",
                    "dataset_dir": str(args.dataset_dir),
                }
            )
            mlflow_module.log_params(config)
            mlflow_module.log_params(
                {
                    "num_graphs": len(samples),
                    "num_classes": len(label_to_id),
                    "train_graphs": len(train_samples),
                    "val_graphs": len(val_samples),
                    "test_graphs": len(test_samples),
                }
            )

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_samples, optimizer, loss_fn, device)
            train_metrics = evaluate(
                model, train_samples, loss_fn, len(label_to_id), label_names, device
            )
            val_metrics = evaluate(
                model, val_samples, loss_fn, len(label_to_id), label_names, device
            )

            improved = (
                best_val_metrics is None
                or float(val_metrics["macro_f1"]) > float(best_val_metrics["macro_f1"])
            )
            if improved:
                best_state = copy.deepcopy(model.state_dict())
                best_val_metrics = val_metrics
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epoch == 1 or epoch % 10 == 0 or improved:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_loss:.4f} "
                    f"train_acc={float(train_metrics['accuracy']):.4f} "
                    f"train_macro_f1={float(train_metrics['macro_f1']):.4f} "
                    f"train_macro_auroc={format_metric(train_metrics['macro_auroc'])} "
                    f"val_acc={float(val_metrics['accuracy']):.4f} "
                    f"val_macro_f1={float(val_metrics['macro_f1']):.4f} "
                    f"val_macro_auroc={format_metric(val_metrics['macro_auroc'])}"
                )

            if mlflow_module is not None:
                epoch_metrics = {
                    "train_loss": train_loss,
                    **collect_split_metrics("train", train_metrics),
                    **collect_split_metrics("val", val_metrics),
                }
                log_mlflow_metrics(mlflow_module, epoch_metrics, step=epoch)

            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

        model.load_state_dict(best_state)
        best_val_metrics = evaluate(
            model, val_samples, loss_fn, len(label_to_id), label_names, device
        )
        test_metrics = evaluate(model, test_samples, loss_fn, len(label_to_id), label_names, device)

        summary = {
            "dataset_dir": str(args.dataset_dir),
            "model": args.model,
            "seed": args.seed,
            "label_to_id": label_to_id,
            "splits": {
                "train": [sample.name for sample in train_samples],
                "val": [sample.name for sample in val_samples],
                "test": [sample.name for sample in test_samples],
            },
            "best_epoch": best_epoch,
            "validation": best_val_metrics,
            "test": test_metrics,
        }

        model_path, summary_path = save_artifacts(
            artifact_dir,
            build_artifact_stem(args.dataset_dir, args.model),
            model,
            label_to_id,
            config,
            summary,
        )

        active_run = mlflow_module.active_run() if mlflow_module is not None else None
        if mlflow_module is not None:
            log_mlflow_metrics(mlflow_module, {"best_epoch": best_epoch})
            log_mlflow_metrics(
                mlflow_module,
                collect_split_metrics("best_val", best_val_metrics),
            )
            log_mlflow_metrics(
                mlflow_module,
                collect_split_metrics("test", test_metrics),
            )
            mlflow_module.log_artifact(str(model_path), artifact_path="artifacts")
            mlflow_module.log_artifact(str(summary_path), artifact_path="artifacts")

        print("\nBest validation epoch:", best_epoch)
        print("Validation metrics:", json.dumps(best_val_metrics, indent=2))
        print("Test metrics:", json.dumps(test_metrics, indent=2))
        print(f"Artifacts saved to {artifact_dir.resolve()}")

        return {
            "config": config,
            "summary": summary,
            "best_epoch": best_epoch,
            "validation": best_val_metrics,
            "test": test_metrics,
            "artifact_dir": str(artifact_dir),
            "model_path": str(model_path),
            "summary_path": str(summary_path),
            "mlflow_run_id": None if active_run is None else active_run.info.run_id,
        }


def run_sweep(args) -> dict[str, object]:
    mlflow_module = require_mlflow()
    tracking_uri, tracking_uri_source, experiment_name, experiment_source = (
        configure_mlflow(args, mlflow_module)
    )
    print(f"MLflow tracking URI: {tracking_uri} ({tracking_uri_source})")
    print(f"MLflow experiment: {experiment_name} ({experiment_source})")

    search_space = build_sweep_search_space(args)
    search_space_path = None
    best_result_path = None
    results: list[dict[str, object]] = []

    keys = list(search_space)
    trials = [
        dict(zip(keys, values))
        for values in product(*(search_space[key] for key in keys))
    ]

    sweep_run_name = args.mlflow_run_name or f"{sanitize_name(args.dataset_dir.name)}_sweep"

    with mlflow_module.start_run(run_name=sweep_run_name) as parent_run:
        sweep_artifact_dir = args.artifact_dir / "sweeps" / parent_run.info.run_id
        sweep_artifact_dir.mkdir(parents=True, exist_ok=True)
        search_space_path = write_json(sweep_artifact_dir / "search_space.json", search_space)

        mlflow_module.set_tags(
            {
                "mode": "sweep",
                "dataset_dir": str(args.dataset_dir),
            }
        )
        mlflow_module.log_params(
            {
                "epochs": args.epochs,
                "patience": args.patience,
                "val_ratio": args.val_ratio,
                "test_ratio": args.test_ratio,
                "device": args.device,
                "sweep_total_trials": len(trials),
            }
        )
        mlflow_module.log_artifact(str(search_space_path), artifact_path="sweep")

        print(f"Starting MLflow sweep with {len(trials)} trials.")

        for trial_index, trial in enumerate(trials, start=1):
            trial_args = copy.copy(args)
            for key, value in trial.items():
                setattr(trial_args, key, value)

            trial_artifact_dir = sweep_artifact_dir / f"trial_{trial_index:03d}"
            trial_run_name = build_trial_run_name(trial_index, trial)
            print(f"[Trial {trial_index}/{len(trials)}] {trial}")

            try:
                trial_result = run_training(
                    trial_args,
                    use_mlflow=True,
                    run_name=trial_run_name,
                    nested_run=True,
                    artifact_dir=trial_artifact_dir,
                )
                results.append(
                    {
                        "trial_index": trial_index,
                        "status": "completed",
                        **trial,
                        "best_epoch": int(trial_result["best_epoch"]),
                        "val_accuracy": float(trial_result["validation"]["accuracy"]),
                        "val_macro_f1": float(trial_result["validation"]["macro_f1"]),
                        "val_macro_auroc": trial_result["validation"]["macro_auroc"],
                        "test_accuracy": float(trial_result["test"]["accuracy"]),
                        "test_macro_f1": float(trial_result["test"]["macro_f1"]),
                        "test_macro_auroc": trial_result["test"]["macro_auroc"],
                        "mlflow_run_id": trial_result["mlflow_run_id"],
                        "artifact_dir": trial_result["artifact_dir"],
                    }
                )
            except Exception as exc:
                print(f"[Trial {trial_index}/{len(trials)}] failed: {exc}")
                results.append(
                    {
                        "trial_index": trial_index,
                        "status": "failed",
                        **trial,
                        "error": str(exc),
                    }
                )

        results_json_path, results_csv_path = write_sweep_results(sweep_artifact_dir, results)
        mlflow_module.log_artifact(str(results_json_path), artifact_path="sweep")
        mlflow_module.log_artifact(str(results_csv_path), artifact_path="sweep")

        completed_results = [row for row in results if row["status"] == "completed"]
        log_mlflow_metrics(
            mlflow_module,
            {
                "completed_trials": len(completed_results),
                "failed_trials": len(results) - len(completed_results),
            },
        )

        if not completed_results:
            raise RuntimeError(
                "All sweep trials failed. Inspect MLflow and artifacts/sweeps for details."
            )

        best_result = max(
            completed_results,
            key=lambda row: (float(row["val_macro_f1"]), float(row["test_macro_f1"])),
        )
        best_result_path = write_json(sweep_artifact_dir / "best_result.json", best_result)
        mlflow_module.log_artifact(str(best_result_path), artifact_path="sweep")
        mlflow_module.log_params(
            {
                "best_model": best_result["model"],
                "best_hidden_dim": best_result["hidden_dim"],
                "best_num_layers": best_result["num_layers"],
                "best_dropout": best_result["dropout"],
                "best_lr": best_result["lr"],
                "best_optimizer": best_result["optimizer"],
                "best_weight_decay": best_result["weight_decay"],
                "best_seed": best_result["seed"],
            }
        )
        log_mlflow_metrics(
            mlflow_module,
            {
                "best_val_accuracy": float(best_result["val_accuracy"]),
                "best_val_macro_f1": float(best_result["val_macro_f1"]),
                "best_val_macro_auroc": (
                    None
                    if best_result["val_macro_auroc"] is None
                    else float(best_result["val_macro_auroc"])
                ),
                "best_test_accuracy": float(best_result["test_accuracy"]),
                "best_test_macro_f1": float(best_result["test_macro_f1"]),
                "best_test_macro_auroc": (
                    None
                    if best_result["test_macro_auroc"] is None
                    else float(best_result["test_macro_auroc"])
                ),
            },
        )

    print("\nSweep finished.")
    print("Best result:", json.dumps(best_result, indent=2))
    print(f"Sweep artifacts saved to {sweep_artifact_dir.resolve()}")

    return {
        "search_space_path": None if search_space_path is None else str(search_space_path),
        "best_result_path": None if best_result_path is None else str(best_result_path),
        "results": results,
        "best_result": best_result,
        "artifact_dir": str(sweep_artifact_dir),
    }
