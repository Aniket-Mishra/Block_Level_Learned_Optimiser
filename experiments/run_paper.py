"""Shared or separate learned-optimizer experiments using paper_config.py."""

import argparse
import csv
import json
import random
import shutil
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import Subset
import utils
from exp_runner_1_1_config import DATASET_CONFIGS, create_run_directory
from exp_runner_1_1_fn_setup import (
    _init_method,
    _load_data,
    _scalability_metrics,
    _set_reproducibility,
)
from paper_config import (
    MODEL_KEYS,
    PAPER_CONFIG,
    PAPER_PLANS,
    PAPER_VARIANTS,
    make_paper_config,
)
from profiler import profile_task, read_gpu_peak_mb, reset_gpu_stats, throughput_summary

from block_level_learned_optimization.training_utils import CustomLRScheduler


def split_validation_task(task_data, support_shots):
    labels = getattr(task_data, "targets", None)
    if labels is None:
        labels = [label for _, label in task_data]
    labels = torch.as_tensor(labels)
    generator = torch.Generator().manual_seed(0)
    training_indices, validation_indices = [], []
    for label in labels.unique(sorted=True):
        indices = (labels == label).nonzero().flatten()
        indices = indices[torch.randperm(len(indices), generator=generator)]
        count = max(support_shots + 1, len(indices) // 5)
        if len(indices) - count < support_shots + 1:
            raise ValueError(
                "Each class needs enough images for disjoint training/validation episodes"
            )
        validation_indices.extend(indices[:count].tolist())
        training_indices.extend(indices[count:].tolist())
    return Subset(task_data, training_indices), Subset(task_data, validation_indices)


def evaluate_task(method, data, task_id, seed, **evaluation_options):
    """Use the same episodes at every snapshot without perturbing training RNGs."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            _set_reproducibility(seed + task_id)
            return method.evaluate(data, task_id, **evaluation_options)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def build_methods(configs, share_transformer, transformer_state=None):
    methods, schedulers = {}, {}
    shared_transformer, shared_optimizer, shared_scheduler = None, None, None
    for config in configs:
        _set_reproducibility(config["seed"])
        method = _init_method(
            config,
            0,
            config["device"],
            transformer=shared_transformer,
            transformer_optimizer=shared_optimizer,
        )
        if transformer_state is not None and shared_transformer is None:
            method.transformer_model.load_state_dict(transformer_state, strict=True)
        scheduler = shared_scheduler or CustomLRScheduler(
            method.transformer_optimizer,
            config,
            task_id=0,
        )
        name = config["dataset"]
        methods[name], schedulers[name] = method, scheduler
        if share_transformer:
            shared_transformer = method.transformer_model
            shared_optimizer = method.transformer_optimizer
            shared_scheduler = scheduler
    return methods, schedulers


def save_checkpoint(path, configs, methods, schedulers, share_transformer, task_order):
    transformer_names = [next(iter(methods))] if share_transformer else methods
    checkpoint = {
        "configs": [{**config, "device": str(config["device"])} for config in configs],
        "share_transformer": share_transformer,
        "training_presets": configs[0].get(
            "training_presets", [config["dataset"] for config in configs]
        ),
        "task_order": task_order,
        "transformers": {
            "shared" if share_transformer else name: {
                "state_dict": methods[name].transformer_model.state_dict(),
                "optimizer_state_dict": methods[name].transformer_optimizer.state_dict(),
                "scheduler_state_dict": schedulers[name].state_dict(),
            }
            for name in transformer_names
        },
        "models": {
            name: {
                "state_dict": method.model.state_dict(),
                "optimizer_state_dict": method.model_optimizer.state_dict()
                if method.model_optimizer is not None
                else None,
                "init_std": method._init_std,
                "previous_task_score": method.previous_tsk_score,
                "task_id": method.task,
            }
            for name, method in methods.items()
        },
    }
    temporary_path = path.with_suffix(".tmp")
    states = [*checkpoint["models"].values(), *checkpoint["transformers"].values()]
    if any(
        torch.is_tensor(value) and not torch.isfinite(value).all()
        for state in states
        for value in state["state_dict"].values()
    ):
        raise FloatingPointError("Refusing to save a non-finite experiment checkpoint")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def run_experiment(
    configs,
    output_dir,
    share_transformer=True,
    transfer_from=None,
    final_test=False,
):
    configs = [
        {**config, "evaluation_split": "test" if final_test else "validation"}
        for config in configs
    ]
    names = [config["dataset"] for config in configs]
    if not names or len(set(names)) != len(names):
        raise ValueError("Select at least one dataset/model preset, without duplicates")
    transformer_state = None
    if transfer_from is not None:
        checkpoint = torch.load(transfer_from, map_location="cpu", weights_only=True)
        if len(checkpoint["transformers"]) != 1:
            raise ValueError(
                "Transfer requires a checkpoint containing one transformer"
            )
        source_names = set(checkpoint["training_presets"])
        if source_names.intersection(names):
            raise ValueError(
                "Held-out transfer presets must differ from the training presets"
            )
        target_keys = (
            *MODEL_KEYS,
            "plan",
            "dataset",
            "seed",
            "steps",
            "test_steps",
            "max_tasks",
            "log_interval",
            "profile_phase_timing",
            "checkpoint_interval",
            "k",
            "query_eval_mode",
            "evaluation_split",
        )
        source_config = {
            key: value
            for key, value in checkpoint["configs"][0].items()
            if key not in target_keys
        }
        configs = [
            {
                **source_config,
                **{key: value for key, value in config.items() if key in target_keys},
                "device": config["device"],
                "train_transformer": False,
                "training_presets": sorted(source_names),
                "source_seed": checkpoint["configs"][0].get(
                    "source_seed", checkpoint["configs"][0]["seed"]
                ),
            }
            for config in configs
        ]
        transformer_state = next(iter(checkpoint["transformers"].values()))[
            "state_dict"
        ]
        del checkpoint
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "share_transformer": share_transformer,
                "transfer_from": str(transfer_from) if transfer_from else None,
                "pairs": configs,
            },
            default=str,
            indent=2,
        )
    )

    device = torch.device(configs[0]["device"])
    if device.type == "cuda":
        with torch.cuda.device(device):
            reset_gpu_stats()
    run_started = time.perf_counter()
    methods, schedulers = build_methods(configs, share_transformer, transformer_state)
    training_data, testing_data, online_accuracy, task_profiles = {}, {}, {}, {}
    for config in configs:
        name = config["dataset"]
        _set_reproducibility(config["seed"])
        training, testing, labels, number_of_tasks = _load_data(config)
        count = min(config.get("max_tasks", number_of_tasks), number_of_tasks)
        if count < 1:
            raise ValueError("Each dataset must contain at least one task")
        splits = [split_validation_task(data, config["k"]) for data in training[:count]]
        training_data[name] = [data for data, _ in splits]
        testing_data[name] = (
            testing[:count] if final_test else [data for _, data in splits]
        )
        online_accuracy[name] = {}
        task_profiles[name] = {}
        directory = output_dir / name
        directory.mkdir()
        (directory / "task_labels.json").write_text(json.dumps(labels[:count]))
        (directory / "validation_split.json").write_text(
            json.dumps(
                {
                    task_id: {
                        "training": training.indices,
                        "validation": validation.indices,
                    }
                    for task_id, (training, validation) in enumerate(splits)
                }
            )
        )

    task_order = []
    for task_id, config in product(
        range(max(map(len, training_data.values()))), configs
    ):
        name = config["dataset"]
        if task_id >= len(training_data[name]):
            continue
        method = methods[name]
        print(f"Training {name}, task {task_id}")
        with profile_task(config, task_id, device, output_dir / name, reset_peaks=False) as profile:
            _, weights_info = method.fit(
                training_data[name][task_id],
                task_id,
                save_dir=output_dir / name,
                print_output=False,
                transformer_scheduler=schedulers[name],
                step_callback=profile.step,
            )
        task_profiles[name][task_id] = profile.result.summary()
        task_order.append(
            {"dataset": name, "task_id": task_id, "steps": weights_info["steps_run"]}
        )
        checkpoint_path = output_dir / "checkpoint.pth"
        save_checkpoint(
            checkpoint_path,
            configs,
            methods,
            schedulers,
            share_transformer,
            task_order,
        )
        snapshot_directory = output_dir / "checkpoints"
        snapshot_directory.mkdir(exist_ok=True)
        snapshot_path = snapshot_directory / f"task{task_id}_{name}.pth"
        temporary_snapshot = snapshot_path.with_suffix(".tmp")
        # Copy instead of re-serializing so each snapshot avoids a second torch.save.
        shutil.copyfile(checkpoint_path, temporary_snapshot)
        temporary_snapshot.replace(snapshot_path)
        evaluation_context = {
            "phase": "online",
            "training_dataset": name,
            "training_task_id": task_id,
            "outer_step": sum(task["steps"] for task in task_order),
            "evaluation_split": config["evaluation_split"],
        }
        online_accuracy[name][task_id] = {
            previous: evaluate_task(
                method, testing_data[name][previous], previous, config["seed"],
                save_dir=output_dir / name, evaluation_context=evaluation_context,
            )
            for previous in range(task_id + 1)
        }
        (output_dir / name / "online_accuracy.json").write_text(
            json.dumps(online_accuracy[name], indent=2)
        )

    results = []
    for config in configs:
        name = config["dataset"]
        method = methods[name]
        # Later pairs change shared weights, so every final score uses this same snapshot.
        evaluation_context = {
            "phase": "final",
            "training_dataset": task_order[-1]["dataset"],
            "training_task_id": task_order[-1]["task_id"],
            "outer_step": sum(task["steps"] for task in task_order),
            "evaluation_split": config["evaluation_split"],
        }
        final_accuracy = {
            task_id: evaluate_task(
                method, data, task_id, config["seed"],
                save_dir=output_dir / name, evaluation_context=evaluation_context,
            )
            for task_id, data in enumerate(testing_data[name])
        }
        count = len(final_accuracy)
        backward_transfer = (
            sum(
                score - online_accuracy[name][task_id][task_id]
                for task_id, score in final_accuracy.items()
            )
            / count
        )
        (output_dir / name / "final_accuracy.json").write_text(
            json.dumps(final_accuracy, indent=2)
        )
        transformer = method.transformer_model
        base_parameters = sum(
            parameter.numel() for parameter in method.model.parameters()
        )
        trainable_optimizer_parameters = sum(
            parameter.numel()
            for parameter in transformer.parameters()
            if parameter.requires_grad
        )
        size_metrics = _scalability_metrics(
            method.base_model_block_info,
            method.base_model_train_scope,
            base_parameters,
            transformer,
        )
        results.append(
            {
                "plan": config.get("plan", ""),
                "dataset": name,
                "seed": config["seed"],
                "meta_training_seed": config.get("source_seed", config["seed"]),
                "ablation_variant": config.get("ablation_variant", "base"),
                "evaluation_split": config["evaluation_split"],
                "evaluation_adaptation_updates": config["test_steps"] - 1,
                "log_interval": config.get("log_interval"),
                "share_transformer": share_transformer,
                "embedding_size": config["embedding_size"],
                "n_layers": config["n_layers"],
                "num_heads": config["num_heads"],
                "dim_feedforward": config["dim_feedforward"],
                "block_rows": config.get("block_rows"),
                "lr": config["lr"],
                "lr_inner": config["lr_inner"],
                "lr_transformer": config.get("lr_transformer", config["lr"]),
                "clamping_transformer": config.get("clamping_transformer", 1.0),
                "tasks": count,
                "steps_per_task": config["steps"],
                "outer_steps": sum(
                    task["steps"] for task in task_order if task["dataset"] == name
                ),
                "average_accuracy_final": sum(final_accuracy.values()) / count,
                "last_task_learning_accuracy": online_accuracy[name][count - 1][
                    count - 1
                ],
                "earlier_tasks_accuracy_final": (
                    sum(final_accuracy[task_id] for task_id in range(count - 1))
                    / (count - 1)
                    if count > 1
                    else None
                ),
                "BWT_final_mean": backward_transfer,
                "fit_time_s": sum(profile["time_s"] for profile in task_profiles[name].values()),
                **throughput_summary(task_profiles[name]),
                "transfer_from": str(transfer_from) if transfer_from else "",
                "base_model_params": base_parameters,
                "managed_params": method.base_model_train_scope["selected_total_parameters"],
                "block_count": method.base_model_block_info["total_blocks"],
                **size_metrics,
                "trainable_optimizer_params": trainable_optimizer_parameters,
                "frozen_optimizer_params": (
                    size_metrics["transformer_params"] - trainable_optimizer_parameters
                ),
                "trainable_task_encoder_params": sum(
                    parameter.numel()
                    for parameter in transformer.te_model.parameters()
                    if parameter.requires_grad
                ),
            }
        )
    save_checkpoint(
        output_dir / "checkpoint.pth",
        configs,
        methods,
        schedulers,
        share_transformer,
        task_order,
    )
    gpu_name, gpu_capacity, gpu_allocated, gpu_reserved = "", None, None, None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        gpu_capacity = round(
            torch.cuda.get_device_properties(device).total_memory / 1024**2, 2
        )
        with torch.cuda.device(device):
            gpu_allocated, gpu_reserved = read_gpu_peak_mb()
    run_time = time.perf_counter() - run_started
    for row in results:
        row.update(
            run_time_s=round(run_time, 2),
            gpu_name=gpu_name,
            gpu_capacity_mib=gpu_capacity,
            run_gpu_peak_allocated_mib=gpu_allocated,
            run_gpu_peak_reserved_mib=gpu_reserved,
        )
    metrics_path = output_dir / "metrics.csv"
    temporary_path = metrics_path.with_suffix(".tmp")
    with temporary_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary_path.replace(metrics_path)
    return results


def summarize_runs(output_root):
    rows = []
    for metrics_path in sorted(output_root.rglob("metrics.csv")):
        with metrics_path.open(newline="") as source:
            for row in csv.DictReader(source):
                run_directory = metrics_path.parent.relative_to(output_root)
                rows.append({"run_directory": str(run_directory), **row})
    if not rows:
        raise ValueError(f"No completed runs under {output_root}")
    columns = list(dict.fromkeys(column for row in rows for column in row))
    summary_path = output_root / "summary.csv"
    with summary_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} results to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize", type=Path, help="Collect completed runs under this directory"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--plan", choices=PAPER_PLANS, help="Named plan from paper_config.py"
    )
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--sweep", choices=("screen", "tune", "size"))
    parser.add_argument("--variants", nargs="+", choices=PAPER_VARIANTS)
    parser.add_argument(
        "--run-index", type=int, help="Run one zero-based entry from --dry-run"
    )
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument(
        "--profile-phase-timing", action=argparse.BooleanOptionalAction,
        help="Time individual training phases with CUDA synchronization (default: enabled)",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--transfer-from", type=Path)
    run_options = {
        "steps": int,
        "max_tasks": int,
        "test_steps": int,
        "embedding_size": int,
        "n_layers": int,
        "log_interval": int,
    }
    tuning_options = {
        "block_rows": int,
        "lr": float,
        "lr_inner": float,
        "lr_transformer": float,
        "clamping_transformer": float,
    }
    for setting, value_type in run_options.items():
        parser.add_argument(f"--{setting.replace('_', '-')}", type=value_type)
    for setting, value_type in tuning_options.items():
        parser.add_argument(f"--{setting.replace('_', '-')}", type=value_type, nargs="+")
    arguments = parser.parse_args()
    if arguments.summarize is not None:
        try:
            summarize_runs(arguments.summarize)
        except ValueError as error:
            parser.error(str(error))
        return
    plan_settings = PAPER_PLANS.get(arguments.plan, {})
    variants = arguments.variants or (
        list(PAPER_VARIANTS) if arguments.sweep == "screen" else ["base"]
    )
    sweeping = arguments.sweep is not None or len(variants) > 1
    if arguments.final_test and sweeping:
        parser.error(
            "Select configurations on validation data before running --final-test"
        )
    if arguments.sweep in ("tune", "size") and len(variants) > 1:
        parser.error("Choose one feature configuration before tuning or comparing sizes")
    size_override = (
        arguments.embedding_size is not None or arguments.n_layers is not None
    )
    if arguments.sweep == "size" and size_override:
        parser.error("The size sweep sets --embedding-size and --n-layers")

    tuning_values = {
        setting: getattr(arguments, setting)
        for setting in tuning_options
        if getattr(arguments, setting) is not None
    }
    sweep_values = {
        setting: values for setting, values in tuning_values.items() if len(values) > 1
    }
    cases = [("", {})]
    if arguments.sweep == "tune":
        if len(sweep_values) != 1:
            parser.error("Provide multiple values for exactly one setting with --sweep tune")
        [(setting, values)] = sweep_values.items()
        if len(set(values)) != len(values):
            parser.error("Tuning values must be distinct")
        cases = [(f"{setting}_{value}", {setting: value}) for value in values]
    elif sweep_values:
        parser.error("Multiple values for a setting require --sweep tune")
    if arguments.sweep == "size":
        cases = [
            ("", {"embedding_size": width, "n_layers": depth})
            for width, depth in ((16, 2), (32, 2), (16, 4), (32, 4))
        ]
    if arguments.transfer_from and (
        sweeping
        or arguments.variants
        or arguments.separate
        or plan_settings.get("share_transformer") is False
        or size_override
        or tuning_values
    ):
        parser.error("Frozen transfer uses the checkpoint's optimiser settings")

    settings = {**PAPER_CONFIG, **plan_settings}
    if arguments.plan:
        settings["plan"] = arguments.plan
    settings.update(
        {
            setting: getattr(arguments, setting)
            for setting in run_options
            if getattr(arguments, setting) is not None
        }
    )
    settings.update({setting: values[0] for setting, values in tuning_values.items()})
    if arguments.profile_phase_timing is not None:
        settings["profile_phase_timing"] = arguments.profile_phase_timing
    if arguments.datasets:
        settings["datasets"] = arguments.datasets
    if arguments.seeds:
        settings["seeds"] = arguments.seeds
    if arguments.separate:
        settings["share_transformer"] = False
    if arguments.transfer_from:
        settings["share_transformer"] = True
    if arguments.smoke:
        settings.update(steps=2, test_steps=2, max_tasks=1)
        settings["seeds"] = settings["seeds"][:1]
    runs = list(product(variants, cases, settings["seeds"]))
    run_indices = range(len(runs))
    if arguments.run_index is not None:
        if arguments.run_index not in run_indices:
            parser.error(f"--run-index must be between 0 and {len(runs) - 1}")
        run_indices = (arguments.run_index,)

    device, _ = utils.set_device()
    if arguments.require_cuda and not arguments.dry_run and device.type != "cuda":
        parser.error(
            "CUDA is unavailable. Check your GPU allocation and PyTorch environment."
        )
    if device.type == "cuda" and not arguments.dry_run:
        properties = torch.cuda.get_device_properties(device)
        print(f"CUDA device {properties.name}, {properties.total_memory / 1024**3:.2f} GiB")
    output_root = arguments.output_dir
    torch.set_num_threads(1)
    mode = "shared" if settings["share_transformer"] else "separate"
    if arguments.transfer_from:
        mode = "transfer"
    if arguments.final_test:
        mode = f"test_{mode}"
    if arguments.smoke:
        mode = f"smoke_{mode}"

    for run_index in run_indices:
        variant, (case_name, case_settings), seed = runs[run_index]
        run_settings = {**settings, **case_settings}
        try:
            configs = [
                {
                    **make_paper_config(name, run_settings, seed, variant),
                    "device": device,
                }
                for name in run_settings["datasets"]
            ]
        except ValueError as error:
            parser.error(str(error))
        if output_root is None:
            output_root = create_run_directory(dry_run=arguments.dry_run)
        run_name = mode
        if arguments.transfer_from is None:
            width, depth = run_settings["embedding_size"], run_settings["n_layers"]
            run_name = f"{mode}_{variant}_w{width}_d{depth}"
        if case_name:
            run_name = f"{run_name}_{case_name}"
        directory = output_root / run_name / f"seed{seed}"
        task_limit = run_settings.get("max_tasks", "all")
        description = (
            f"[{run_index}] {directory}: {run_settings['datasets']}, "
            f"{run_settings['steps']} steps/task, task limit {task_limit}, "
            f"log interval {configs[0]['log_interval']}"
        )
        if arguments.plan:
            description += f", plan {arguments.plan}"
        if arguments.transfer_from:
            print(f"{description}, frozen checkpoint {arguments.transfer_from}")
        else:
            print(
                f"{description}, lr={run_settings['lr']:g}, "
                f"lr_inner={run_settings['lr_inner']:g}, "
                f"lr_transformer={run_settings['lr_transformer']:g}, "
                f"block_rows={run_settings['block_rows']}, "
                f"clamping_transformer={run_settings['clamping_transformer']:g}"
            )
        if not arguments.dry_run:
            run_experiment(
                configs,
                directory,
                settings["share_transformer"],
                arguments.transfer_from,
                arguments.final_test,
            )


if __name__ == "__main__":
    main()
