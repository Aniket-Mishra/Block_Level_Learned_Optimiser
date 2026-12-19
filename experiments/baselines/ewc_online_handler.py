"""Online EWC baseline handler.

A single running diagonal Fisher (discounted by gamma) and one parameter
snapshot, so memory does not grow with the number of tasks.

Reference:
    Schwarz et al., "Progress & Compress: A scalable framework for
    continual learning", ICML 2018.
"""

import random
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import utils
from models import base_models
from profiler import profile_task
from baselines.baseline_handler import (
    load_split_datasets,
    evaluate_on_tasks,
    evaluate_future_tasks,
    apply_pred_strategy,
    resolve_training_layers,
    make_adam_optimizer,
    compute_equivalent_epochs,
    compute_fisher,
    build_results_row,
)


def update_online_fisher(old_fisher, new_fisher, gamma):
    """Discount previous precision and add the current task's Fisher (Eq. 9)."""
    return {
        name: gamma * old_fisher[name] + value
        if old_fisher is not None and name in old_fisher else value.clone()
        for name, value in new_fisher.items()
    }


def ewc_penalty(model, fisher, saved_params, method_param_names):
    penalty = 0.0
    for name, param in model.named_parameters():
        if name in method_param_names and name in fisher:
            penalty += (fisher[name] * (param - saved_params[name]).pow(2)).sum()
    return penalty


def train_one_epoch(model, train_ds, optimizer, adam_optimizer, criterion,
                    device, batch_size, ewc_lambda, fisher, saved_params,
                    method_param_names, step_callback=None):
    model.train()
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        if adam_optimizer is not None:
            adam_optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        if fisher is not None and saved_params is not None:
            loss = loss + (ewc_lambda / 2.0) * ewc_penalty(
                model, fisher, saved_params, method_param_names
            )

        loss.backward()
        optimizer.step()
        if adam_optimizer is not None:
            adam_optimizer.step()
        if step_callback is not None:
            step_callback(len(x))


def handler(args):
    config = vars(args)
    ds_name = config["dataset"]
    print(f"\n##### Baseline: ewc_online on {ds_name}")

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_datasets, test_datasets, task_labels, n_tasks = (
        load_split_datasets(config)
    )

    model = base_models.__dict__[config["model_class"]](
        config, n_heads=None, n_classes=config["n"]
    ).to(device)
    train_scope, scope_tokens = apply_pred_strategy(model, config)

    method_params, adam_params = resolve_training_layers(model, config)
    method_param_names = {n for n, _ in method_params}
    adam_optimizer = make_adam_optimizer(adam_params, config)

    criterion = nn.CrossEntropyLoss()
    baseline_lr = config.get("baseline_lr", config.get("lr", 1e-3))
    optimizer = torch.optim.Adam(
        [p for _, p in method_params], lr=baseline_lr
    )

    ewc_lambda = config.get("ewc_lambda", 400.0)
    ewc_gamma = config.get("ewc_gamma", 1.0)
    base_params = sum(p.numel() for p in model.parameters())

    online_fisher = None
    saved_params = None
    previous_tasks_acc = {}
    future_tasks_acc = {}
    task_times = {}
    task_profiles = {}
    start_time = time.time()

    base_epochs, warmup_epochs = compute_equivalent_epochs(
        config, len(train_datasets[0])
    )

    for task_idx in range(n_tasks):
        epochs_this_task = (
            base_epochs + warmup_epochs if task_idx == 0 else base_epochs
        )
        print(f"Task {task_idx}/{n_tasks} (epochs={epochs_this_task})")
        task_start = time.time()

        with profile_task(config, task_idx, device) as p:
            for epoch in tqdm(range(epochs_this_task), desc=f"task {task_idx}", leave=False):
                train_one_epoch(
                    model, train_datasets[task_idx], optimizer,
                    adam_optimizer, criterion, device,
                    config["train_mb_size"], ewc_lambda,
                    online_fisher, saved_params, method_param_names, step_callback=p.step,
                )

            new_fisher = compute_fisher(
                model, train_datasets[task_idx], device,
                config["eval_mb_size"], method_param_names,
            )
            online_fisher = update_online_fisher(
                online_fisher, new_fisher, ewc_gamma
            )
            saved_params = {
                n: p.data.clone()
                for n, p in model.named_parameters()
                if n in method_param_names
            }

        task_profiles[task_idx] = p.result.summary()

        previous_tasks_acc[task_idx] = evaluate_on_tasks(
            model, test_datasets, task_idx, device, config["eval_mb_size"]
        )
        if task_idx + 1 < n_tasks:
            future_tasks_acc[task_idx] = evaluate_future_tasks(
                model, test_datasets, task_idx, n_tasks, device,
                config["eval_mb_size"]
            )

        task_times[task_idx] = round(time.time() - task_start, 2)

    total_time = time.time() - start_time

    metrics = utils.compute_all_metrics(
        previous_tasks_acc=previous_tasks_acc,
        future_tasks_acc=future_tasks_acc,
        task_times=task_times,
        n_tasks=n_tasks,
        total_time=total_time,
        base_params=base_params,
        transformer_params=0,
    )

    print(f"avg_acc_final={metrics['average_accuracy_final']}")
    print(f"bwt={metrics['bwt_avg_over_time']}")
    print(f"fwt={metrics['mean_future_accuracy_over_time']}")

    return build_results_row(
        config, "ewc_online", metrics, train_scope, task_profiles,
        base_params, extra={
            "ewc_lambda": ewc_lambda,
            "ewc_gamma": ewc_gamma,
            "n_tasks": n_tasks,
        }
    )
