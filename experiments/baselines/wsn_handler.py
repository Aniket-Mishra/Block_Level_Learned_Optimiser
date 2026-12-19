"""WSN (Winning SubNetworks) baseline handler.

Uses the shared benchmark backbones. Trainable scores select a binary
mask on every forward pass, and previously selected weights stay fixed.
Evaluation uses the saved mask and buffers for each learned task.

Reference:
    Kang et al., ICML 2022. https://github.com/ihaeyong/WSN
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
    build_results_row,
)


@torch.no_grad()
def compute_task_mask(scores, sparsity):
    """Select exactly the top fraction of the learned scores per tensor."""
    masks = {}
    for name, score in scores.items():
        flat = score.flatten()
        k = max(1, int(flat.numel() * sparsity))
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[flat.topk(k).indices] = True
        masks[name] = mask.view_as(score)
    return masks


def consolidate_masks(prior_mask, new_mask):
    """ORs a new task mask into the consolidated mask, keeping weights used
    by any prior task protected."""
    if prior_mask is None:
        return {k: v.clone() for k, v in new_mask.items()}
    merged = {}
    for k in new_mask:
        if k in prior_mask:
            merged[k] = prior_mask[k] | new_mask[k]
        else:
            merged[k] = new_mask[k].clone()
    return merged


def zero_consolidated_grads(model, consolidated_mask):
    if consolidated_mask is None:
        return
    for name, param in model.named_parameters():
        if name in consolidated_mask and param.grad is not None:
            param.grad[consolidated_mask[name]] = 0.0


def train_one_epoch(model, train_ds, optimizer, criterion, device,
                    batch_size, scores, sparsity, consolidated_mask, task_idx, step_callback=None):
    model.train()
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        mask = compute_task_mask(scores, sparsity)
        weights = dict(model.named_parameters())
        masked_weights = {
            name: weights[name] * (active + (scores[name] - scores[name].detach()))
            for name, active in mask.items()
        }
        logits = torch.func.functional_call(model, masked_weights, (x, task_idx))
        loss = criterion(logits, y)
        loss.backward()
        zero_consolidated_grads(model, consolidated_mask)
        optimizer.step()
        if step_callback is not None:
            step_callback(len(x))


@torch.no_grad()
def evaluate_wsn_on_tasks(model, test_datasets, per_task_masks, task_buffers,
                          up_to_task, device, batch_size):
    model.eval()
    weights = dict(model.named_parameters())
    results = {}
    for task_idx in range(up_to_task + 1):
        masked_weights = {
            name: weights[name] * mask
            for name, mask in per_task_masks[task_idx].items()
        }
        loader = DataLoader(test_datasets[task_idx], batch_size=batch_size)
        correct, total = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = torch.func.functional_call(
                model, (masked_weights, task_buffers[task_idx]), (x, task_idx)
            )
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
        results[task_idx] = round(correct / total, 4) if total else 0.0
    model.train()
    return results


def handler(args):
    config = vars(args)
    ds_name = config["dataset"]
    print(f"\n##### Baseline: wsn on {ds_name}")

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_datasets, test_datasets, task_labels, n_tasks = (
        load_split_datasets(config)
    )

    model = base_models.__dict__[config["model_class"]](
        config, n_heads=n_tasks, n_classes=config["n"]
    ).to(device)
    train_scope = utils.summarize_train_scope(model)

    criterion = nn.CrossEntropyLoss()
    weights = {n: p for n, p in model.named_parameters() if p.requires_grad}
    scores = {
        n: nn.Parameter(torch.rand_like(p))
        for n, p in weights.items() if not n.startswith("last.")
    }
    lr = config.get("baseline_lr", 1e-3)
    sparsity = config["sparsity"]

    base_params = sum(p.numel() for p in model.parameters())

    consolidated_mask = None
    per_task_masks = {}
    task_buffers = {}
    previous_tasks_acc = {}
    task_times = {}
    task_profiles = {}
    start_time = time.time()

    warmup_epochs = config.get("warmup_epochs", 0)
    base_epochs = config["train_epochs"]

    for task_idx in range(n_tasks):
        # A fresh optimizer keeps momentum from moving newly locked weights.
        optimizer = torch.optim.Adam([*weights.values(), *scores.values()], lr=lr)
        epochs_this_task = (
            base_epochs + warmup_epochs if task_idx == 0 else base_epochs
        )
        print(f"Task {task_idx}/{n_tasks} (epochs={epochs_this_task})")
        task_start = time.time()

        with profile_task(config, task_idx, device) as p:
            for epoch in tqdm(range(epochs_this_task), desc=f"task {task_idx}", leave=False):
                train_one_epoch(
                    model, train_datasets[task_idx], optimizer,
                    criterion, device, config["train_mb_size"],
                    scores, sparsity, consolidated_mask, task_idx, step_callback=p.step,
                )
            task_mask = compute_task_mask(scores, sparsity)
            per_task_masks[task_idx] = task_mask
            task_buffers[task_idx] = {
                name: buf.detach().clone() for name, buf in model.named_buffers()
            }
            consolidated_mask = consolidate_masks(
                consolidated_mask, task_mask
            )

        task_profiles[task_idx] = p.result.summary()

        previous_tasks_acc[task_idx] = evaluate_wsn_on_tasks(
            model, test_datasets, per_task_masks, task_buffers, task_idx, device,
            batch_size=config["eval_mb_size"],
        )

        task_times[task_idx] = round(time.time() - task_start, 2)

    total_time = time.time() - start_time

    metrics = utils.compute_all_metrics(
        previous_tasks_acc=previous_tasks_acc,
        future_tasks_acc={},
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
        config, "wsn", metrics, train_scope, task_profiles,
        base_params, extra={
            "sparsity": sparsity,
            "lr": lr,
            "evaluation_protocol": "task_incremental",
            "wsn_score_params": sum(p.numel() for p in scores.values()),
            "n_tasks": n_tasks,
        }
    )
