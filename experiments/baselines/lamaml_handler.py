"""La-MAML (Look-ahead MAML) baseline handler.

Reimplemented around the shared base models and data pipeline. Keeps
per-parameter learnable learning rates; for each batch it fast-adapts the
weights, evaluates the adapted weights on current and replay examples, then
updates the learning rates before applying the weight update.

Reference:
    Gupta et al., NeurIPS 2020. https://arxiv.org/abs/2007.13904
"""

import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader

import utils
from models import base_models
from profiler import profile_task
from baselines.baseline_handler import (
    base_dataset_name,
    load_split_datasets,
    evaluate_on_tasks,
    evaluate_future_tasks,
    build_results_row,
)


class EpisodicMemory:
    """Reservoir of images, labels and task IDs for mixed-task replay."""

    def __init__(self, mem_size, device):
        self.mem_size = mem_size
        self.device = device
        self.samples = []
        self.n_seen = 0

    def push(self, x, y, task_idx):
        for image, label in zip(x.detach().cpu(), y.detach().cpu()):
            self.n_seen += 1
            sample = (image, label, task_idx)
            if len(self.samples) < self.mem_size:
                self.samples.append(sample)
            else:
                idx = random.randint(0, self.n_seen - 1)
                if idx < self.mem_size:
                    self.samples[idx] = sample

    def sample(self, batch_size):
        x, y, tasks = zip(*random.sample(self.samples, min(batch_size, len(self))))
        return (
            torch.stack(x).to(self.device),
            torch.stack(y).to(self.device),
            torch.tensor(tasks, device=self.device),
        )

    def __len__(self):
        return len(self.samples)


class LaMAMLTrainer:
    """Wraps a base model with per-parameter learning rates and the La-MAML
    meta-update rule."""

    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

        self.weights = {
            name: p for name, p in model.named_parameters() if p.requires_grad
        }
        self.alpha_lr = nn.ParameterList([
            nn.Parameter(torch.full_like(p, config["inner_lr_init"]))
            for p in self.weights.values()
        ])
        self.opt_lr = torch.optim.SGD(
            self.alpha_lr.parameters(), lr=config["alpha_lr_lr"]
        )
        self.memory = EpisodicMemory(config["mem_size"], device)
        self.grad_clip = config["grad_clip_norm"]

    def inner_update(self, x, y, fast_weights, task_idx):
        logits = torch.func.functional_call(self.model, fast_weights, (x, task_idx))
        grads = torch.autograd.grad(
            self.criterion(logits, y), tuple(fast_weights.values()),
            create_graph=self.config["second_order"], allow_unused=True,
        )
        return {
            name: weight - alpha * grad.clamp(-self.grad_clip, self.grad_clip)
            if grad is not None else weight
            for (name, weight), alpha, grad in zip(
                fast_weights.items(), self.alpha_lr, grads
            )
        }

    def observe(self, x, y, task_idx, step_callback=None):
        self.model.train()
        for _ in range(self.config["glances"]):
            perm = torch.randperm(x.size(0), device=x.device)
            bx, by = x, y
            tasks = torch.full_like(y, task_idx)
            if len(self.memory) > 0:
                replay_x, replay_y, replay_tasks = self.memory.sample(x.size(0))
                bx = torch.cat((x, replay_x))
                by = torch.cat((y, replay_y))
                tasks = torch.cat((tasks, replay_tasks))

            # Fused attention kernels do not support the second backward pass.
            attention = sdpa_kernel(SDPBackend.MATH) if self.config["second_order"] else nullcontext()
            with attention:
                fast_weights = self.weights
                for index in perm.tolist():
                    fast_weights = self.inner_update(
                        x[index:index + 1], y[index:index + 1], fast_weights, task_idx
                    )

                logits = torch.func.functional_call(self.model, fast_weights, (bx, tasks))
                loss = self.criterion(logits, by)
                self.model.zero_grad(set_to_none=True)
                self.opt_lr.zero_grad(set_to_none=True)
                loss.backward()

            nn.utils.clip_grad_norm_(self.weights.values(), self.grad_clip)
            nn.utils.clip_grad_norm_(self.alpha_lr, self.grad_clip)
            self.opt_lr.step()
            with torch.no_grad():
                for weight, alpha in zip(self.weights.values(), self.alpha_lr):
                    if weight.grad is not None:
                        weight.sub_(alpha.relu() * weight.grad)
            if step_callback is not None:
                step_callback(len(x))

        self.memory.push(x, y, task_idx)
        return loss.item()

    def train_on_task(self, train_ds, task_idx, n_epochs, batch_size, step_callback=None):
        loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=0, pin_memory=True,
        )
        for epoch in tqdm(range(n_epochs), desc="  epochs", leave=False):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                self.observe(x, y, task_idx, step_callback=step_callback)


def handler(args):
    config = vars(args)
    ds_name = config["dataset"]
    print(f"\n##### Baseline: lamaml on {ds_name}")

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_datasets, test_datasets, task_labels, n_tasks = (
        load_split_datasets(config)
    )

    task_specific = base_dataset_name(config) != "rotatedmnist"
    model = base_models.__dict__[config["model_class"]](
        config, n_heads=n_tasks if task_specific else None, n_classes=config["n"]
    ).to(device)
    train_scope = utils.summarize_train_scope(model)

    base_params = sum(p.numel() for p in model.parameters())

    trainer = LaMAMLTrainer(model, config, device)
    alpha_params = sum(p.numel() for p in trainer.alpha_lr.parameters())

    previous_tasks_acc = {}
    future_tasks_acc = {}
    task_times = {}
    task_profiles = {}
    start_time = time.time()

    warmup_epochs = config.get("warmup_epochs", 0)
    base_epochs = config["train_epochs"]

    for task_idx in range(n_tasks):
        epochs_this_task = (
            base_epochs + warmup_epochs if task_idx == 0 else base_epochs
        )
        print(f"Task {task_idx}/{n_tasks} (epochs={epochs_this_task})")
        task_start = time.time()

        with profile_task(config, task_idx, device) as p:
            trainer.train_on_task(
                train_datasets[task_idx],
                task_idx,
                n_epochs=epochs_this_task,
                batch_size=config["train_mb_size"],
                step_callback=p.step,
            )
        task_profiles[task_idx] = p.result.summary()

        previous_tasks_acc[task_idx] = evaluate_on_tasks(
            model, test_datasets, task_idx, device, config["eval_mb_size"],
            task_specific=task_specific,
        )
        if not task_specific and task_idx + 1 < n_tasks:
            future_tasks_acc[task_idx] = evaluate_future_tasks(
                model, test_datasets, task_idx, n_tasks, device,
                config["eval_mb_size"],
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
        config, "lamaml", metrics, train_scope, task_profiles,
        base_params, extra={
            "alpha_params": alpha_params,
            "n_tasks": n_tasks,
            "mem_size": config["mem_size"],
            "inner_lr_init": config["inner_lr_init"],
            "lr": config["alpha_lr_lr"],
            "alpha_lr_lr": config["alpha_lr_lr"],
            "evaluation_protocol": "task_incremental" if task_specific else "domain_incremental",
            "test_steps": 0,
        }
    )
