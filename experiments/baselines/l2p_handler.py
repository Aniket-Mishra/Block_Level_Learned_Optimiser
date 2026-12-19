"""L2P (Learning to Prompt) baseline handler.

Uses the frozen ImageNet-21K ViT-B/16 checkpoint from the authors' release.

Reference:
    Wang et al., "Learning to Prompt for Continual Learning", CVPR 2022.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

import utils
from profiler import profile_task
from baselines.baseline_handler import (
    load_split_datasets,
    with_image_transform,
    compute_equivalent_epochs,
    build_results_row,
)
from baselines.l2p_checkpoint import CHECKPOINT_SHA256, load_l2p_backbone


class PromptPool(nn.Module):
    """Pool of learnable prompts with key-based selection: pool_size prompts
    of prompt_length tokens each, top_k selected per input."""

    def __init__(self, pool_size, prompt_length, embed_dim, top_k):
        super().__init__()
        self.pool_size = pool_size
        self.prompt_length = prompt_length
        self.embed_dim = embed_dim
        self.top_k = top_k

        self.prompts = nn.Parameter(
            torch.empty(pool_size, prompt_length, embed_dim).uniform_(0, 0.01)
        )
        self.keys = nn.Parameter(
            torch.empty(pool_size, embed_dim).uniform_(0, 0.01)
        )

    def forward(self, query):
        """Selects the batch's most frequent per-input cosine matches.

        query: (batch, embed_dim), the unprompted CLS embedding.
        Returns (selected_prompts of shape (batch, top_k * prompt_length,
        embed_dim), similarity_loss pulling the selected keys toward the query).
        """
        query_norm = F.normalize(query, dim=-1, eps=1e-6)
        keys_norm = F.normalize(self.keys, dim=-1, eps=1e-6)
        similarity = torch.matmul(query_norm, keys_norm.T)

        topk_indices = similarity.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        counts = torch.bincount(topk_indices.flatten(), minlength=self.pool_size)
        selected = counts.argsort(descending=True, stable=True)[:self.top_k]
        selected_prompts = self.prompts[selected].reshape(1, -1, self.embed_dim)
        selected_prompts = selected_prompts.expand(query.size(0), -1, -1)
        similarity_loss = -similarity[:, selected].sum(dim=-1).mean()
        return selected_prompts, similarity_loss


class L2PModel(nn.Module):
    """Frozen ViT backbone plus a prompt pool; only the pool, keys,
    and classifier head train."""

    def __init__(self, backbone, prompt_pool, num_classes):
        super().__init__()
        self.backbone = backbone
        self.prompt_pool = prompt_pool
        embed_dim = prompt_pool.embed_dim

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        encoder = self.backbone.encoder
        patches = self.backbone.conv_proj(x).flatten(2).transpose(1, 2)
        cls = self.backbone.class_token.expand(x.size(0), -1, -1)
        image_tokens = torch.cat((cls, patches), dim=1)

        with torch.no_grad():
            query = encoder(image_tokens)[:, 0]
        prompts, sim_loss = self.prompt_pool(query)
        tokens = torch.cat((prompts, image_tokens + encoder.pos_embedding), dim=1)
        tokens = encoder.ln(encoder.layers(encoder.dropout(tokens)))
        prompt_features = tokens[:, :prompts.size(1)]
        return self.classifier(prompt_features.mean(dim=1)), sim_loss


def train_one_epoch(l2p_model, train_ds, optimizer, device, batch_size,
                    pull_weight, current_classes, step_callback=None):
    l2p_model.train()
    l2p_model.backbone.eval()
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    criterion = nn.CrossEntropyLoss()
    keep = torch.zeros(l2p_model.classifier.out_features, dtype=torch.bool, device=device)
    keep[current_classes] = True
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, sim_loss = l2p_model(x)
        loss = criterion(logits.masked_fill(~keep, float("-inf")), y)
        loss = loss + pull_weight * sim_loss
        loss.backward()
        nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
        optimizer.step()
        if step_callback is not None:
            step_callback(len(x))


# Local evaluators: the model returns (logits, sim_loss) tuples, which the
# shared evaluators do not handle.
def evaluate_l2p(l2p_model, test_datasets, up_to_task, device, batch_size):
    l2p_model.eval()
    results = {}
    for task_idx in range(up_to_task + 1):
        loader = DataLoader(
            test_datasets[task_idx], batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True,
        )
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits, _ = l2p_model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        results[task_idx] = round(correct / total, 4) if total > 0 else 0.0
    l2p_model.train()
    return results


def evaluate_l2p_future(l2p_model, test_datasets, current_task, n_tasks,
                        device, batch_size):
    l2p_model.eval()
    results = {}
    for task_idx in range(current_task + 1, n_tasks):
        loader = DataLoader(
            test_datasets[task_idx], batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True,
        )
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits, _ = l2p_model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        results[task_idx] = round(correct / total, 4) if total > 0 else 0.0
    l2p_model.train()
    return results


def handler(args):
    config = vars(args)
    ds_name = config["dataset"]
    print(f"L2P on {ds_name} with the Google ImageNet-21K ViT-B/16 checkpoint")

    if config["model_class"] != "ViTSmall":
        raise ValueError(
            "L2P is enabled for ViT benchmark presets. Got model_class="
            f"'{config['model_class']}'"
        )

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_datasets, test_datasets, task_labels, n_tasks = (
        load_split_datasets({**config, "class_il": True})
    )

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(),
    ])
    train_datasets = [with_image_transform(task_data, train_transform) for task_data in train_datasets]
    test_datasets = [with_image_transform(task_data, eval_transform) for task_data in test_datasets]
    backbone = load_l2p_backbone()

    embed_dim = backbone.hidden_dim
    pool_size = config.get("l2p_pool_size", 10)
    prompt_length = config.get("l2p_prompt_length", 10)
    top_k = config.get("l2p_top_k", 4)
    pull_weight = config.get("l2p_pull_weight", 1.0)

    prompt_pool = PromptPool(pool_size, prompt_length, embed_dim, top_k)
    l2p_model = L2PModel(backbone, prompt_pool, config["num_labels"]).to(device)

    train_scope = utils.summarize_train_scope(
        l2p_model, include_tokens=("prompt_pool", "classifier")
    )

    trainable_params = [
        p for p in l2p_model.parameters() if p.requires_grad
    ]
    baseline_lr = config.get("baseline_lr", 0.03)

    base_params = sum(p.numel() for p in backbone.parameters())
    prompt_params = sum(p.numel() for p in prompt_pool.parameters())
    classifier_params = sum(
        p.numel() for p in l2p_model.classifier.parameters()
    )

    previous_tasks_acc = {}
    future_tasks_acc = {}
    task_times = {}
    task_profiles = {}
    start_time = time.time()

    base_epochs, warmup_epochs = compute_equivalent_epochs(
        config, len(train_datasets[0])
    )

    for task_idx in range(n_tasks):
        optimizer = torch.optim.Adam(trainable_params, lr=baseline_lr)
        epochs_this_task = (
            base_epochs + warmup_epochs if task_idx == 0 else base_epochs
        )
        print(f"Task {task_idx}/{n_tasks} (epochs={epochs_this_task})")
        task_start = time.time()

        with profile_task(config, task_idx, device) as p:
            for epoch in tqdm(range(epochs_this_task), desc=f"task {task_idx}", leave=False):
                train_one_epoch(
                    l2p_model, train_datasets[task_idx], optimizer,
                    device, config["train_mb_size"], pull_weight, task_labels[task_idx],
                    step_callback=p.step,
                )

        task_profiles[task_idx] = p.result.summary()

        previous_tasks_acc[task_idx] = evaluate_l2p(
            l2p_model, test_datasets, task_idx, device,
            config["eval_mb_size"]
        )
        if task_idx + 1 < n_tasks:
            future_tasks_acc[task_idx] = evaluate_l2p_future(
                l2p_model, test_datasets, task_idx, n_tasks, device,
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
        transformer_params=prompt_params + classifier_params,
    )

    print(f"avg_acc_final={metrics['average_accuracy_final']}")
    print(f"bwt={metrics['bwt_avg_over_time']}")
    print(f"fwt={metrics['mean_future_accuracy_over_time']}")

    return build_results_row(
        config, "l2p", metrics, train_scope, task_profiles,
        base_params, extra={
            "class_il": True,
            "model_class": "ViT_B_16",
            "lr": baseline_lr,
            "baseline_variant": "l2p_google_imagenet21k",
            "l2p_checkpoint_sha256": CHECKPOINT_SHA256,
            "l2p_pool_size": pool_size,
            "l2p_prompt_length": prompt_length,
            "l2p_top_k": top_k,
            "l2p_pull_weight": pull_weight,
            "prompt_params": prompt_params,
            "classifier_params": classifier_params,
            "n_tasks": n_tasks,
        }
    )
