"""DyTox using the released class-incremental training recipe."""

import copy
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import utils
from baselines.baseline_handler import (
    base_dataset_name,
    build_results_row,
    compute_equivalent_epochs,
    evaluate_on_tasks,
    load_split_datasets,
    with_image_transform,
)
from baselines.dytox_model import DyToxModel
from profiler import profile_task


EXEMPLARS_PER_CLASS = 20
FINETUNING_EPOCHS = 20


def dytox_loss(logits, labels, teacher_logits=None, divergence_logits=None):
    targets = F.one_hot(labels, logits.size(1)).to(logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, targets)
    if teacher_logits is not None:
        old_classes = teacher_logits.size(1)
        old_fraction = old_classes / logits.size(1)
        divergence = F.kl_div(
            logits[:, :old_classes].log_softmax(dim=1),
            teacher_logits.log_softmax(dim=1),
            reduction="sum", log_target=True,
        ) / teacher_logits.numel()
        loss = (1 - old_fraction) * loss + old_fraction * divergence
    if divergence_logits is not None:
        old_classes = logits.size(1) - divergence_logits.size(1) + 1
        grouped_labels = (labels - old_classes + 1).clamp_min(0)
        grouped_targets = F.one_hot(grouped_labels, divergence_logits.size(1))
        loss = loss + 0.1 * F.binary_cross_entropy_with_logits(
            divergence_logits, grouped_targets.to(logits.dtype)
        )
    return loss


def herd_class(features, count):
    if len(features) <= count:
        return torch.arange(len(features))
    normalized = features / (features.norm(dim=1, keepdim=True) + 1e-8)
    mean = normalized.mean(dim=0)
    residual = mean.clone()
    ranks = torch.full((len(features),), len(features), dtype=torch.long)
    selected = 0
    for _ in range(1000):
        index = (normalized @ residual).argmax().item()
        if ranks[index] == len(features):
            ranks[index] = selected
            selected += 1
            if selected == count:
                break
        residual += mean - normalized[index]
    return ranks.argsort(stable=True)[:count]


@torch.no_grad()
def select_exemplars(model, task_data, batch_size, device):
    model.eval()
    features, labels = [], []
    for images, targets in DataLoader(task_data, batch_size=batch_size):
        features.append(torch.cat(model.features(images.to(device)), dim=1).cpu())
        labels.append(targets)
    features, labels = torch.cat(features), torch.cat(labels)
    indices = []
    for label in labels.unique():
        candidates = (labels == label).nonzero(as_tuple=True)[0]
        selected = herd_class(features[candidates], EXEMPLARS_PER_CLASS)
        indices.extend(candidates[selected].tolist())
    return indices


def train_stage(
    model, task_data, epochs, batch_size, learning_rate, *, teacher=None,
    finetune=False, step_callback=None,
):
    model.train()
    if finetune:
        model.requires_grad_(True)
        model.encoder.requires_grad_(False).eval()
        model.divergence.requires_grad_(False)

    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": 1e-6},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=learning_rate)
    loader = DataLoader(task_data, batch_size=batch_size, shuffle=True, pin_memory=True)
    device = model.encoder.position.device
    warmup = min(5, epochs - 1)

    for epoch in tqdm(range(epochs), desc="finetune" if finetune else "train", leave=False):
        if not finetune and epoch < warmup:
            rate = 1e-6 + (learning_rate - 1e-6) * epoch / warmup
        elif not finetune:
            minimum = min(learning_rate, 1e-5)
            rate = minimum + (learning_rate - minimum) * (1 + math.cos(math.pi * epoch / epochs)) / 2
        else:
            rate = learning_rate
        for group in optimizer.param_groups:
            group["lr"] = rate
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images) if teacher is not None else None
            features = model.features(images)
            logits = model.classify(features)
            divergence = (
                model.divergence(features[-1])
                if model.divergence is not None and not finetune else None
            )
            loss = dytox_loss(logits, labels, teacher_logits, divergence)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step_callback is not None:
                step_callback(len(images))


def image_transforms(cifar):
    if cifar:
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        crop = transforms.RandomCrop(32, padding=4)
        resize = []
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        crop = transforms.RandomResizedCrop(224, interpolation=transforms.InterpolationMode.BICUBIC)
        resize = [transforms.Resize(256), transforms.CenterCrop(224)]
    normalize = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return (
        transforms.Compose([crop, transforms.RandomHorizontalFlip(),
                            transforms.RandAugment(magnitude=9), *normalize]),
        transforms.Compose([*resize, *normalize]),
    )


def handler(args):
    config = vars(args)
    print(f"DyTox on {config['dataset']} with ConViT and global rehearsal")

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_datasets, test_datasets, _, n_tasks = load_split_datasets({**config, "class_il": True})
    cifar = base_dataset_name(config) == "cifar100"
    image_size, patch_size = (32, 4) if cifar else (224, 16)
    model = DyToxModel(image_size, config["input_dim"], patch_size, config["n"]).to(device)
    train_scope = utils.summarize_train_scope(model.encoder)
    base_params = sum(parameter.numel() for parameter in model.encoder.parameters())
    train_transform, eval_transform = image_transforms(cifar)
    test_datasets = [with_image_transform(task_data, eval_transform) for task_data in test_datasets]

    base_epochs, warmup_epochs = compute_equivalent_epochs(config, len(train_datasets[0]))
    batch_size, eval_batch = config["train_mb_size"], config["eval_mb_size"]
    rate_scale = batch_size / 512
    learning_rate = config.get("baseline_lr", 5e-4) * rate_scale
    memory, previous_tasks_acc, task_times, task_profiles = [], {}, {}, {}
    start_time = time.time()

    for task_index, task_data in enumerate(train_datasets):
        task_start = time.time()
        teacher = copy.deepcopy(model).eval().requires_grad_(False) if task_index else None
        model.add_task()
        model.to(device)
        training_data = with_image_transform(task_data, train_transform)
        epochs = base_epochs + (warmup_epochs if task_index == 0 else 0)
        print(f"DyTox task {task_index + 1}/{n_tasks}, {epochs} training epochs")

        with profile_task(config, task_index, device) as profile:
            train_stage(
                model, ConcatDataset([training_data, *memory]), epochs,
                batch_size, learning_rate, teacher=teacher, step_callback=profile.step,
            )
            del teacher
            herd_data = with_image_transform(task_data, eval_transform)
            exemplar_indices = select_exemplars(model, herd_data, eval_batch, device)
            memory.append(Subset(training_data, exemplar_indices))
            if task_index > 0:
                train_stage(
                    model, ConcatDataset(memory), FINETUNING_EPOCHS,
                    batch_size, 5e-5 * rate_scale, finetune=True, step_callback=profile.step,
                )
        task_profiles[task_index] = profile.result.summary()
        previous_tasks_acc[task_index] = evaluate_on_tasks(
            model, test_datasets, task_index, device, eval_batch,
        )
        task_times[task_index] = round(time.time() - task_start, 2)

    added_params = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if not name.startswith(("encoder.", "divergence."))
    )
    metrics = utils.compute_all_metrics(
        previous_tasks_acc=previous_tasks_acc,
        future_tasks_acc={},
        task_times=task_times,
        n_tasks=n_tasks,
        total_time=time.time() - start_time,
        base_params=base_params,
        transformer_params=added_params,
    )
    average_incremental = sum(
        sum(row.values()) / len(row) for row in previous_tasks_acc.values()
    ) / n_tasks
    return build_results_row(
        config, "dytox", metrics, train_scope, task_profiles, base_params,
        transformer_params=added_params,
        extra={
            "model_class": "ConViT",
            "lr": learning_rate,
            "average_incremental_accuracy": round(average_incremental, 4),
            "baseline_variant": "dytox_convit_global_memory",
            "class_il": True,
            "n_tasks": n_tasks,
            "dytox_tab_heads": model.heads,
            "dytox_replay_examples": sum(map(len, memory)),
            "dytox_finetuning_epochs": FINETUNING_EPOCHS,
        },
    )
