import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset, TensorDataset

from experiments.baselines.baseline_handler import (
    _validation_splits,
    compute_fisher,
    with_image_transform,
)
from experiments.baselines.dytox_handler import dytox_loss, herd_class, train_stage
from experiments.baselines.dytox_model import DyToxModel
from experiments.baselines.ewc_online_handler import update_online_fisher
from experiments.baselines.l2p_handler import PromptPool
from experiments.utils import compute_all_metrics, compute_fwt


def test_fisher_squares_before_averaging_and_accumulates_at_gamma_one():
    model = nn.Linear(1, 2, bias=False)
    nn.init.zeros_(model.weight)
    samples = TensorDataset(torch.tensor([[-2.0], [2.0]]), torch.zeros(2))

    fisher = compute_fisher(model, samples, "cpu", 2, {"weight"})
    # Under a uniform binary model, either sampled label yields the same
    # squared gradient of one for both weights.
    torch.testing.assert_close(fisher["weight"], torch.ones_like(model.weight))
    combined = update_online_fisher(fisher, fisher, gamma=1.0)
    torch.testing.assert_close(combined["weight"], 2 * fisher["weight"])


def test_dytox_token_expansion_keeps_existing_tasks_independent():
    model = DyToxModel(image_size=8, channels=3, patch_size=4, classes_per_task=2)
    model.eval()
    model.add_task()
    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        old_logits = model(x)
        model.add_task()
        logits = model(x)

    assert logits.shape == (2, 4)
    assert not model.task_tokens[0].requires_grad
    assert model.task_tokens[1].requires_grad
    torch.testing.assert_close(old_logits, logits[:, :2])


def test_dytox_uses_released_distillation_and_collapses_old_divergence_labels():
    logits = torch.tensor([[2.0, -1.0, 0.2, 0.1], [1.0, 0.9, 0.1, 0.4]])
    teacher_logits = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
    divergence_logits = torch.tensor([[0.4, -0.5, 0.2], [0.3, 0.1, 0.9]])
    labels = torch.tensor([1, 3])
    classification = F.binary_cross_entropy_with_logits(
        logits, torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    )
    probabilities = teacher_logits.softmax(dim=1)
    distillation = (
        probabilities * (probabilities.log() - logits[:, :2].log_softmax(dim=1))
    ).mean()
    divergence = F.binary_cross_entropy_with_logits(
        divergence_logits, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    torch.testing.assert_close(
        dytox_loss(logits, labels, teacher_logits, divergence_logits),
        0.5 * (classification + distillation) + 0.1 * divergence,
    )


def test_dytox_finetuning_updates_old_classifier_with_encoder_frozen():
    model = DyToxModel(image_size=8, channels=3, patch_size=4, classes_per_task=2)
    model.add_task()
    model.add_task()
    encoder_before = model.encoder.patch_embed.weight.detach().clone()
    head_before = model.classifiers[0][1].weight.detach().clone()
    data = TensorDataset(torch.randn(4, 3, 8, 8), torch.arange(4))
    train_stage(model, data, epochs=1, batch_size=4, learning_rate=0.01, finetune=True)
    assert torch.equal(encoder_before, model.encoder.patch_embed.weight)
    assert not torch.equal(head_before, model.classifiers[0][1].weight)


def test_dytox_herding_and_l2p_batchwise_prompt_ties():
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert herd_class(features, 2).tolist() == [2, 0]
    pool = PromptPool(pool_size=2, prompt_length=1, embed_dim=2, top_k=1)
    with torch.no_grad():
        pool.keys.copy_(torch.eye(2))
        pool.prompts.copy_(torch.eye(2).unsqueeze(1))
    prompts, similarity = pool(torch.eye(2))
    torch.testing.assert_close(prompts, torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]))
    torch.testing.assert_close(similarity, torch.tensor(-0.5))


def test_forward_accuracy_includes_final_task_and_reports_missing_as_blank():
    assert compute_fwt({0: {1: 0.0, 2: 0.75}, 1: {2: 0.75}}) == 0.5
    metrics = compute_all_metrics({0: {0: 0.5}, 1: {0: 0.5, 1: 0.5}}, {})
    assert metrics["mean_future_accuracy_over_time"] is None
    assert metrics["forward_accuracy_mean"] is None


def test_sweep_validation_is_disjoint_stratified_and_shared_across_rotations():
    dataset = TensorDataset(torch.arange(12), torch.arange(12) % 2)
    dataset.targets = dataset.tensors[1]
    train, validation = _validation_splits([dataset, dataset], seed=2)
    assert set(train[0].indices).isdisjoint(validation[0].indices)
    assert validation[0].indices == validation[1].indices
    assert sorted(dataset.targets[validation[0].indices].tolist()) == [0, 1]


def test_baseline_image_transform_keeps_shared_validation_source_intact():
    dataset = TensorDataset(torch.arange(4))
    dataset.transform = torch.neg
    train, validation = Subset(dataset, [0, 1]), Subset(dataset, [2, 3])
    transformed_train = with_image_transform(train, torch.abs)
    assert transformed_train.indices == train.indices
    assert transformed_train.dataset.transform is torch.abs
    assert validation.dataset.transform is torch.neg
