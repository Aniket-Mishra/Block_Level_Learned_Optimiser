import pytest
import torch
from torch import nn

from examples.train_custom_data import Classifier, EpisodeSampler, build_trainer
from block_level_learned_optimization.parameter_scope import summarize_train_scope
from block_level_learned_optimization.task_encoder import TaskEncoderGeneric
from block_level_learned_optimization.trainer import PROPOSED
from block_level_learned_optimization.training_utils import func_call
from block_level_learned_optimization.transformer import TransformerModel


CONFIG = {
    "device": "cpu",
    "embedding_size": 8,
    "num_heads": 2,
    "dim_feedforward": 16,
    "n_layers": 1,
    "block_rows": 2,
    "lr": 1e-3,
    "lr_transformer": 1e-3,
    "lr_inner": 1e-3,
    "lambda_l2": 0.0,
    "top_K": 1.0,
    "inner_steps": 2,
    "test_steps": 2,
    "steps": 1,
    "warmup_steps": 0,
    "momentum": 0.0,
    "c": 1.0,
    "dummy_loss_weight": 0.0,
    "use_layer_id": False,
    "use_block_pos_embedding": False,
    "use_signed_gradient_basis": True,
    "plasticity_scales": [0.1, 1.0],
}


@pytest.mark.parametrize("width,depth", [(16, 2), (16, 4), (32, 2), (32, 4), (64, 2)])
def test_classification_trains_each_optimizer_size_without_auxiliary_losses(
    width, depth
):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = {
        **CONFIG,
        "embedding_size": width,
        "n_layers": depth,
        "num_heads": 4,
        "dim_feedforward": 4 * width,
    }
    trainer, initial_model = build_trainer(config)
    torch.manual_seed(7)
    torch.testing.assert_close(initial_model, Classifier().state_dict(), rtol=0, atol=0)
    inputs = torch.randn(96, 4)
    data = inputs, (inputs[:, 0] > 0).long()
    batch = EpisodeSampler(data, config).get_batch()
    fast = trainer.inner_loop(batch, torch.tensor(0.0), None)
    _, updated, _ = trainer.get_updated_params(fast, batch, None)
    loss = trainer.criterion(func_call(trainer.model, updated, batch.x_qr), batch.y_qr)
    gradient = torch.autograd.grad(
        loss, trainer.transformer_model.linear_blocks.weight
    )[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    initial_head = trainer.transformer_model.linear_blocks.weight.detach().clone()
    trainer.fit(data, 0, print_output=False)
    assert not torch.equal(initial_head, trainer.transformer_model.linear_blocks.weight)
    assert all(
        torch.isfinite(value).all()
        for value in trainer.transformer_model.state_dict().values()
    )


class PortableClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Linear(4, 8, bias=False)
        self.unused = nn.Linear(4, 8, bias=False)
        self.frozen = nn.Linear(8, 8, bias=False).requires_grad_(False)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.linear_blocks = nn.Linear(8, 2, bias=False)
        self.pred_with_transformer = ["features", "unused", "frozen", "scale"]

    def forward(self, inputs):
        features = self.frozen(self.features(inputs)) * self.scale
        return self.linear_blocks(torch.tanh(features))


def test_scalar_frozen_unused_and_colliding_parameters_keep_their_roles():
    torch.manual_seed(7)
    model = PortableClassifier()
    scope = summarize_train_scope(model, include_tokens=model.pred_with_transformer)
    assert set(scope["selected_param_names"]) == {"features.weight", "unused.weight"}
    encoder = TaskEncoderGeneric(CONFIG)
    encoder(torch.zeros(1, 4))
    transformer = TransformerModel(CONFIG, scope, encoder)
    trainer = PROPOSED(
        model, transformer, nn.CrossEntropyLoss(), CONFIG, EpisodeSampler
    )
    optimizer_ids = {
        id(parameter)
        for group in trainer.model_optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimizer_ids == {id(model.scale), id(model.linear_blocks.weight)}
    inputs = torch.randn(96, 4)
    data = inputs, (inputs[:, 0] > 0).long()
    batch = EpisodeSampler(data, CONFIG).get_batch()
    fast, weights, _ = trainer.one_inner_loop(
        trainer.theta, batch, torch.tensor(0.0), None
    )
    assert fast["model"]["linear_blocks.weight"].shape == (2, 8)
    assert fast["transformer"]["linear_blocks.weight"].shape == (3, 8)
    assert torch.count_nonzero(weights["grad"]["unused.weight"]) == 0
    frozen = model.frozen.weight.detach().clone()
    unused = model.unused.weight.detach().clone()
    trainer.fit(data, 0, print_output=False)
    torch.testing.assert_close(frozen, model.frozen.weight, rtol=0, atol=0)
    torch.testing.assert_close(unused, model.unused.weight, rtol=0, atol=0)
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    scalar_model = nn.Module()
    scalar_model.scale = nn.Parameter(torch.tensor(1.0))
    scalar_model.pred_with_transformer = ["scale"]
    with pytest.raises(ValueError, match="No trainable tensors qualify"):
        PROPOSED(
            scalar_model, transformer, nn.CrossEntropyLoss(), CONFIG, EpisodeSampler
        )


def test_nonfinite_training_fails_instead_of_producing_results():
    torch.manual_seed(7)
    trainer, _ = build_trainer(CONFIG)
    data = torch.full((96, 4), float("nan")), torch.zeros(96, dtype=torch.long)
    with pytest.raises(FloatingPointError, match="Non-finite outer loss"):
        trainer.fit(data, 0, print_output=False)
    config = {**CONFIG, "query_eval_mode": True}
    trainer, _ = build_trainer(config)
    with pytest.raises(FloatingPointError, match="Non-finite evaluation query loss"):
        trainer.adapt_and_evaluate(EpisodeSampler(data, config).get_batch(), 0)


def test_paper_evaluation_keeps_the_learned_optimizer_frozen(monkeypatch):
    torch.manual_seed(7)
    config = {**CONFIG, "query_eval_mode": True, "test_steps": 3, "c": 0.8}
    trainer, _ = build_trainer(config)
    trainer.task = 1
    trainer.previous_tsk_score = {
        name: torch.full_like(parameter, 0.5)
        for name, parameter in trainer.model.named_parameters()
        if name in trainer._transformer_managed_names
    }
    optimizer_state = {
        name: value.detach().clone()
        for name, value in trainer.transformer_model.state_dict().items()
    }
    get_updated_params = trainer.get_updated_params
    support_updates = []

    def check_frozen(theta, batch, **kwargs):
        transformer = kwargs["transformer_model"]
        assert not theta["transformer"] and not transformer.training
        assert not any(
            parameter.requires_grad for parameter in transformer.parameters()
        )
        torch.testing.assert_close(
            transformer.state_dict(), optimizer_state, rtol=0, atol=0
        )
        assert kwargs["c"] is not None
        support_updates.append(transformer)
        return get_updated_params(theta, batch, **kwargs)

    monkeypatch.setattr(trainer, "get_updated_params", check_frozen)
    inputs = torch.randn(96, 4)
    data = inputs, (inputs[:, 0] > 0).long()
    batch = EpisodeSampler(data, config).get_batch()
    accuracies, _ = trainer.adapt_and_evaluate(batch, task_id=0)

    assert len(accuracies) == 3 and len(support_updates) == 2
    torch.testing.assert_close(
        support_updates[-1].state_dict(), optimizer_state, rtol=0, atol=0
    )
    assert trainer.transformer_model.linear_blocks.weight.requires_grad
