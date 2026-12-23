import copy
import csv
import random
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from experiments import run_paper
from paper_config import MODEL_KEYS, PAPER_CONFIG, make_paper_config
from block_level_learned_optimization.parameter_scope import (
    calculate_transformer_blocks,
    summarize_train_scope,
)
from block_level_learned_optimization.transformer import TransformerModel


def build_transformer(**overrides):
    config = {
        "device": "cpu",
        "embedding_size": 8,
        "num_heads": 2,
        "dim_feedforward": 16,
        "n_layers": 1,
        "block_rows": 1,
        "use_layer_id": False,
        "use_block_pos_embedding": False,
        "use_signed_gradient_basis": True,
        "plasticity_scales": [0.1, 1.0],
        **overrides,
    }
    base_model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.Linear(4, 2, bias=False))
    return TransformerModel(config, summarize_train_scope(base_model), nn.Identity())


def predict_updates(transformer, weights, scale=1.0):
    return transformer(
        torch.zeros(1, transformer.d_model),
        weights,
        {name: torch.full_like(weight, 0.5) for name, weight in weights.items()},
        raw_gradients={
            name: torch.ones_like(weight) for name, weight in weights.items()
        },
        init_std_map={name: scale for name in weights},
    )[1]


@pytest.mark.parametrize("strategy", ["row_wise", "flatten"])
@pytest.mark.parametrize("signed_basis", [False, True])
def test_one_transformer_handles_small_large_small(strategy, signed_basis):
    small = {"0.weight": torch.randn(4, 3), "1.weight": torch.randn(2, 4)}
    large = {
        "0.weight": torch.randn(8, 5),
        "1.weight": torch.randn(6, 8),
        "2.weight": torch.randn(2, 6),
    }
    transformer = build_transformer(
        block_strategy=strategy,
        alpha=0.5,
        beta=1.0,
        use_signed_gradient_basis=signed_basis,
    )
    first = predict_updates(transformer, small)
    second = predict_updates(transformer, large)
    repeated = predict_updates(transformer, small)
    assert [update.numel() for update in (first, second, repeated)] == [20, 100, 20]
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert torch.isfinite(second).all()
    small_block_count = transformer.get_layout(small)["num_blocks"]
    assert transformer.get_layout(large)["num_blocks"] > small_block_count


@pytest.mark.parametrize(
    "flag",
    [
        "use_layer_id",
        "use_tensor_embedding",
        "use_block_pos_embedding",
        "use_pos_encoder",
    ],
)
def test_model_specific_embeddings_reject_another_layout(flag):
    weights = {"0.weight": torch.randn(4, 3), "1.weight": torch.randn(2, 4)}
    transformer = build_transformer(**{flag: True})
    predict_updates(transformer, weights)
    with pytest.raises(ValueError, match=flag):
        predict_updates(transformer, {"0.weight": torch.randn(8, 5)})


def test_same_shape_models_use_their_own_initialization_scale_and_reload():
    weights = {"0.weight": torch.randn(4, 3), "1.weight": torch.randn(2, 4)}
    transformer = build_transformer(use_weight_stats=False)
    predict_updates(transformer, weights, scale=0.1)
    second = predict_updates(transformer, weights, scale=2.0)
    fresh = build_transformer(use_weight_stats=False)
    fresh.load_state_dict(transformer.state_dict(), strict=True)
    torch.testing.assert_close(
        second, predict_updates(fresh, weights, scale=2.0), rtol=0, atol=0
    )
    doubled = {name: weight * 2 for name, weight in weights.items()}
    torch.testing.assert_close(
        predict_updates(transformer, weights, scale=1.0),
        predict_updates(transformer, doubled, scale=2.0),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(("row_scale", "position_table_rows"), [(0.0, 2), (1.0, 3)])
def test_token_counts_match_layout_and_cover_every_parameter(
    row_scale, position_table_rows
):
    model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.Linear(4, 2, bias=False))
    weights = dict(model.named_parameters())
    partition_config = {"block_rows": 2, "row_scale": row_scale}
    transformer = build_transformer(**partition_config, use_block_pos_embedding=True)
    layout = transformer.get_layout(weights)
    expected = calculate_transformer_blocks(
        summarize_train_scope(model), partition_config
    )
    assert layout["num_blocks"] == expected["total_blocks"]
    assert layout["num_blocks"] == 3
    assert torch.equal(layout["flat_indices"], torch.arange(20))
    assert transformer.block_pos_embedding.num_embeddings == position_table_rows
    assert predict_updates(transformer, weights).numel() == 20


def test_paper_layout_grows_past_512_blocks():
    config = make_paper_config("cifar100_vit", PAPER_CONFIG, 0)
    config["device"] = "cpu"
    assert config.pop("block_rows") == 1
    model = nn.Linear(2, 513, bias=False)
    scope = summarize_train_scope(model)
    transformer = TransformerModel(config, scope, nn.Identity())
    weights = dict(model.named_parameters())
    layout = transformer.get_layout(weights)
    updates = predict_updates(transformer, weights)

    assert calculate_transformer_blocks(scope, config)["total_blocks"] == 513
    assert layout["num_blocks"] == 513
    assert updates.numel() == model.weight.numel()
    assert torch.isfinite(updates).all()


def test_validation_is_disjoint_and_evaluation_restores_randomness():
    data = TensorDataset(
        torch.arange(200).float().reshape(100, 2), torch.arange(100) % 2
    )
    training, validation = run_paper.split_validation_task(data, support_shots=5)
    assert set(training.indices).isdisjoint(validation.indices)
    assert len(training) + len(validation) == len(data)
    assert training.indices == run_paper.split_validation_task(data, 5)[0].indices

    class RandomEvaluator:
        def evaluate(self, data, task_id):
            return random.random() + float(np.random.rand()) + torch.rand(()).item()

    python_state, numpy_state, torch_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    score = run_paper.evaluate_task(RandomEvaluator(), validation, task_id=0, seed=7)
    assert score == run_paper.evaluate_task(
        RandomEvaluator(), validation, task_id=0, seed=7
    )
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_width_and_depth_leave_base_model_and_training_settings_unchanged():
    baseline = make_paper_config("cifar100_vit", PAPER_CONFIG, 0)
    fixed_keys = (
        *MODEL_KEYS,
        "lr",
        "lr_inner",
        "lr_transformer",
        "steps",
        "test_steps",
        "block_rows",
        "num_heads",
    )
    for width, depth in ((32, 2), (16, 4), (32, 4)):
        config = make_paper_config(
            "cifar100_vit",
            {**PAPER_CONFIG, "embedding_size": width, "n_layers": depth},
            0,
        )
        assert {key: config[key] for key in fixed_keys} == {
            key: baseline[key] for key in fixed_keys
        }
        assert config["num_heads"] == 4


def test_final_test_cannot_be_used_for_configuration_sweeps(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run_paper.py", "--sweep", "size", "--final-test"]
    )
    with pytest.raises(SystemExit) as error:
        run_paper.main()
    assert error.value.code == 2


@pytest.mark.parametrize("profile_phase_timing", [True, False])
def test_tuning_array_runs_one_resolved_configuration(monkeypatch, tmp_path, profile_phase_timing):
    arguments = [
        "run_paper.py", "--sweep", "tune", "--run-index", "5",
        "--datasets", "cifar100_vit", "--seeds", "0", "42",
        "--max-tasks", "2", "--steps", "500", "--output-dir", str(tmp_path),
        "--log-interval", "7",
        "--profile-phase-timing" if profile_phase_timing else "--no-profile-phase-timing",
        "--lr-transformer", "3e-5", "1e-4", "3e-4",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    calls = []

    def record_run(configs, directory, *_):
        calls.append((configs, directory))

    monkeypatch.setattr(run_paper, "run_experiment", record_run)
    run_paper.main()

    [(configs, directory)] = calls
    [config] = configs
    assert config["seed"] == 42
    assert config["lr_transformer"] == pytest.approx(3e-4)
    assert config["block_rows"] == 1
    assert config["max_tasks"] == 2 and config["steps"] == 500
    assert config["log_interval"] == 7
    assert config["profile_phase_timing"] is profile_phase_timing
    assert directory == tmp_path / "shared_base_w16_d2_lr_transformer_0.0003" / "seed42"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--sweep", "tune"],
        ["--sweep", "tune", "--lr", "0.01", "0.001", "--block-rows", "1", "2"],
        ["--transfer-from", "checkpoint.pth", "--block-rows", "2"],
        ["--log-interval", "0"],
    ],
)
def test_sweep_rejects_ambiguous_or_ignored_overrides(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["run_paper.py", *arguments])
    with pytest.raises(SystemExit) as error:
        run_paper.main()
    assert error.value.code == 2


def test_shared_and_separate_training_checkpoint_and_frozen_transfer(
    tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    encoder_weights = []

    def small_resnet(*, weights):
        encoder_weights.append(weights)
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(3, 512, 1),
            nn.BatchNorm2d(512), nn.Dropout(0.5), nn.Identity(),
        )

    def synthetic_data(config):
        generator = torch.Generator().manual_seed(1)
        inputs = torch.randn(
            24,
            config["input_dim"],
            config["input_size"],
            config["input_size"],
            generator=generator,
        )
        labels = torch.arange(24) % config["n"]
        tasks = [TensorDataset(inputs, labels), TensorDataset(inputs.flip(0), labels)]
        return tasks, tasks, [[0, 1], [2, 3]], 2

    monkeypatch.setattr("models.task_encoder_models.models.resnet18", small_resnet)
    monkeypatch.setattr(run_paper, "_load_data", synthetic_data)
    settings = {
        **PAPER_CONFIG,
        "embedding_size": 8,
        "n_layers": 1,
        "steps": 1,
        "test_steps": 2,
        "block_rows": 2,
    }
    configs = [
        {
            **make_paper_config(name, settings, 0),
            "device": "cpu",
            "features_dim": 4,
            "n": 2,
            "k": 1,
        }
        for name in ("splitmnist", "cifar100")
    ]
    shared_methods, shared_schedulers = run_paper.build_methods(configs, True)
    first, second = shared_methods.values()
    assert first.transformer_model is second.transformer_model
    assert first.transformer_optimizer is second.transformer_optimizer
    assert len({id(scheduler) for scheduler in shared_schedulers.values()}) == 1
    assert first.model_optimizer is not second.model_optimizer
    separate_methods, _ = run_paper.build_methods(configs, False)
    assert (
        len({id(method.transformer_model) for method in separate_methods.values()}) == 2
    )
    for name in shared_methods:
        torch.testing.assert_close(
            shared_methods[name].model.state_dict(),
            separate_methods[name].model.state_dict(),
            rtol=0,
            atol=0,
        )

    for shared in (True, False):
        directory = tmp_path / str(shared)
        results = run_paper.run_experiment(copy.deepcopy(configs), directory, shared)
        assert len(results) == 2
        assert all(0 <= row["average_accuracy_final"] <= 1 for row in results)
        assert all(row["evaluation_split"] == "validation" for row in results)
        for row in results:
            assert row["transformer_params"] == (
                row["meta_optimizer_params"] + row["task_encoder_params"]
            )
            assert row["transformer_params"] == (
                row["trainable_optimizer_params"] + row["frozen_optimizer_params"]
            )
            assert row["block_count"] + 1 == row["seq_len"]
            assert row["profiled_training_steps"] == row["outer_steps"] == 2
            assert row["training_steps_per_second"] > 0
            assert row["training_step_unit"] == "outer_update"
            with open(row["resource_metrics_csv"], newline="") as source:
                resources = list(csv.DictReader(source))
            assert [(sample["event"], sample["step"]) for sample in resources] == [
                ("start", "0"), ("end", "1"), ("start", "0"), ("end", "1"),
            ]
            assert all(sample["gpu_peak_scope"] == "run" for sample in resources)
        expected_checkpoints = {
            directory / "checkpoint.pth",
            *(
                directory / "checkpoints" / f"task{task_id}_{name}.pth"
                for task_id in range(2)
                for name in ("splitmnist", "cifar100")
            ),
        }
        assert set(directory.rglob("*.pth")) == expected_checkpoints
        checkpoint = torch.load(directory / "checkpoint.pth", weights_only=True)
        with (directory / "splitmnist" / "evaluation_steps.csv").open(newline="") as source:
            curves = list(csv.DictReader(source))
        assert [(row["phase"], row["outer_step"], row["task_id"], row["adaptation_updates"])
                for row in curves] == [
            ("online", "1", "0", "0"), ("online", "1", "0", "1"),
            ("online", "3", "0", "0"), ("online", "3", "0", "1"),
            ("online", "3", "1", "0"), ("online", "3", "1", "1"),
            ("final", "4", "0", "0"), ("final", "4", "0", "1"),
            ("final", "4", "1", "0"), ("final", "4", "1", "1"),
        ]
        assert all(row["evaluation_split"] == "validation" for row in curves)
        assert curves[-1]["training_dataset"] == "cifar100"
        assert [task["dataset"] for task in checkpoint["task_order"]] == [
            "splitmnist",
            "cifar100",
        ] * 2
        assert len(checkpoint["transformers"]) == (1 if shared else 2)
        expected_steps = 4 if shared else 2
        for state in checkpoint["transformers"].values():
            assert state["scheduler_state_dict"]["last_epoch"] == expected_steps
            assert {
                int(value["step"])
                for value in state["optimizer_state_dict"]["state"].values()
            } == {expected_steps}
            assert all(
                torch.isfinite(value).all() for value in state["state_dict"].values()
            )
        with pytest.raises(FileExistsError):
            run_paper.run_experiment(configs, directory, shared)

    run_paper.summarize_runs(tmp_path)
    with (tmp_path / "summary.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 4
    assert {row["run_directory"] for row in rows} == {"True", "False"}

    source_path = tmp_path / "True" / "checkpoint.pth"
    source = torch.load(source_path, weights_only=True)
    target = {
        **configs[0],
        "dataset": "cifar100_resnet",
        "base_dataset": "cifar100",
        "model_class": "ThreeConvNetSimple",
        "input_size": 32,
        "input_dim": 3,
        "features_dim": 6,
        "max_tasks": 1,
        "block_rows": 1,
        "profile_phase_timing": False,
    }
    encoder_initializations = len(encoder_weights)
    from block_level_learned_optimization.trainer import PROPOSED

    fit = PROPOSED.fit
    frozen_calls = []

    def fit_frozen(method, *arguments, **options):
        assert not method.theta["transformer"]
        assert all(not parameter.requires_grad for parameter in method.transformer_model.parameters())
        assert all(not module.training for module in method.transformer_model.modules())
        before = {name: value.clone() for name, value in method.model.state_dict().items()}
        result = fit(method, *arguments, **options)
        torch.testing.assert_close(
            method.transformer_model.state_dict(), source["transformers"]["shared"]["state_dict"],
            rtol=0, atol=0,
        )
        assert not method.transformer_optimizer.state
        assert not torch.equal(before["conv1.weight"], method.model.conv1.weight)
        assert not torch.equal(before["last.weight"], method.model.last.weight)
        frozen_calls.append(method)
        return result

    with monkeypatch.context() as context:
        context.setattr(PROPOSED, "fit", fit_frozen)
        run_paper.run_experiment([target], tmp_path / "transfer", transfer_from=source_path)
    assert len(frozen_calls) == 1
    assert encoder_weights[encoder_initializations:] == [None]
    transferred = torch.load(
        tmp_path / "transfer" / "checkpoint.pth", weights_only=True
    )
    assert transferred["configs"][0]["block_rows"] == 2
    assert transferred["configs"][0]["profile_phase_timing"] is False
    torch.testing.assert_close(
        source["transformers"]["shared"]["state_dict"],
        transferred["transformers"]["shared"]["state_dict"],
        rtol=0,
        atol=0,
    )
    assert not transferred["transformers"]["shared"]["optimizer_state_dict"]["state"]
    chained_target = {**configs[0], "dataset": "tinyimagenet_resnet"}
    run_paper.run_experiment(
        [chained_target],
        tmp_path / "chained_transfer",
        transfer_from=tmp_path / "transfer" / "checkpoint.pth",
    )
    chained = torch.load(
        tmp_path / "chained_transfer" / "checkpoint.pth", weights_only=True
    )
    assert len(chained["task_order"]) == 2
    assert set(chained["training_presets"]) == {"splitmnist", "cifar100"}
    legacy_checkpoint = tmp_path / "capped.pth"
    source["configs"][0]["max_tokens"] = 16
    torch.save(source, legacy_checkpoint)
    with pytest.raises(ValueError, match="max_tokens has been removed"):
        run_paper.run_experiment(
            [target], tmp_path / "legacy_transfer", transfer_from=legacy_checkpoint
        )
    with pytest.raises(ValueError, match="normalized block features"):
        build_transformer(feature_schema="normalized")
    with pytest.raises(ValueError, match="Held-out transfer"):
        run_paper.run_experiment(
            configs[:1],
            tmp_path / "invalid_transfer",
            transfer_from=tmp_path / "transfer" / "checkpoint.pth",
        )


def test_checkpoint_is_saved_before_validation(tmp_path, monkeypatch):
    def small_resnet(*, weights):
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(3, 512, 1),
            nn.BatchNorm2d(512), nn.Dropout(0.5), nn.Identity(),
        )

    def synthetic_data(config):
        generator = torch.Generator().manual_seed(1)
        inputs = torch.randn(
            24,
            config["input_dim"],
            config["input_size"],
            config["input_size"],
            generator=generator,
        )
        labels = torch.arange(24) % config["n"]
        tasks = [TensorDataset(inputs, labels)]
        return tasks, tasks, [[0, 1]], 1

    def fail_validation(*args, **kwargs):
        raise FloatingPointError("simulated validation failure")

    monkeypatch.setattr("models.task_encoder_models.models.resnet18", small_resnet)
    monkeypatch.setattr(run_paper, "_load_data", synthetic_data)
    monkeypatch.setattr(run_paper, "evaluate_task", fail_validation)
    settings = {
        **PAPER_CONFIG,
        "embedding_size": 8,
        "n_layers": 1,
        "steps": 1,
        "test_steps": 2,
        "block_rows": 2,
        "max_tasks": 1,
    }
    configs = [
        {
            **make_paper_config("splitmnist", settings, 0),
            "device": "cpu",
            "features_dim": 4,
            "n": 2,
            "k": 1,
        }
    ]
    directory = tmp_path / "pre_val"
    with pytest.raises(FloatingPointError, match="simulated validation failure"):
        run_paper.run_experiment(configs, directory, share_transformer=True)

    checkpoint_path = directory / "checkpoint.pth"
    snapshot_path = directory / "checkpoints" / "task0_splitmnist.pth"
    assert checkpoint_path.exists()
    assert snapshot_path.exists()
    checkpoint = torch.load(snapshot_path, weights_only=True)
    assert checkpoint["task_order"] == [
        {"dataset": "splitmnist", "task_id": 0, "steps": 1}
    ]
    assert checkpoint["models"]["splitmnist"]["task_id"] == 0
    assert all(
        torch.isfinite(value).all()
        for value in checkpoint["models"]["splitmnist"]["state_dict"].values()
    )
    assert all(
        torch.isfinite(value).all()
        for value in checkpoint["transformers"]["shared"]["state_dict"].values()
    )
    assert not (directory / "splitmnist" / "online_accuracy.json").exists()
