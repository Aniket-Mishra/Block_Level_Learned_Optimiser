import csv
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset
from torchvision.models.vision_transformer import VisionTransformer

from examples.train_custom_data import EpisodeSampler, build_trainer
from experiments import profiler
from experiments.baselines import (
    EWC_Vanilla, der_pp_handler, er_ace_handler, ewc_online_handler,
    l2p_handler, lamaml_handler, wsn_handler,
)
from experiments.baselines.l2l_base import l2l_method
from experiments.baselines.dytox_handler import train_stage
from experiments.baselines.dytox_model import DyToxModel
from tests.test_trainer_gradients import CONFIG


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def test_resource_intervals_flush_and_keep_completed_counts_on_failure(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(profiler.time, "perf_counter", lambda: clock[0])
    path = tmp_path / "resource_metrics.csv"
    with pytest.raises(RuntimeError, match="interrupted"):
        with profiler.Profiler(device="cpu", output_path=path) as profile:
            for step in range(101):
                clock[0] += 1
                profile.step(2)
            rows = read_rows(path)
            assert [(row["event"], row["step"]) for row in rows] == [("start", "0"), ("interval", "100")]
            assert float(rows[-1]["steps_per_second"]) == 1
            assert float(rows[-1]["input_examples_per_second"]) == 2
            raise RuntimeError("interrupted")
    rows = read_rows(path)
    assert rows[-1]["event"] == "error" and rows[-1]["step"] == "101"
    assert rows[-1]["input_examples"] == "202"
    assert rows[-1]["gpu_allocated_mib"] == ""
    assert "gpu_utilization_percent" not in rows[-1]
    assert profile.result.steps == 101


@pytest.mark.parametrize("reset_peaks", [False, True])
@pytest.mark.parametrize("save_metrics", [False, True])
def test_gpu_metrics_use_selected_device_and_preserve_peak_scope(
    tmp_path, monkeypatch, reset_peaks, save_metrics
):
    device = torch.device("cuda:1")
    clock = [0.0]
    monkeypatch.setattr(profiler.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda selected: SimpleNamespace(
        name="selected GPU", uuid="GPU-selected", total_memory=8 * 1024**3,
    ))
    reset_calls, read_devices, sync_calls = [], [], []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_calls.append)
    monkeypatch.setattr(torch.cuda, "synchronize", sync_calls.append)

    def memory(selected):
        read_devices.append(selected)
        return 2 * 1024**2

    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, memory)

    path = tmp_path / "resource_metrics.csv"
    with profiler.Profiler(
        device=device, output_path=path if save_metrics else None,
        log_interval=2, reset_peaks=reset_peaks,
    ) as profile:
        clock[0] = 2
        profile.step(4)
        clock[0] = 4
        profile.step(2)
        clock[0] = 12
        profile.step(2)
    assert reset_calls == ([device] if reset_peaks else [])
    assert set(read_devices) == {device}
    assert sync_calls == [device] * (3 if save_metrics else 2)
    if save_metrics:
        rows = read_rows(path)
        assert [(row["event"], row["step"]) for row in rows] == [("start", "0"), ("interval", "2"), ("end", "3")]
        assert all(row["gpu_allocated_mib"] == "2.0" for row in rows)
        assert all(row["gpu_peak_scope"] == ("task" if reset_peaks else "run") for row in rows)
        assert all(row["gpu_uuid"] == "GPU-selected" for row in rows)
        assert not {"gpu_utilization_percent", "gpu_power_w", "gpu_temperature_c"}.intersection(rows[0])
    else:
        assert not path.exists()


def test_profile_paths_separate_sweeps_scopes_seeds_and_splits(tmp_path):
    config = {"method": "er_ace", "dataset": "splitmnist", "seed": 0, "output_dir": str(tmp_path)}
    variations = [
        {}, {"optimal_baseline_grid_id": "mem_size=100"}, {"training_layers": ["conv1"]},
        {"seed": 42}, {"evaluation_split": "validation"},
    ]
    paths = [profiler.profile_task({**config, **change}, 0, "cpu").output_path for change in variations]
    assert len(set(paths)) == len(variations)
    path = paths[0]
    for task in range(2):
        with profiler.profile_task(config, task, "cpu") as profile:
            profile.step(3)
    rows = read_rows(path)
    assert [(row["task_id"], row["event"]) for row in rows] == [
        ("0", "start"), ("0", "end"), ("1", "start"), ("1", "end"),
    ]


def test_throughput_uses_measured_totals_and_keeps_old_profiles_unknown():
    assert profiler.throughput_summary({0: {"time_s": 10}}) == {}
    summary = profiler.throughput_summary({
        0: {"time_s": 10},
        1: {"time_s": 2, "steps": 4, "input_examples": 10, "step_unit": "batch"},
        2: {"time_s": 3, "steps": 6, "input_examples": 20, "step_unit": "batch"},
    })
    assert summary["training_steps_per_second"] == 2
    assert summary["training_input_examples_per_second"] == 6
    assert summary["throughput_profiled_tasks"] == 2


class SmallModel(nn.Sequential):
    def forward(self, inputs, task_id=None):
        return super().forward(inputs)


@pytest.mark.parametrize("method", ["ewc_vanilla", "ewc_online", "der_pp", "er_ace", "wsn", "lamaml"])
def test_baseline_counts_actual_batches_without_changing_training(tmp_path, method):
    outcomes = []
    for enabled in (False, True):
        torch.manual_seed(7)
        random.seed(7)
        np.random.seed(7)
        model = SmallModel(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        data = TensorDataset(torch.randn(5, 4), torch.arange(5) % 2)
        criterion = nn.CrossEntropyLoss()
        with profiler.Profiler(device="cpu", output_path=tmp_path / "resources.csv" if enabled else None) as profile:
            callback = profile.step if enabled else None
            if method == "ewc_vanilla":
                EWC_Vanilla.train_one_epoch(
                    model, data, optimizer, None, criterion, "cpu", 2, 0, [],
                    set(dict(model.named_parameters())), step_callback=callback,
                )
            elif method == "ewc_online":
                ewc_online_handler.train_one_epoch(
                    model, data, optimizer, None, criterion, "cpu", 2, 0, None, None,
                    set(dict(model.named_parameters())), step_callback=callback,
                )
            elif method == "der_pp":
                der_pp_handler.train_one_epoch(
                    model, data, optimizer, None, criterion, "cpu", 2, 0.1, 0.5,
                    der_pp_handler.ReplayBuffer(5, "cpu"), step_callback=callback,
                )
            elif method == "er_ace":
                er_ace_handler.train_one_epoch(
                    model, data, optimizer, None, "cpu", 2, torch.zeros(2, dtype=torch.bool),
                    er_ace_handler.ReplayBufferXY(5, "cpu"), step_callback=callback,
                )
            elif method == "wsn":
                scores = {name: nn.Parameter(torch.rand_like(parameter)) for name, parameter in model.named_parameters()}
                optimizer.add_param_group({"params": list(scores.values())})
                wsn_handler.train_one_epoch(
                    model, data, optimizer, criterion, "cpu", 2, scores, 0.5, None, 0,
                    step_callback=callback,
                )
            else:
                trainer = lamaml_handler.LaMAMLTrainer(model, {
                    "inner_lr_init": 0.1, "alpha_lr_lr": 0.1, "mem_size": 5,
                    "grad_clip_norm": 1, "glances": 2, "second_order": False,
                }, "cpu")
                trainer.train_on_task(data, 0, 1, 2, step_callback=callback)
                optimizer = trainer.opt_lr
        outcomes.append((model.state_dict(), optimizer.state_dict(), torch.get_rng_state(), random.getstate(), np.random.get_state()))
    torch.testing.assert_close(outcomes[0][:4], outcomes[1][:4], rtol=0, atol=0)
    np.testing.assert_equal(outcomes[0][4], outcomes[1][4])
    assert profile.result.steps == (6 if method == "lamaml" else 3)
    assert profile.result.input_examples == (10 if method == "lamaml" else 5)


def test_dytox_counts_main_training_and_finetuning(tmp_path):
    torch.manual_seed(7)
    model = DyToxModel(image_size=8, channels=3, patch_size=4, classes_per_task=2)
    model.add_task()
    model.add_task()
    data = TensorDataset(torch.randn(5, 3, 8, 8), torch.arange(5) % 4)
    with profiler.Profiler(device="cpu", output_path=tmp_path / "resources.csv") as profile:
        train_stage(model, data, 1, 2, 0.01, step_callback=profile.step)
        train_stage(model, data, 1, 2, 0.01, finetune=True, step_callback=profile.step)
    assert profile.result.steps == 6 and profile.result.input_examples == 10


def test_l2p_counts_batches_without_changing_training(tmp_path):
    outcomes = []
    for enabled in (False, True):
        torch.manual_seed(7)
        backbone = VisionTransformer(
            image_size=8, patch_size=4, num_layers=1, num_heads=2,
            hidden_dim=8, mlp_dim=16, num_classes=2,
        )
        model = l2p_handler.L2PModel(backbone, l2p_handler.PromptPool(2, 1, 8, 1), 2)
        optimizer = torch.optim.Adam([parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.01)
        data = TensorDataset(torch.randn(5, 3, 8, 8), torch.arange(5) % 2)
        with profiler.Profiler(device="cpu", output_path=tmp_path / "resources.csv" if enabled else None) as profile:
            l2p_handler.train_one_epoch(
                model, data, optimizer, "cpu", 2, 1, [0, 1],
                step_callback=profile.step if enabled else None,
            )
        outcomes.append((model.state_dict(), optimizer.state_dict(), torch.get_rng_state()))
    torch.testing.assert_close(outcomes[0], outcomes[1], rtol=0, atol=0)
    assert profile.result.steps == 3 and profile.result.input_examples == 5


def test_l2l_counts_outer_steps_including_warmup(tmp_path, monkeypatch):
    class SmallTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.01))
            self.task = nn.Parameter(torch.tensor(0.1))

        def forward(self, inputs, weights, scores, mask, device):
            count = sum(weight.numel() for weight in weights.values())
            return self.task, self.scale.expand(count)

    monkeypatch.setattr(l2l_method.dataset, "BatchGenerator", EpisodeSampler)
    outcomes = []
    for enabled in (False, True):
        torch.manual_seed(7)
        model = SmallModel(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
        model.pred_with_transformer = ["0"]
        transformer = SmallTransformer()
        method = l2l_method.PROPOSED(model, transformer, nn.CrossEntropyLoss(), {
            **CONFIG, "steps": 3, "warmup_steps": 2, "device": "cpu",
        })
        data = torch.randn(96, 4), torch.arange(96) % 2
        with profiler.Profiler(device="cpu", output_path=tmp_path / "resources.csv" if enabled else None) as profile:
            method.fit(data, 0, print_output=False, step_callback=profile.step if enabled else None)
        outcomes.append((
            model.state_dict(), transformer.state_dict(), method.model_optimizer.state_dict(),
            method.transformer_optimizer.state_dict(), torch.get_rng_state(),
        ))
    torch.testing.assert_close(outcomes[0], outcomes[1], rtol=0, atol=0)
    assert profile.result.steps == 5 and profile.result.input_examples > 0


@pytest.mark.parametrize("frozen", [False, True])
def test_proposed_profiling_preserves_training_and_counts_outer_steps(tmp_path, frozen):
    outcomes = []
    for enabled in (False, True):
        torch.manual_seed(7)
        trainer, _ = build_trainer({**CONFIG, "steps": 3, "warmup_steps": 0, "checkpoint_interval": 0})
        if frozen:
            trainer.transformer_model.requires_grad_(False).eval()
            trainer.theta["transformer"] = {}
        data = torch.randn(96, 4), torch.arange(96) % 2
        with profiler.Profiler(device="cpu", output_path=tmp_path / "resources.csv" if enabled else None) as profile:
            trainer.fit(data, 0, print_output=False, step_callback=profile.step if enabled else None)
        outcomes.append((
            trainer.model.state_dict(), trainer.transformer_model.state_dict(),
            trainer.model_optimizer.state_dict(), trainer.transformer_optimizer.state_dict(),
            trainer.previous_tsk_score, torch.get_rng_state(),
        ))
    torch.testing.assert_close(outcomes[0], outcomes[1], rtol=0, atol=0)
    assert profile.result.steps == 3 and profile.result.input_examples > 0
