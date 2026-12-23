import csv
import random

import numpy as np
import pytest
import torch
from torch import nn

from examples.train_custom_data import EpisodeSampler, build_trainer
from experiments.run_paper import evaluate_task
from block_level_learned_optimization.training_utils import CoherenceController
from tests.test_trainer_gradients import CONFIG


def read_rows(directory, filename):
    with (directory / filename).open(newline="") as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize("log_interval,stop_step", [(2, None), (99, None), (2, 3)])
def test_training_logs_actual_loops_and_terminal_steps(
    tmp_path, monkeypatch, log_interval, stop_step
):
    torch.manual_seed(7)
    config = {
        **CONFIG, "steps": 5, "inner_steps": 3, "lambda_l2": 1e-4,
        "log_interval": log_interval, "checkpoint_interval": 0,
        "use_controller": stop_step is not None,
    }
    trainer, _ = build_trainer(config)
    classification_losses = []
    collected_steps = []
    inner_loop = trainer.inner_loop

    def observe_inner_loop(*arguments, **options):
        collected_steps.append(options["metrics"] is not None)
        return inner_loop(*arguments, **options)

    monkeypatch.setattr(trainer, "inner_loop", observe_inner_loop)

    class RecordingLoss(nn.CrossEntropyLoss):
        def forward(self, predictions, targets):
            loss = super().forward(predictions, targets)
            classification_losses.append(loss.item())
            return loss

    trainer.criterion = RecordingLoss()
    (tmp_path / "metrics_steps.csv").touch()
    if stop_step is not None:
        def stop_controller(controller, gradient):
            controller.steps_seen += 1
            if controller.steps_seen == stop_step:
                controller.last_coherence = -1.0
                controller.last_neg_votes = controller.q
                return controller.STOP

        monkeypatch.setattr(CoherenceController, "update", stop_controller)

    # A new sample must see the previous interval on disk before fit returns.
    sample_count = 0
    get_batch = EpisodeSampler.get_batch

    def observe_saved_rows(sampler, device=None):
        nonlocal sample_count
        sample_count += 1
        if sample_count == log_interval + 1:
            assert read_rows(tmp_path, "metrics_steps.csv")[-1]["step"] == str(log_interval)
            assert read_rows(tmp_path, "metrics_loop_steps.csv")[-1]["phase"] == "outer"
        return get_batch(sampler, device)

    monkeypatch.setattr(EpisodeSampler, "get_batch", observe_saved_rows)
    data = torch.randn(96, 4), torch.arange(96) % 2
    trainer.fit(data, 0, save_dir=tmp_path, print_output=False)

    steps_run = stop_step or config["steps"]
    recorded_steps = sorted({*range(log_interval, steps_run + 1, log_interval), steps_run})
    assert collected_steps == [
        stop_step is not None or step in recorded_steps for step in range(1, steps_run + 1)
    ]
    summaries = read_rows(tmp_path, "metrics_steps.csv")
    assert [int(row["step"]) for row in summaries] == recorded_steps
    assert len(classification_losses) == 6 * steps_run
    loops = read_rows(tmp_path, "metrics_loop_steps.csv")
    assert len(loops) == 3 * len(recorded_steps)
    for step in recorded_steps:
        inner_first, inner_second, outer = [row for row in loops if int(row["step"]) == step]
        assert [(row["phase"], row["inner_step"]) for row in (inner_first, inner_second, outer)] == [
            ("inner", "1"), ("inner", "2"), ("outer", ""),
        ]
        for row, offset in zip((inner_first, inner_second, outer), (1, 3, 5)):
            assert float(row["classification_loss"]) == classification_losses[6 * (step - 1) + offset]
            assert float(row["loss"]) > float(row["classification_loss"])
            assert 0 <= float(row["accuracy"]) <= 1
        assert float(inner_first["lr"]) == config["lr_inner"]
        assert float(outer["model_lr"]) == config["lr"]
    assert summaries[-1]["inner_loss"] == loops[-1]["classification_loss"]
    assert float(summaries[-1]["ms_per_step_total"]) > 0
    events = read_rows(tmp_path, "controller.csv")
    assert events[-1]["event"] == ("converged" if stop_step else "budget_cap")
    assert int(events[-1]["step"]) == steps_run


def test_completed_log_intervals_and_controller_events_survive_failure(tmp_path, monkeypatch):
    torch.manual_seed(7)
    trainer, _ = build_trainer({**CONFIG, "steps": 5, "log_interval": 2})
    get_batch = EpisodeSampler.get_batch
    sample_count = 0

    def fail_after_interval(sampler, device=None):
        nonlocal sample_count
        sample_count += 1
        if sample_count == 2:
            assert [row["event"] for row in read_rows(tmp_path, "controller.csv")] == ["decay"]
        if sample_count == 3:
            raise RuntimeError("interrupted task")
        return get_batch(sampler, device)

    def decay_controller(controller, gradient):
        controller.steps_seen += 1
        if controller.steps_seen == 1:
            controller.n_decays += 1
            controller.last_coherence = -1.0
            controller.last_neg_votes = controller.q
            return controller.DECAY

    monkeypatch.setattr(EpisodeSampler, "get_batch", fail_after_interval)
    monkeypatch.setattr(CoherenceController, "update", decay_controller)
    data = torch.randn(96, 4), torch.arange(96) % 2
    with pytest.raises(RuntimeError, match="interrupted task"):
        trainer.fit(data, 0, save_dir=tmp_path, print_output=False)
    assert [row["step"] for row in read_rows(tmp_path, "metrics_steps.csv")] == ["2"]
    assert read_rows(tmp_path, "metrics_loop_steps.csv")[-1]["phase"] == "outer"
    per_tensor_rows = read_rows(tmp_path, "metrics_per_tensor.csv")
    assert per_tensor_rows
    for row in per_tensor_rows:
        assert float(row["grad_abs_mean"]) >= 0
        assert 0 <= float(row["score_mean"]) <= 1
        assert float(row["weight_abs_mean"]) >= 0
        if row["update_grad_cosine_sim"] != "":
            assert -1.0001 <= float(row["update_grad_cosine_sim"]) <= 1.0001
    assert [row["event"] for row in read_rows(tmp_path, "controller.csv")] == ["decay"]


def test_phase_timing_toggle_preserves_training_and_gradient_logs(tmp_path, capsys):
    outcomes = []
    diagnostics = []
    for enabled in (True, False):
        torch.manual_seed(7)
        directory = tmp_path / str(enabled)
        directory.mkdir()
        trainer, _ = build_trainer({
            **CONFIG, "steps": 3, "log_interval": 2, "checkpoint_interval": 0,
            "use_controller": False, "profile_phase_timing": enabled,
        })
        data = torch.randn(96, 4), torch.arange(96) % 2
        trainer.fit(data, 0, save_dir=directory)
        outcomes.append((
            trainer.model.state_dict(), trainer.transformer_model.state_dict(),
            trainer.model_optimizer.state_dict(), trainer.transformer_optimizer.state_dict(),
            trainer.previous_tsk_score, torch.get_rng_state(),
        ))
        rows = read_rows(directory, "metrics_steps.csv")
        for row in rows:
            timings = [value for key, value in row.items() if key.startswith("ms_per_step_")]
            if enabled:
                assert all(float(value) > 0 for value in timings)
            else:
                assert timings == [""] * 5
            assert float(row["meta_grad_norm"]) > 0
        diagnostics.append([
            {key: value for key, value in row.items() if not key.startswith("ms_per_step_")}
            for row in rows
        ])
        assert ("timer (last" in capsys.readouterr().out) == enabled
    torch.testing.assert_close(outcomes[0], outcomes[1], rtol=0, atol=0)
    assert diagnostics[0] == diagnostics[1]


@pytest.mark.parametrize("frozen", [False, True])
def test_logging_preserves_weights_optimizers_and_randomness(tmp_path, frozen):
    outcomes = []
    for save_dir in (None, tmp_path):
        torch.manual_seed(7)
        trainer, _ = build_trainer({
            **CONFIG, "steps": 5, "inner_steps": 3, "log_interval": 2,
            "checkpoint_interval": 0,
            "use_controller": False,
        })
        if frozen:
            trainer.transformer_model.requires_grad_(False).eval()
            trainer.theta["transformer"] = {}
        data = torch.randn(96, 4), torch.arange(96) % 2
        for task_id in range(2):
            trainer.fit(data, task_id, save_dir=save_dir, print_output=False)
        outcomes.append({
            "model": trainer.model.state_dict(),
            "transformer": trainer.transformer_model.state_dict(),
            "model_optimizer": trainer.model_optimizer.state_dict(),
            "transformer_optimizer": trainer.transformer_optimizer.state_dict(),
            "importance": trainer.previous_tsk_score,
            "rng": torch.get_rng_state(),
        })
    torch.testing.assert_close(outcomes[0], outcomes[1], rtol=0, atol=0)
    rows = read_rows(tmp_path, "metrics_steps.csv")
    assert [(row["task_id"], row["step"]) for row in rows] == [
        (str(task), str(step)) for task in range(2) for step in (2, 4, 5)
    ]


@pytest.mark.parametrize("query_eval_mode,frozen", [(True, False), (False, False), (False, True)])
def test_evaluation_saves_existing_curves_without_extra_adaptation(
    tmp_path, monkeypatch, query_eval_mode, frozen
):
    torch.manual_seed(7)
    trainer, _ = build_trainer({**CONFIG, "query_eval_mode": query_eval_mode, "test_steps": 3})
    if frozen:
        trainer.transformer_model.requires_grad_(False).eval()
    data = torch.randn(96, 4), torch.arange(96) % 2
    evaluate_episode = trainer.adapt_and_evaluate
    curves = []

    def record_episode(*arguments, **options):
        result = evaluate_episode(*arguments, **options)
        curves.append(result)
        return result

    monkeypatch.setattr(trainer, "adapt_and_evaluate", record_episode)
    python_state, numpy_state, torch_state = (
        random.getstate(), np.random.get_state(), torch.get_rng_state(),
    )
    score = evaluate_task(trainer, data, 0, 7, nb_test_batch=2)
    saved_score = evaluate_task(
        trainer, data, 0, 7, nb_test_batch=2, save_dir=tmp_path,
        evaluation_context={"phase": "online", "training_dataset": "source", "outer_step": 5},
    )
    assert score == saved_score and len(curves) == 4
    assert curves[:2] == curves[2:]
    rows = read_rows(tmp_path, "evaluation_steps.csv")
    assert [int(row["adaptation_updates"]) for row in rows] == [0, 1, 2]
    assert all(row["phase"] == "online" and row["outer_step"] == "5" for row in rows)
    assert all(
        row["episodes"] == "2" and row["frozen_optimizer"] == str(query_eval_mode or frozen)
        for row in rows
    )
    np.testing.assert_array_equal(
        [float(row["query_accuracy"]) for row in rows], np.mean([result[0] for result in curves[:2]], axis=0)
    )
    np.testing.assert_array_equal(
        [float(row["query_loss"]) for row in rows], np.mean([result[1] for result in curves[:2]], axis=0)
    )
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
