"""Paper experiment defaults and named plan overrides."""

import math

from exp_runner_1_1_config import BASE_CONFIG, DATASET_CONFIGS, VARIANTS

from block_level_learned_optimization.parameter_scope import DEFAULT_BLOCK_ROWS


DEFAULT_LOG_INTERVAL = 100

PAPER_CONFIG = {
    "share_transformer": True,
    "datasets": ["splitmnist", "cifar100_vit"],
    "seeds": [0, 42, 67],
    "steps": 1000,
    "test_steps": 10,
    "log_interval": DEFAULT_LOG_INTERVAL,
    "profile_phase_timing": True,
    "embedding_size": 16,
    "n_layers": 2,
    "block_rows": DEFAULT_BLOCK_ROWS,
    "lr": 1e-3,
    "lr_inner": 1e-3,
    "lr_transformer": 1e-4,
    "clamping_transformer": 1.0,
    "task_encoder": "resnet18",
    "use_weight_stats": True,
    "use_block_signature": True,
    "use_stability": True,
    "plasticity_scales": [0.1, 1.0],
    "use_ema": False,
    "c": 1.0,
    "top_K": 1.0,
    "importance_eps": 0.0,
    "dummy_loss_weight": 0.0,
}

_PILOT_BUDGET = {"seeds": [0], "max_tasks": 3}
PAPER_PLANS = {
    "shared": {**_PILOT_BUDGET, "share_transformer": True},
    "separate": {**_PILOT_BUDGET, "share_transformer": False},
    "shared_three_models": {
        "share_transformer": True,
        "datasets": ["splitmnist", "cifar100_vit", "cifar100_resnet"],
        "seeds": [0],
        "max_tasks": 3,
        "steps": 3000,
    },
}

MODEL_KEYS = (
    "base_dataset",
    "model_class",
    "input_dim",
    "input_size",
    "num_labels",
    "n",
    "features_dim",
    "vit_patch_size",
    "vit_num_heads",
    "vit_num_layers",
)

# Use the existing thesis settings to test each component against the shared baseline.
PAPER_VARIANTS = {
    "base": {},
    "no_task_encoder": {"task_encoder": "none"},
    "no_weight_stats": VARIANTS["no_weight_stats"],
    "no_block_signature": VARIANTS["no_block_signature"],
    "no_stability": {"use_stability": False},
    "no_magnitude_gate": {"plasticity_scales": None},
    "with_ema": {"use_ema": True},
    "with_soft_mask": {"c": BASE_CONFIG["c"]},
    "with_top_k": {"top_K": BASE_CONFIG["top_K"]},
    "with_importance_threshold": {"importance_eps": BASE_CONFIG["importance_eps"]},
    "with_task_loss": {"dummy_loss_weight": 1e-3},
}


def make_paper_config(dataset_name, settings, seed, variant="base"):
    model_config = DATASET_CONFIGS[dataset_name]
    width = settings["embedding_size"]
    num_heads = 4
    if width < 1 or width % num_heads:
        raise ValueError(f"embedding_size must be a positive multiple of {num_heads}")
    if settings["n_layers"] < 1 or settings["steps"] < 1 or settings["test_steps"] < 1:
        raise ValueError("n_layers, steps and test_steps must be positive")
    for key in ("max_tasks", "block_rows", "log_interval"):
        if settings.get(key) is not None and settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("lr", "lr_inner", "lr_transformer", "clamping_transformer"):
        if key in settings and (not math.isfinite(settings[key]) or settings[key] <= 0):
            raise ValueError(f"{key} must be finite and positive")
    return {
        **{key: model_config[key] for key in MODEL_KEYS if key in model_config},
        **{
            key: value
            for key, value in settings.items()
            if key not in ("share_transformer", "datasets", "seeds")
        },
        "dataset": dataset_name,
        "seed": seed,
        "ablation_variant": variant,
        "method": "proposed",
        "training_layers": "all_but_head",
        "block_strategy": "row_wise",
        "num_heads": num_heads,
        "dim_feedforward": 4 * width,
        "dropout": 0.0,
        "inner_steps": 2,
        "warmup_steps": 0,
        "lambda_l2": 1e-4,
        "k": 5,
        "momentum": 0.0,
        "use_bn": True,
        "use_layer_id": False,
        "use_tensor_embedding": False,
        "use_block_pos_embedding": False,
        "use_pos_encoder": False,
        "use_signed_gradient_basis": True,
        "ema_beta": BASE_CONFIG["ema_beta"],
        "use_controller": False,
        "query_eval_mode": True,
        "log_interval": settings.get(
            "log_interval", min(DEFAULT_LOG_INTERVAL, settings["steps"])
        ),
        "checkpoint_interval": 0,
        **PAPER_VARIANTS[variant],
    }
