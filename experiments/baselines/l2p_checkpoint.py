"""Load the Flax ViT-B/16 weights referenced by the Google L2P release."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import vit_b_16


CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "data/pretrained/ViT-B_16.npz"
CHECKPOINT_URL = "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz"
CHECKPOINT_SHA256 = "ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d"


def load_l2p_backbone():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Download {CHECKPOINT_URL} to {CHECKPOINT_PATH}")
    with CHECKPOINT_PATH.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError(f"Unexpected SHA-256 for L2P checkpoint {CHECKPOINT_PATH}")

    backbone = vit_b_16(weights=None)
    backbone.heads = nn.Identity()
    with np.load(CHECKPOINT_PATH, allow_pickle=False) as archive:
        state = {
            "class_token": torch.from_numpy(archive["cls"]),
            "conv_proj.weight": torch.from_numpy(archive["embedding/kernel"]).permute(3, 2, 0, 1),
            "conv_proj.bias": torch.from_numpy(archive["embedding/bias"]),
            "encoder.pos_embedding": torch.from_numpy(
                archive["Transformer/posembed_input/pos_embedding"]
            ),
        }
        for suffix, source in (("weight", "scale"), ("bias", "bias")):
            state[f"encoder.ln.{suffix}"] = torch.from_numpy(
                archive[f"Transformer/encoder_norm/{source}"]
            )
        for index, layer in enumerate(backbone.encoder.layers):
            source = f"Transformer/encoderblock_{index}"
            target = f"encoder.layers.encoder_layer_{index}"
            attention = f"{source}/MultiHeadDotProductAttention_1"
            for target_norm, source_norm in (("ln_1", "LayerNorm_0"), ("ln_2", "LayerNorm_2")):
                state[f"{target}.{target_norm}.weight"] = torch.from_numpy(
                    archive[f"{source}/{source_norm}/scale"]
                )
                state[f"{target}.{target_norm}.bias"] = torch.from_numpy(
                    archive[f"{source}/{source_norm}/bias"]
                )
            for target_dense, source_dense in (("0", "Dense_0"), ("3", "Dense_1")):
                dense = f"{source}/MlpBlock_3/{source_dense}"
                state[f"{target}.mlp.{target_dense}.weight"] = torch.from_numpy(
                    archive[f"{dense}/kernel"]
                ).T
                state[f"{target}.mlp.{target_dense}.bias"] = torch.from_numpy(
                    archive[f"{dense}/bias"]
                )
            state[f"{target}.self_attention.in_proj_weight"] = torch.cat([
                torch.from_numpy(archive[f"{attention}/{name}/kernel"]).flatten(1).T
                for name in ("query", "key", "value")
            ])
            state[f"{target}.self_attention.in_proj_bias"] = torch.cat([
                torch.from_numpy(archive[f"{attention}/{name}/bias"]).flatten()
                for name in ("query", "key", "value")
            ])
            state[f"{target}.self_attention.out_proj.weight"] = torch.from_numpy(
                archive[f"{attention}/out/kernel"]
            ).flatten(0, 1).T
            state[f"{target}.self_attention.out_proj.bias"] = torch.from_numpy(
                archive[f"{attention}/out/bias"]
            )
            layer.mlp[1].approximate = "tanh"
    backbone.load_state_dict(state, strict=True)
    return backbone
