"""ConViT encoder and independent task attention for DyTox."""

import math

import torch
from torch import nn
from torchvision.ops import StochasticDepth


def initialize_linear(layer):
    nn.init.trunc_normal_(layer.weight, std=0.02)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def feedforward(width):
    return nn.Sequential(
        initialize_linear(nn.Linear(width, width * 4)),
        nn.GELU(),
        initialize_linear(nn.Linear(width * 4, width)),
    )


class GatedPositionalSelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query_key = initialize_linear(nn.Linear(width, width * 2, bias=False))
        self.value = nn.Linear(width, width, bias=False)
        self.position = initialize_linear(nn.Linear(3, heads))
        self.output = initialize_linear(nn.Linear(width, width))
        self.gate = nn.Parameter(torch.ones(heads))

        # Seed nearby offsets while retaining the other heads' learned priors.
        with torch.no_grad():
            nn.init.eye_(self.value.weight)
            side = math.isqrt(heads)
            center = (side - 1) / 2
            for row in range(side):
                for column in range(side):
                    self.position.weight[row * side + column] = torch.tensor(
                        [2 * (row - center), 2 * (column - center), -1.0]
                    )

    def forward(self, tokens, offsets):
        batch, patches, width = tokens.shape
        query, key = self.query_key(tokens).reshape(
            batch, patches, 2, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4)
        values = self.value(tokens).reshape(batch, patches, self.heads, self.head_width)
        values = values.transpose(1, 2)
        content = ((query @ key.transpose(-2, -1)) * self.head_width ** -0.5).softmax(-1)
        position = self.position(offsets).permute(2, 0, 1).softmax(-1)
        gate = self.gate.sigmoid()[None, :, None, None]
        attention = (1 - gate) * content + gate * position
        attention = attention / attention.sum(dim=-1, keepdim=True)
        return self.output((attention @ values).transpose(1, 2).reshape(batch, patches, width))


class SpatialBlock(nn.Module):
    def __init__(self, width, heads, drop_path):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = GatedPositionalSelfAttention(width, heads)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = feedforward(width)
        self.drop_path = StochasticDepth(drop_path, mode="row")

    def forward(self, tokens, offsets):
        tokens = tokens + self.drop_path(self.attention(self.attention_norm(tokens), offsets))
        return tokens + self.drop_path(self.feedforward(self.feedforward_norm(tokens)))


class ConViTEncoder(nn.Module):
    def __init__(self, image_size, channels, patch_size, width, heads):
        super().__init__()
        self.patch_embed = nn.Conv2d(channels, width, patch_size, stride=patch_size)
        axis = torch.arange(image_size // patch_size)
        row, column = torch.meshgrid(axis, axis, indexing="ij")
        coordinates = torch.stack((column.flatten(), row.flatten()), dim=1)
        offsets = coordinates[None, :, :] - coordinates[:, None, :]
        features = torch.cat((offsets, offsets.square().sum(-1, keepdim=True)), dim=-1)
        self.register_buffer("offsets", features.float(), persistent=False)
        self.position = nn.Parameter(torch.empty(1, len(coordinates), width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList([
            SpatialBlock(width, heads, 0.1 * index / 5) for index in range(5)
        ])

    def forward(self, images):
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            tokens = block(tokens, self.offsets)
        return tokens


class TaskAttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attention.in_proj_bias = None
        nn.init.trunc_normal_(self.attention.in_proj_weight, std=0.02)
        initialize_linear(self.attention.out_proj)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = feedforward(width)
        self.drop_path = StochasticDepth(0.1, mode="row")

    def forward(self, token, patches):
        normalized = self.attention_norm(torch.cat((token, patches), dim=1))
        output, _ = self.attention(normalized[:, :1], normalized, normalized, need_weights=False)
        token = token + self.drop_path(output)
        return (token + self.drop_path(self.feedforward(self.feedforward_norm(token)))).squeeze(1)


class DyToxModel(nn.Module):
    def __init__(self, image_size, channels, patch_size, classes_per_task):
        super().__init__()
        self.width = 384
        self.heads = 12
        self.classes_per_task = classes_per_task
        self.encoder = ConViTEncoder(image_size, channels, patch_size, self.width, self.heads)
        self.task_attention = TaskAttentionBlock(self.width, self.heads)
        self.task_tokens = nn.ParameterList()
        self.classifiers = nn.ModuleList()
        self.divergence = None

    def add_task(self):
        self.encoder.requires_grad_(True)
        self.task_tokens.requires_grad_(False)
        self.classifiers.requires_grad_(False)
        token = nn.Parameter(self.encoder.position.new_empty(1, 1, self.width))
        nn.init.trunc_normal_(token, std=0.02)
        self.task_tokens.append(token)
        self.classifiers.append(self.new_classifier(self.classes_per_task))
        if len(self.task_tokens) > 1:
            self.divergence = self.new_classifier(self.classes_per_task + 1)

    def new_classifier(self, classes):
        return nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, classes))

    def features(self, images):
        patches = self.encoder(images)
        return [
            self.task_attention(token.expand(len(images), -1, -1), patches)
            for token in self.task_tokens
        ]

    def classify(self, features):
        return torch.cat([
            head(feature) for head, feature in zip(self.classifiers, features)
        ], dim=1)

    def forward(self, images):
        return self.classify(self.features(images))
