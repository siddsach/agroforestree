#!/usr/bin/env python3
"""B026 current-data core19 location-prior architectures and shared loss."""

import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinateEncoding(nn.Module):
    """Deterministic multiscale spherical encoding for current-data SINR."""

    def __init__(self, levels=12):
        super().__init__()
        self.levels = int(levels)

    @property
    def output_dim(self):
        return 4 * self.levels + 3

    def forward(self, latitude_longitude):
        latitude = torch.deg2rad(latitude_longitude[:, 0:1])
        longitude = torch.deg2rad(latitude_longitude[:, 1:2])
        frequencies = (2.0 ** torch.arange(
            self.levels, device=latitude_longitude.device, dtype=latitude_longitude.dtype
        )).reshape(1, -1)
        features = [
            torch.sin(latitude * frequencies), torch.cos(latitude * frequencies),
            torch.sin(longitude * frequencies), torch.cos(longitude * frequencies),
            torch.cos(latitude) * torch.cos(longitude),
            torch.cos(latitude) * torch.sin(longitude), torch.sin(latitude),
        ]
        return torch.cat(features, dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        hidden = self.fc2(self.dropout(F.gelu(self.fc1(self.norm(values)))))
        return values + self.dropout(hidden)


class SINRCoordinateModel(nn.Module):
    """Current occurrence-trained coordinate encoder/residual MLP/core19 head."""

    def __init__(self, classes=19, levels=12, width=256, blocks=4, dropout=0.1):
        super().__init__()
        self.coordinate_encoding = CoordinateEncoding(levels)
        self.input = nn.Linear(self.coordinate_encoding.output_dim, width)
        self.residual = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(blocks)])
        self.head = nn.Linear(width, classes)

    def forward(self, latitude_longitude):
        encoded = self.coordinate_encoding(latitude_longitude.float())
        hidden = F.gelu(self.input(encoded))
        return self.head(self.residual(hidden))


class SatCLIPBioCLIPModel(nn.Module):
    """Frozen SatCLIP coordinates -> trained projector -> frozen BioCLIP text bank."""

    def __init__(self, location_encoder, location_dim, text_bank, hidden=512, temperature=0.07):
        super().__init__()
        self.location_encoder = location_encoder
        for parameter in self.location_encoder.parameters():
            parameter.requires_grad = False
        bank = F.normalize(torch.as_tensor(text_bank, dtype=torch.float32), dim=1)
        self.register_buffer("text_bank", bank)
        self.projector = nn.Sequential(
            nn.Linear(int(location_dim), int(hidden)), nn.GELU(), nn.LayerNorm(int(hidden)),
            nn.Linear(int(hidden), int(bank.shape[1])),
        )
        self.class_bias = nn.Parameter(torch.zeros(bank.shape[0]))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(float(temperature))))

    def train(self, mode=True):
        super().train(mode)
        # The endpoint is an immutable feature extractor; parent training mode
        # must never reactivate endpoint dropout or mutable normalization.
        self.location_encoder.eval()
        return self

    def forward(self, latitude_longitude):
        longitude_latitude = latitude_longitude[:, [1, 0]].double()
        with torch.no_grad():
            location = self.location_encoder(longitude_latitude).float()
        projected = F.normalize(self.projector(location), dim=1)
        temperature = self.log_temperature.exp().clamp(0.01, 1.0)
        return projected @ self.text_bank.t() / temperature + self.class_bias


def load_satclip_encoder(repo_path, checkpoint_path, device):
    repo_path = Path(repo_path)
    loader_path = repo_path / "load_lightweight.py"
    if not loader_path.is_file():
        raise RuntimeError("pinned SatCLIP lightweight loader absent: {}".format(loader_path))
    spec = importlib.util.spec_from_file_location("b023_satclip_lightweight", str(loader_path))
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(repo_path))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    encoder = module.get_satclip_loc_encoder(str(checkpoint_path), str(device)).to(device).eval()
    return encoder


def focal_binary_loss(logits, class_indices, labels, sample_weights):
    selected = logits.gather(1, class_indices.reshape(-1, 1)).reshape(-1)
    losses = F.binary_cross_entropy_with_logits(selected, labels.float(), reduction="none")
    weights = sample_weights.float()
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)


def target_multilabel_loss(logits, class_indices, is_core19):
    target = torch.zeros_like(logits)
    core = is_core19.bool()
    if core.any():
        target[core, class_indices[core]] = 1.0
    return F.binary_cross_entropy_with_logits(logits, target)


def trainable_parameter_names(model):
    return sorted(name for name, parameter in model.named_parameters() if parameter.requires_grad)
