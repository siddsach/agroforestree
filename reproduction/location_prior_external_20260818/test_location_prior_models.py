#!/usr/bin/env python3
"""CPU unit tests for B026 dual core19 location-prior architectures."""

import torch
import torch.nn as nn
import unittest

from reproduction.location_prior_external_20260818.location_prior_models import (
    CoordinateEncoding, SINRCoordinateModel, SatCLIPBioCLIPModel,
    focal_binary_loss, target_multilabel_loss, trainable_parameter_names,
)


class FakeSatCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 8)

    def forward(self, coordinates):
        return self.linear(coordinates.float())


class ModelTests(unittest.TestCase):
    def test_coordinate_encoding_shape_and_determinism(self):
        encoder = CoordinateEncoding(levels=4)
        coordinates = torch.tensor([[12.0, 77.0], [26.0, 74.0]])
        first = encoder(coordinates)
        second = encoder(coordinates)
        self.assertEqual(tuple(first.shape), (2, 19))
        self.assertTrue(torch.equal(first, second))

    def test_current_sinr_has_core19_head_and_no_checkpoint_dependency(self):
        model = SINRCoordinateModel(classes=19, levels=4, width=16, blocks=2, dropout=0.0)
        output = model(torch.tensor([[12.0, 77.0], [26.0, 74.0]]))
        self.assertEqual(tuple(output.shape), (2, 19))
        self.assertEqual(model.head.out_features, 19)

    def test_satclip_bioclip_freezes_endpoints_and_trains_projector(self):
        endpoint = FakeSatCLIP()
        bank = torch.randn(19, 12)
        model = SatCLIPBioCLIPModel(endpoint, 8, bank, hidden=16)
        output = model(torch.tensor([[12.0, 77.0], [26.0, 74.0]]))
        self.assertEqual(tuple(output.shape), (2, 19))
        self.assertFalse(any(parameter.requires_grad for parameter in model.location_encoder.parameters()))
        model.train()
        self.assertTrue(model.training)
        self.assertFalse(model.location_encoder.training)
        names = trainable_parameter_names(model)
        self.assertTrue(any(name.startswith("projector") for name in names))
        self.assertIn("class_bias", names)

    def test_shared_losses_are_finite(self):
        logits = torch.randn(3, 19, requires_grad=True)
        focal = focal_binary_loss(
            logits, torch.tensor([0, 1, 2]), torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, 0.25, 1.0])
        )
        target = target_multilabel_loss(logits, torch.tensor([0, 1, 2]), torch.tensor([1, 0, 1]))
        total = focal + target
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
