"""Mathematical and optimization tests for the MoodShift style engine."""

from io import BytesIO
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import style_engine
from utils.device_utils import get_default_device


class TinyFeatureExtractor(nn.Module):
    """Small differentiable extractor used to test optimization without downloads."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv2d(4, 4, kernel_size=1) for _ in range(5))
        self.input_layer = nn.Conv2d(3, 4, kernel_size=1)
        self.inputs = []
        with torch.no_grad():
            for layer in (*self.layers, self.input_layer):
                layer.weight.fill_(0.25)
                layer.bias.fill_(0.05)

    def forward(self, image):
        self.inputs.append(image.detach().clone())
        outputs = {}
        value = F.relu(self.input_layer(image))
        outputs["conv1_1"] = value
        value = F.avg_pool2d(value, 2, ceil_mode=True)
        value = F.relu(self.layers[0](value))
        outputs["conv2_1"] = value
        value = F.avg_pool2d(value, 2, ceil_mode=True)
        value = F.relu(self.layers[1](value))
        outputs["conv3_1"] = value
        value = F.avg_pool2d(value, 2, ceil_mode=True)
        value = F.relu(self.layers[2](value))
        outputs["conv4_1"] = value
        outputs["conv4_2"] = F.relu(self.layers[3](value))
        value = F.avg_pool2d(outputs["conv4_2"], 2, ceil_mode=True)
        outputs["conv5_1"] = F.relu(self.layers[4](value))
        return outputs


def test_gram_matrix_shape_symmetry_and_gradient():
    features = torch.rand(1, 3, 5, 7, requires_grad=True)
    gram = style_engine.compute_gram_matrix(features)
    assert gram.shape == (3, 3)
    assert torch.allclose(gram, gram.T)
    gram.sum().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_content_style_tv_and_total_losses_are_scalars():
    generated = {
        layer: torch.rand(1, 4, 8, 8, requires_grad=True)
        for layer in (*style_engine.STYLE_LAYERS, "conv4_2")
    }
    target = {
        layer: torch.rand(1, 4, 8, 8)
        for layer in (*style_engine.STYLE_LAYERS, "conv4_2")
    }
    content = style_engine.compute_content_loss(generated, target)
    style = style_engine.compute_style_loss(generated, target)
    tv = style_engine.compute_tv_loss(torch.rand(1, 3, 8, 8, requires_grad=True))
    total = style_engine.compute_total_loss(content, style, tv, 1.0, 1e5, 1e-4)
    assert all(loss.ndim == 0 for loss in (content, style, tv, total))
    total.backward()
    assert generated["conv4_2"].grad is not None


def test_loss_validation_rejects_negative_weight():
    with pytest.raises(ValueError, match="non-negative"):
        style_engine.compute_total_loss(
            torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0), -1.0, 1.0, 1.0
        )


def test_default_device_prefers_directml_when_cuda_is_unavailable(monkeypatch):
    directml_device = torch.device("privateuseone:0")
    directml = SimpleNamespace(device=lambda: directml_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_directml", directml)

    assert get_default_device() == directml_device


def test_default_device_falls_back_to_cpu_without_directml(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_directml", None)

    assert get_default_device() == torch.device("cpu")


def test_optimization_uses_cpu_when_directml_is_selected(monkeypatch):
    monkeypatch.setattr(
        style_engine, "get_default_device", lambda: torch.device("privateuseone:0")
    )

    assert style_engine._optimization_device() == torch.device("cpu")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
))])
def test_run_mood_transfer_outputs_progress_and_freezes_extractor(monkeypatch, device):
    extractor = TinyFeatureExtractor().to(device)
    assert any(parameter.requires_grad for parameter in extractor.parameters())
    monkeypatch.setattr(style_engine, "get_default_device", lambda: torch.device(device))

    def get_extractor(requested_device):
        return extractor.to(requested_device)

    monkeypatch.setattr(style_engine, "_get_cached_extractor", get_extractor)
    content = Image.new("RGB", (20, 18), (30, 80, 120))
    mood = Image.new("RGBA", (16, 24), (210, 30, 70, 180))
    progress = []

    output, history = style_engine.run_mood_transfer(
        content,
        mood,
        style_weight=100.0,
        iterations=3,
        image_size=16,
        progress_callback=lambda step, total, loss: progress.append((step, total, loss)),
    )

    assert isinstance(output, Image.Image)
    assert output.mode == "RGB"
    assert len(history) == 3 and all(torch.isfinite(torch.tensor(history)))
    assert [(step, total) for step, total, _ in progress] == [(1, 3), (2, 3), (3, 3)]
    assert all(loss == history[index] for index, (_, _, loss) in enumerate(progress))
    assert extractor.inputs[3].min().item() < 0
    assert output.tobytes() != content.resize(output.size).convert("RGB").tobytes()
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in extractor.parameters())

    encoded = BytesIO()
    output.save(encoded, format="PNG")
    assert encoded.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
