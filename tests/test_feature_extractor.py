"""
Unit tests for root-level feature_extractor.py (Member 1: Ahmed).
Validates compliance with the Member 1 Contract and Global Rules.
"""
import pytest
import torch
import torch.nn as nn
from PIL import Image

from feature_extractor import (
    LAYER_INDEX_MAP,
    deprocess_tensor,
    device,
    get_vgg_extractor,
    preprocess_image,
)


@pytest.fixture
def sample_pil():
    """Generates a test PIL Image."""
    return Image.new("RGB", (300, 200), color=(120, 180, 240))


def test_preprocess_image_default_target_size(sample_pil):
    """Verify default target_size is 512 and tensor shape is (1, 3, 512, 512)."""
    tensor = preprocess_image(sample_pil)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 512, 512)
    assert tensor.device == device


def test_preprocess_image_custom_target_size(sample_pil):
    """Verify custom target_size (e.g. 256)."""
    tensor = preprocess_image(sample_pil, target_size=256)
    assert tensor.shape == (1, 3, 256, 256)


def test_preprocess_image_invalid_type():
    """Verify non-PIL inputs raise TypeError (enforcing inter-module image standard)."""
    with pytest.raises(TypeError):
        preprocess_image("path/to/image.jpg")


def test_deprocess_tensor_returns_pil(sample_pil):
    """Verify deprocess_tensor returns an RGB PIL.Image.Image."""
    tensor = preprocess_image(sample_pil, target_size=128)
    restored = deprocess_tensor(tensor)
    assert isinstance(restored, Image.Image)
    assert restored.mode == "RGB"
    assert restored.size == (128, 128)


def test_deprocess_roundtrip(sample_pil):
    """Verify deprocess_tensor reverses normalization and reconstructs the image accurately."""
    tensor = preprocess_image(sample_pil, target_size=64)
    restored = deprocess_tensor(tensor)
    # Check that reconstructed pixel values match within bicubic quantization tolerance
    assert restored.getpixel((32, 32)) == pytest.approx((120, 180, 240), abs=4)


def test_get_vgg_extractor_frozen_and_eval():
    """Verify get_vgg_extractor returns frozen model in eval mode."""
    extractor = get_vgg_extractor()
    assert isinstance(extractor, nn.Module)
    assert not extractor.training, "Extractor must be in eval() mode"

    # Verify all parameters have requires_grad = False
    for param in extractor.parameters():
        assert not param.requires_grad, "All parameters must be frozen"


def test_get_vgg_extractor_avgpool_mandated():
    """Verify that MaxPool2d layers are replaced with AvgPool2d."""
    extractor = get_vgg_extractor()
    has_maxpool = any(isinstance(m, nn.MaxPool2d) for m in extractor.features)
    has_avgpool = any(isinstance(m, nn.AvgPool2d) for m in extractor.features)
    assert not has_maxpool, "MaxPool2d layers must be replaced"
    assert has_avgpool, "AvgPool2d layers must be present"


def test_get_vgg_extractor_feature_keys_and_shapes(sample_pil):
    """Verify exact 6 keys and correct feature shapes for 512x512 input."""
    tensor = preprocess_image(sample_pil, target_size=512)
    extractor = get_vgg_extractor()
    features = extractor(tensor)

    expected_keys = {"conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv4_2", "conv5_1"}
    assert set(features.keys()) == expected_keys

    # Shapes for 512x512:
    assert features["conv1_1"].shape == (1, 64, 512, 512)
    assert features["conv2_1"].shape == (1, 128, 256, 256)
    assert features["conv3_1"].shape == (1, 256, 128, 128)
    assert features["conv4_1"].shape == (1, 512, 64, 64)
    assert features["conv4_2"].shape == (1, 512, 64, 64)
    assert features["conv5_1"].shape == (1, 512, 32, 32)


def test_gradient_propagation_to_input(sample_pil):
    """Verify gradients propagate back to input tensor while VGG weights stay frozen."""
    tensor = preprocess_image(sample_pil, target_size=128)
    optimizable_input = tensor.clone().requires_grad_(True)

    extractor = get_vgg_extractor()
    features = extractor(optimizable_input)

    loss = features["conv4_2"].sum() + features["conv1_1"].sum()
    loss.backward()

    assert optimizable_input.grad is not None, "Gradient must reach input tensor"
    assert (optimizable_input.grad != 0).any(), "Gradient must be non-zero"

    # Confirm model parameters accumulated zero gradients
    for param in extractor.parameters():
        assert param.grad is None, "VGG parameters must not accumulate gradients"

