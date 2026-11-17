"""
Unit tests for root-level feature_extractor.py (Member 1: Ahmed).
Validates compliance with the Member 1 Contract and Global Rules,
including comprehensive edge-case testing for unusual dimensions,
diverse image modes, boundary values, invalid inputs, and autograd behavior.
"""
import pytest
import torch
import torch.nn as nn
from PIL import Image

from feature_extractor import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    deprocess_tensor,
    device,
    get_vgg_extractor,
    preprocess_image,
)


@pytest.fixture
def sample_pil():
    """Generates a standard test PIL Image."""
    return Image.new("RGB", (300, 200), color=(120, 180, 240))


# =====================================================================
# 1. Standard Preprocessing & Target Size Tests
# =====================================================================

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


# =====================================================================
# 2. Preprocessing Edge Cases: PIL Modes & Color Spaces
# =====================================================================

def test_preprocess_image_rgba_mode():
    """Edge Case: 4-channel RGBA with alpha transparency converted to 3-channel RGB."""
    rgba_img = Image.new("RGBA", (200, 200), color=(255, 128, 64, 128))
    tensor = preprocess_image(rgba_img, target_size=128)
    assert tensor.shape == (1, 3, 128, 128), "Alpha channel must be discarded/converted to 3 RGB channels"


def test_preprocess_image_grayscale_mode():
    """Edge Case: 1-channel Grayscale ('L') converted to 3-channel RGB."""
    gray_img = Image.new("L", (150, 150), color=128)
    tensor = preprocess_image(gray_img, target_size=128)
    assert tensor.shape == (1, 3, 128, 128)
    restored = deprocess_tensor(tensor)
    assert restored.mode == "RGB"
    # In grayscale converted to RGB, all 3 reconstructed channels must be identical
    r, g, b = restored.getpixel((64, 64))
    assert r == g == b


def test_preprocess_image_palette_mode():
    """Edge Case: Palette-based ('P') image converted to 3-channel RGB."""
    pal_img = Image.new("P", (100, 100))
    pal_img.putpalette([i % 256 for i in range(768)])
    tensor = preprocess_image(pal_img, target_size=64)
    assert tensor.shape == (1, 3, 64, 64)


def test_preprocess_image_cmyk_mode():
    """Edge Case: 4-channel subtractive CMYK image converted to 3-channel RGB."""
    cmyk_img = Image.new("CMYK", (100, 100), color=(0, 100, 100, 0))
    tensor = preprocess_image(cmyk_img, target_size=64)
    assert tensor.shape == (1, 3, 64, 64)


def test_preprocess_image_monochrome_1bit_mode():
    """Edge Case: 1-bit bilevel ('1') black-and-white image converted to 3-channel RGB."""
    mono_img = Image.new("1", (80, 80), color=1)
    tensor = preprocess_image(mono_img, target_size=64)
    assert tensor.shape == (1, 3, 64, 64)


# =====================================================================
# 3. Preprocessing Edge Cases: Extreme Aspect Ratios & Boundaries
# =====================================================================

def test_preprocess_image_extreme_aspect_ratios():
    """Edge Case: Highly non-square rectangular images resized to square target_size."""
    # Extremely wide panorama
    wide_img = Image.new("RGB", (1200, 50), color=(100, 150, 200))
    tensor_wide = preprocess_image(wide_img, target_size=128)
    assert tensor_wide.shape == (1, 3, 128, 128)

    # Extremely tall pillar
    tall_img = Image.new("RGB", (50, 1200), color=(100, 150, 200))
    tensor_tall = preprocess_image(tall_img, target_size=128)
    assert tensor_tall.shape == (1, 3, 128, 128)


def test_preprocess_image_tiny_dimensions():
    """Edge Case: 1x1 single-pixel and 2x2 micro images upscaled to target_size."""
    tiny_img = Image.new("RGB", (1, 1), color=(200, 100, 50))
    tensor_tiny = preprocess_image(tiny_img, target_size=64)
    assert tensor_tiny.shape == (1, 3, 64, 64)


def test_preprocess_image_odd_target_sizes():
    """Edge Case: Non-power-of-2 / odd target sizes (e.g. 127, 257)."""
    img = Image.new("RGB", (200, 200), color=(50, 100, 150))
    tensor_127 = preprocess_image(img, target_size=127)
    assert tensor_127.shape == (1, 3, 127, 127)

    tensor_257 = preprocess_image(img, target_size=257)
    assert tensor_257.shape == (1, 3, 257, 257)


def test_preprocess_image_boundary_pixel_values():
    """Edge Case: Pure black (all 0s) and pure white (all 255s) mathematical normalization."""
    # All zeros (black)
    black_img = Image.new("RGB", (32, 32), color=(0, 0, 0))
    tensor_black = preprocess_image(black_img, target_size=32).cpu()
    for c in range(3):
        expected_val = (0.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        assert pytest.approx(tensor_black[0, c, 0, 0].item(), abs=1e-3) == expected_val

    # All 255 (white)
    white_img = Image.new("RGB", (32, 32), color=(255, 255, 255))
    tensor_white = preprocess_image(white_img, target_size=32).cpu()
    for c in range(3):
        expected_val = (1.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        assert pytest.approx(tensor_white[0, c, 0, 0].item(), abs=1e-3) == expected_val


def test_preprocess_image_invalid_inputs():
    """Edge Case: Non-PIL inputs must raise TypeError."""
    for invalid in ["path/to/image.jpg", 12345, None, [1, 2, 3], torch.zeros(1, 3, 32, 32)]:
        with pytest.raises(TypeError):
            preprocess_image(invalid)


# =====================================================================
# 4. Deprocessing Edge Cases: Tensor Shapes, Clamping & Boundaries
# =====================================================================

def test_deprocess_tensor_returns_pil(sample_pil):
    """Verify deprocess_tensor returns an RGB PIL.Image.Image."""
    tensor = preprocess_image(sample_pil, target_size=128)
    restored = deprocess_tensor(tensor)
    assert isinstance(restored, Image.Image)
    assert restored.mode == "RGB"
    assert restored.size == (128, 128)


def test_deprocess_tensor_3d_input(sample_pil):
    """Edge Case: Accepts 3D tensor (3, H, W) without batch dimension."""
    tensor = preprocess_image(sample_pil, target_size=64).squeeze(0)  # Shape (3, 64, 64)
    restored = deprocess_tensor(tensor)
    assert isinstance(restored, Image.Image)
    assert restored.size == (64, 64)


def test_deprocess_tensor_non_square_dimensions():
    """Edge Case: Non-square tensor (1, 3, 60, 120) produces image of size (width=120, height=60)."""
    tensor_rect = torch.zeros(1, 3, 60, 120)
    restored = deprocess_tensor(tensor_rect)
    assert restored.size == (120, 60)  # PIL size is (width, height)


def test_deprocess_tensor_extreme_out_of_bounds_clamping():
    """
    Edge Case: Wild optimizer steps producing extreme normalized values (e.g. -100.0, +100.0).
    Verifies pixel values are safely clamped to [0.0, 1.0], avoiding uint8 wrap-around.
    """
    extreme_tensor = torch.full((1, 3, 16, 16), -100.0)
    restored_min = deprocess_tensor(extreme_tensor)
    # Clamped to 0.0 -> pixel values must be exactly (0, 0, 0)
    assert restored_min.getpixel((0, 0)) == (0, 0, 0)

    extreme_tensor_high = torch.full((1, 3, 16, 16), 100.0)
    restored_max = deprocess_tensor(extreme_tensor_high)
    # Clamped to 1.0 -> pixel values must be exactly (255, 255, 255)
    assert restored_max.getpixel((0, 0)) == (255, 255, 255)


def test_deprocess_tensor_with_requires_grad():
    """Edge Case: Tensor attached to autograd with requires_grad=True detaches cleanly."""
    tensor = torch.zeros(1, 3, 32, 32, requires_grad=True)
    restored = deprocess_tensor(tensor)
    assert isinstance(restored, Image.Image)


def test_deprocess_roundtrip(sample_pil):
    """Verify deprocess_tensor reverses normalization and reconstructs the image accurately."""
    tensor = preprocess_image(sample_pil, target_size=64)
    restored = deprocess_tensor(tensor)
    # Check that reconstructed pixel values match within bicubic quantization tolerance
    assert restored.getpixel((32, 32)) == pytest.approx((120, 180, 240), abs=4)


def test_deprocess_tensor_invalid_shapes():
    """Edge Case: Invalid tensor dimensions must raise ValueError."""
    # Batch size > 1
    with pytest.raises(ValueError, match="expects batch size 1"):
        deprocess_tensor(torch.zeros(2, 3, 32, 32))

    # Wrong channels (1 channel or 4 channels)
    with pytest.raises(ValueError, match="Expected 3 color channels"):
        deprocess_tensor(torch.zeros(1, 1, 32, 32))
    with pytest.raises(ValueError, match="Expected 3 color channels"):
        deprocess_tensor(torch.zeros(1, 4, 32, 32))

    # 2D tensor
    with pytest.raises(ValueError, match="Expected 3D or 4D tensor"):
        deprocess_tensor(torch.zeros(32, 32))

    # 5D tensor
    with pytest.raises(ValueError, match="Expected 3D or 4D tensor"):
        deprocess_tensor(torch.zeros(1, 1, 3, 32, 32))


def test_deprocess_tensor_invalid_types():
    """Edge Case: Non-tensor inputs must raise TypeError."""
    for invalid in [None, "image.jpg", [1, 2, 3], 12345, Image.new("RGB", (10, 10))]:
        with pytest.raises(TypeError):
            deprocess_tensor(invalid)


# =====================================================================
# 5. VGG Feature Extractor Tests & Edge Cases
# =====================================================================

def test_get_vgg_extractor_frozen_and_eval():
    """Verify get_vgg_extractor returns frozen model in eval mode."""
    extractor = get_vgg_extractor()
    assert isinstance(extractor, nn.Module)
    assert not extractor.training, "Extractor must be in eval() mode"

    # Verify all parameters have requires_grad = False
    for param in extractor.parameters():
        assert not param.requires_grad, "All parameters must be frozen"


def test_get_vgg_extractor_eval_mode_locked():
    """Edge Case: train(True) cannot take the model out of eval mode."""
    extractor = get_vgg_extractor()
    extractor.train(True)
    assert not extractor.training, "train(True) must not change eval state"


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


def test_get_vgg_extractor_various_resolutions(sample_pil):
    """Edge Case: Feature extraction on multiple resolutions (256x256, 384x384, 128x128)."""
    extractor = get_vgg_extractor()

    for size in (128, 256, 384):
        tensor = preprocess_image(sample_pil, target_size=size)
        features = extractor(tensor)
        assert features["conv1_1"].shape == (1, 64, size, size)
        assert features["conv4_2"].shape == (1, 512, size // 8, size // 8)
        assert features["conv5_1"].shape == (1, 512, size // 16, size // 16)


def test_get_vgg_extractor_non_square_input():
    """Edge Case: Feature extraction on non-square tensor (1, 3, 256, 128)."""
    extractor = get_vgg_extractor()
    rect_tensor = torch.randn(1, 3, 256, 128, device=device)
    features = extractor(rect_tensor)

    assert features["conv1_1"].shape == (1, 64, 256, 128)
    assert features["conv2_1"].shape == (1, 128, 128, 64)
    assert features["conv3_1"].shape == (1, 256, 64, 32)
    assert features["conv4_1"].shape == (1, 512, 32, 16)
    assert features["conv4_2"].shape == (1, 512, 32, 16)
    assert features["conv5_1"].shape == (1, 512, 16, 8)


def test_get_vgg_extractor_finite_outputs_on_extremes():
    """Edge Case: Feature extraction on zeros and extreme negative values produces finite outputs."""
    extractor = get_vgg_extractor()

    # All zeros
    zero_in = torch.zeros(1, 3, 64, 64, device=device)
    zero_feats = extractor(zero_in)
    for k, v in zero_feats.items():
        assert torch.isfinite(v).all(), f"NaN or Inf found in {k} for zero input"
        # Since outputs are after ReLU, all values must be non-negative >= 0.0
        assert (v >= 0.0).all(), f"Negative activation found in post-ReLU layer {k}"

    # Negative values
    neg_in = torch.full((1, 3, 64, 64), -5.0, device=device)
    neg_feats = extractor(neg_in)
    for k, v in neg_feats.items():
        assert torch.isfinite(v).all()
        assert (v >= 0.0).all()


def test_get_vgg_extractor_invalid_input_shapes():
    """Edge Case: Invalid input shapes to forward() must raise ValueError."""
    extractor = get_vgg_extractor()

    # 3D tensor missing batch dim
    with pytest.raises(ValueError, match="Input must have shape"):
        extractor(torch.zeros(3, 64, 64, device=device))

    # 4 channels instead of 3
    with pytest.raises(ValueError, match="Input must have shape"):
        extractor(torch.zeros(1, 4, 64, 64, device=device))

    # 1 channel instead of 3
    with pytest.raises(ValueError, match="Input must have shape"):
        extractor(torch.zeros(1, 1, 64, 64, device=device))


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


def test_gradient_propagation_multiple_backward_passes(sample_pil):
    """
    Edge Case: Simulate multi-loss branching in style transfer (content + 5 style layers).
    Verifies that non-inplace ReLUs prevent 'modified by an inplace operation' runtime errors.
    """
    tensor = preprocess_image(sample_pil, target_size=64)
    optimizable_input = tensor.clone().requires_grad_(True)

    extractor = get_vgg_extractor()
    features = extractor(optimizable_input)

    # Compute individual losses from separate layers
    content_loss = features["conv4_2"].mean()
    style_losses = [features[k].mean() for k in ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")]
    total_loss = content_loss + sum(style_losses)

    total_loss.backward()

    assert optimizable_input.grad is not None
    assert torch.isfinite(optimizable_input.grad).all()
