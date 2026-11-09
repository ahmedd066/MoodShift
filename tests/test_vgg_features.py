"""
Unit tests for models/vgg_features.py (VGGFeatureExtractor).
MoodShift - Ahmed: Feature Extraction Module.
"""
import pytest
import torch
import torch.nn as nn

from models.vgg_features import VGGFeatureExtractor


@pytest.fixture(scope="module")
def default_extractor():
    """Initializes the CPU VGGFeatureExtractor (MaxPool) once for the module."""
    return VGGFeatureExtractor(use_avg_pool=False, device="cpu")


# =====================================================================
# 1. Initialization, Pooling, and Parameter Freezing Tests
# =====================================================================

def test_default_pooling_is_maxpool(default_extractor):
    """Verify that MaxPool is the default pooling mechanism (use_avg_pool=False)."""
    assert default_extractor.use_avg_pool is False
    has_maxpool = any(isinstance(m, nn.MaxPool2d) for m in default_extractor.features)
    has_avgpool = any(isinstance(m, nn.AvgPool2d) for m in default_extractor.features)
    assert has_maxpool, "Default extractor must contain nn.MaxPool2d layers"
    assert not has_avgpool, "Default extractor must NOT contain nn.AvgPool2d layers"


def test_optional_avgpool_replacement():
    """Verify that setting use_avg_pool=True replaces all MaxPool2d with AvgPool2d."""
    avg_extractor = VGGFeatureExtractor(use_avg_pool=True, device="cpu")
    has_maxpool = any(isinstance(m, nn.MaxPool2d) for m in avg_extractor.features)
    has_avgpool = any(isinstance(m, nn.AvgPool2d) for m in avg_extractor.features)
    assert not has_maxpool, "use_avg_pool=True must NOT retain any nn.MaxPool2d layers"
    assert has_avgpool, "use_avg_pool=True must contain nn.AvgPool2d layers"


def test_parameters_strictly_frozen(default_extractor):
    """Verify that 100% of the VGG-19 parameters have requires_grad=False."""
    params = list(default_extractor.parameters())
    assert len(params) > 0, "Model must have parameters"
    for param in params:
        assert not param.requires_grad, "All parameters must have requires_grad=False"


def test_permanent_eval_mode(default_extractor):
    """Verify that the model remains in eval mode and train() cannot toggle it."""
    assert not default_extractor.training, "Model should start in eval mode"
    default_extractor.train(True)
    assert not default_extractor.training, "train(True) must be overridden to stay in eval mode"


# =====================================================================
# 2. Output Dictionary Structure and Exact Keys
# =====================================================================

def test_exact_output_keys(default_extractor):
    """Verify that forward() returns a dictionary with the exact requested layer keys."""
    x = torch.rand(1, 3, 256, 256)
    out = default_extractor(x)

    expected_keys = {"conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv4_2", "conv5_1"}
    assert set(out.keys()) == expected_keys, f"Expected keys {expected_keys}, got {set(out.keys())}"


# =====================================================================
# 3. Feature Map Dimensions (256x256 and 384x384)
# =====================================================================

def test_feature_dimensions_256(default_extractor):
    """Verify channel counts and spatial dimensions for a 256x256 image."""
    x = torch.rand(1, 3, 256, 256)
    out = default_extractor(x)

    # Style: conv1_1 (after pool 0) -> [1, 64, 256, 256]
    assert out["conv1_1"].shape == (1, 64, 256, 256)

    # Style: conv2_1 (after pool 1) -> [1, 128, 128, 128]
    assert out["conv2_1"].shape == (1, 128, 128, 128)

    # Style: conv3_1 (after pool 2) -> [1, 256, 64, 64]
    assert out["conv3_1"].shape == (1, 256, 64, 64)

    # Style: conv4_1 (after pool 3) -> [1, 512, 32, 32]
    assert out["conv4_1"].shape == (1, 512, 32, 32)

    # Content: conv4_2 (after pool 3) -> [1, 512, 32, 32]
    assert out["conv4_2"].shape == (1, 512, 32, 32)

    # Style: conv5_1 (after pool 4) -> [1, 512, 16, 16]
    assert out["conv5_1"].shape == (1, 512, 16, 16)


def test_feature_dimensions_384(default_extractor):
    """Verify feature maps scale dynamically to 384x384 resolution."""
    x = torch.rand(1, 3, 384, 384)
    out = default_extractor(x)

    assert out["conv1_1"].shape == (1, 64, 384, 384)
    assert out["conv2_1"].shape == (1, 128, 192, 192)
    assert out["conv3_1"].shape == (1, 256, 96, 96)
    assert out["conv4_1"].shape == (1, 512, 48, 48)
    assert out["conv4_2"].shape == (1, 512, 48, 48)
    assert out["conv5_1"].shape == (1, 512, 24, 24)


# =====================================================================
# 4. Gradient Flow to Input Image (Style Engine Compatibility)
# =====================================================================

def test_gradient_propagates_to_input_image(default_extractor):
    """
    CRITICAL REQUIREMENT:
    Verify that backpropagation computes gradients for the input image being
    optimized, while VGG-19 parameters accumulate NO gradients.
    """
    # Create an input image with requires_grad=True (simulating the generated image)
    input_image = torch.rand(1, 3, 128, 128, requires_grad=True)

    # Forward pass
    features = default_extractor(input_image)

    # Compute a simulated NST loss
    content_loss = features["conv4_2"].sum()
    style_loss = features["conv1_1"].sum() + features["conv2_1"].sum()
    total_loss = content_loss + style_loss

    # Backward pass
    total_loss.backward()

    # 1. Gradient MUST reach the input image
    assert input_image.grad is not None, "Gradient failed to propagate to the input image"
    assert input_image.grad.shape == input_image.shape
    assert not torch.isnan(input_image.grad).any(), "Input image gradient contains NaN values"
    assert (input_image.grad != 0).any(), "Input image gradient must be non-zero"

    # 2. VGG-19 weights must NOT accumulate gradients
    for name, param in default_extractor.named_parameters():
        assert param.grad is None, f"Parameter '{name}' should not accumulate gradients!"


# =====================================================================
# 5. Input Validation Tests
# =====================================================================

def test_invalid_input_shape_raises(default_extractor):
    """Verify that invalid tensor dimensions raise a ValueError."""
    # 3D tensor missing batch dim
    with pytest.raises(ValueError, match="Input tensor must have shape"):
        default_extractor(torch.rand(3, 128, 128))

    # 4 channels instead of 3
    with pytest.raises(ValueError, match="Input tensor must have shape"):
        default_extractor(torch.rand(1, 4, 128, 128))

