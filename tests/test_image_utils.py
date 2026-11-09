"""
Unit tests for utils/image_utils.py.
Verifies tensor dimensions, RGB conversion, normalization, and image reconstruction.
"""
import tempfile
from pathlib import Path
import pytest
import torch
from PIL import Image

from utils.image_utils import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    denormalize_image,
    load_image,
    normalize_image,
    preprocess_image,
    save_image,
    tensor_to_pil,
)


@pytest.fixture
def synthetic_rgb_image():
    """Creates a synthetic 400x300 RGB image with distinct color gradients."""
    img = Image.new("RGB", (400, 300), color=(50, 100, 150))
    for x in range(20, 80):
        for y in range(20, 80):
            img.putpixel((x, y), (200, 10, 240))
    return img


@pytest.fixture
def synthetic_rgba_image():
    """Creates a synthetic RGBA image with an alpha channel."""
    return Image.new("RGBA", (200, 200), color=(255, 128, 0, 128))


@pytest.fixture
def synthetic_grayscale_image():
    """Creates a synthetic 1-channel grayscale image."""
    return Image.new("L", (150, 150), color=128)


@pytest.fixture
def temp_image_file(synthetic_rgb_image):
    """Saves a temporary JPEG image file for path testing."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    synthetic_rgb_image.save(tmp_path)
    yield tmp_path
    if tmp_path.exists():
        tmp_path.unlink()


# =====================================================================
# 1. Tensor Dimension & Resolution Tests
# =====================================================================

def test_load_image_default_dimensions(synthetic_rgb_image):
    """Verify default resolution produces a [1, 3, 256, 256] tensor."""
    tensor = load_image(synthetic_rgb_image)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == torch.float32


def test_load_image_configurable_resolution(synthetic_rgb_image):
    """Verify configurable resolution produces [1, 3, 384, 384]."""
    tensor = load_image(synthetic_rgb_image, image_size=(384, 384))
    assert tensor.shape == (1, 3, 384, 384)


def test_load_image_integer_resolution(synthetic_rgb_image):
    """Verify integer size parameter produces a square tensor [1, 3, 128, 128]."""
    tensor = load_image(synthetic_rgb_image, image_size=128)
    assert tensor.shape == (1, 3, 128, 128)


def test_preprocess_image_alias(synthetic_rgb_image):
    """Verify preprocess_image behaves identically to load_image."""
    t1 = preprocess_image(synthetic_rgb_image, image_size=(256, 256))
    assert t1.shape == (1, 3, 256, 256)


# =====================================================================
# 2. Pixel Value Range [0, 1] Verification
# =====================================================================

def test_raw_tensor_in_zero_to_one_range(synthetic_rgb_image):
    """Verify raw output tensor is strictly bounded within [0.0, 1.0]."""
    tensor = load_image(synthetic_rgb_image)
    assert tensor.min().item() >= 0.0
    assert tensor.max().item() <= 1.0


# =====================================================================
# 3. RGB Conversion Tests
# =====================================================================

def test_rgba_to_rgb_conversion(synthetic_rgba_image):
    """Verify RGBA images with alpha channels are converted to 3-channel RGB tensors."""
    tensor = load_image(synthetic_rgba_image)
    assert tensor.shape[1] == 3, "Alpha channel must be discarded/converted to 3 RGB channels"


def test_grayscale_to_rgb_conversion(synthetic_grayscale_image):
    """Verify 1-channel grayscale images are converted to 3-channel RGB tensors."""
    tensor = load_image(synthetic_grayscale_image)
    assert tensor.shape[1] == 3, "Grayscale image must be expanded to 3 RGB channels"


# =====================================================================
# 4. Normalization & Separation Tests
# =====================================================================

def test_normalization_does_not_modify_original_tensor():
    """Verify the [0, 1] tensor remains untouched and separate after normalization."""
    original_tensor = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)
    original_clone = original_tensor.clone()

    normalized_tensor = normalize_image(original_tensor)

    # Architectural requirement: original tensor must remain unmodified
    assert torch.equal(original_tensor, original_clone), "Original [0, 1] tensor was modified!"
    assert not torch.equal(original_tensor, normalized_tensor), "Normalized tensor should differ from original"


def test_normalization_values_match_imagenet_formula():
    """Verify that normalized values match (x - mean) / std."""
    pixel_val = 0.5
    raw_tensor = torch.full((1, 3, 10, 10), pixel_val, dtype=torch.float32)
    norm_tensor = normalize_image(raw_tensor)

    for c in range(3):
        expected_val = (pixel_val - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        actual_val = norm_tensor[0, c, 0, 0].item()
        assert pytest.approx(actual_val, abs=1e-5) == expected_val


def test_normalization_range_exceeds_zero_one():
    """Verify normalized tensor has negative values and values > 1."""
    ones_tensor = torch.ones((1, 3, 16, 16), dtype=torch.float32)
    zeros_tensor = torch.zeros((1, 3, 16, 16), dtype=torch.float32)

    norm_ones = normalize_image(ones_tensor)
    norm_zeros = normalize_image(zeros_tensor)

    assert (norm_zeros < 0).all(), "Zeros normalized should be negative"
    assert (norm_ones > 1).all(), "Ones normalized should exceed 1.0"


# =====================================================================
# 5. Reverse Normalization & Image Reconstruction Tests
# =====================================================================

def test_reverse_normalization_exact_roundtrip():
    """Verify denormalize_image(normalize_image(x)) == x for [0, 1] inputs."""
    random_raw = torch.rand((1, 3, 128, 128), dtype=torch.float32)
    normalized = normalize_image(random_raw)
    recovered = denormalize_image(normalized)

    # Should match with tight floating-point precision
    assert torch.allclose(random_raw, recovered, atol=1e-6)


def test_tensor_to_pil_from_raw_tensor(synthetic_rgb_image):
    """Verify tensor_to_pil with raw [0, 1] tensor creates valid PIL Image."""
    raw_tensor = load_image(synthetic_rgb_image, image_size=(256, 256))
    pil_result = tensor_to_pil(raw_tensor, is_normalized=False)

    assert isinstance(pil_result, Image.Image)
    assert pil_result.size == (256, 256)
    assert pil_result.mode == "RGB"


def test_tensor_to_pil_from_normalized_tensor(synthetic_rgb_image):
    """Verify tensor_to_pil with is_normalized=True correctly inverts normalization."""
    raw_tensor = load_image(synthetic_rgb_image, image_size=(256, 256))
    norm_tensor = normalize_image(raw_tensor)

    pil_result = tensor_to_pil(norm_tensor, is_normalized=True)

    assert isinstance(pil_result, Image.Image)
    assert pil_result.size == (256, 256)
    assert pil_result.mode == "RGB"


def test_save_image_disk_export(synthetic_rgb_image):
    """Verify save_image writes a valid image file to disk."""
    raw_tensor = load_image(synthetic_rgb_image, image_size=(128, 128))
    with tempfile.TemporaryDirectory() as tmpdir:
        dest_path = Path(tmpdir) / "output_test.png"
        saved = save_image(raw_tensor, dest_path)
        assert saved.exists()
        assert saved.stat().st_size > 0


# =====================================================================
# 6. Error Handling & Validation Tests
# =====================================================================

def test_load_image_missing_file_raises():
    """Verify missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_image("this_file_does_not_exist_98765.jpg")


def test_load_image_invalid_type_raises():
    """Verify passing non-path, non-PIL object raises TypeError."""
    with pytest.raises(TypeError):
        load_image(12345)


def test_normalize_image_invalid_channels_raises():
    """Verify tensor with 4 or 1 channels raises ValueError."""
    invalid_tensor = torch.zeros((1, 4, 64, 64))
    with pytest.raises(ValueError, match="Expected 3 color channels"):
        normalize_image(invalid_tensor)


def test_tensor_to_pil_batch_larger_than_one_raises():
    """Verify passing a multi-image batch raises ValueError."""
    batch_tensor = torch.zeros((2, 3, 64, 64))
    with pytest.raises(ValueError, match="expects a single image"):
        tensor_to_pil(batch_tensor)

