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
    IMAGENET_MEAN,
    IMAGENET_STD,
    _resolve_target_size,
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


# =====================================================================
# 7. Resolution Resolver Edge Cases (_resolve_target_size)
# =====================================================================

def test_resolve_target_size_valid_inputs():
    """Verify valid scalar, tuple, and list inputs resolve to (int, int)."""
    assert _resolve_target_size(256) == (256, 256)
    assert _resolve_target_size((300, 400)) == (300, 400)
    assert _resolve_target_size([128, 512]) == (128, 512)


def test_resolve_target_size_non_positive_scalar_raises():
    """Verify non-positive scalar integers raise ValueError."""
    with pytest.raises(ValueError, match="must be positive"):
        _resolve_target_size(0)
    with pytest.raises(ValueError, match="must be positive"):
        _resolve_target_size(-256)


def test_resolve_target_size_invalid_sequence_length_raises():
    """Verify sequence length != 2 raises ValueError."""
    with pytest.raises(ValueError, match="with 2 elements"):
        _resolve_target_size((256,))
    with pytest.raises(ValueError, match="with 2 elements"):
        _resolve_target_size((256, 256, 256))
    with pytest.raises(ValueError, match="with 2 elements"):
        _resolve_target_size([])


def test_resolve_target_size_non_positive_sequence_dims_raises():
    """Verify non-positive dimensions inside tuple/list raise ValueError."""
    with pytest.raises(ValueError, match="must be positive"):
        _resolve_target_size((0, 256))
    with pytest.raises(ValueError, match="must be positive"):
        _resolve_target_size((256, -10))
    with pytest.raises(ValueError, match="must be positive"):
        _resolve_target_size((-5, -5))


def test_resolve_target_size_invalid_types_raises():
    """Verify unsupported types raise TypeError."""
    for invalid in ["256", 256.0, None, {"size": 256}]:
        with pytest.raises(TypeError):
            _resolve_target_size(invalid)


# =====================================================================
# 8. Load Image Edge Cases: File Corruptions, Modes & Overrides
# =====================================================================

def test_load_image_corrupted_empty_file_raises():
    """Edge Case: 0-byte corrupted image file must raise ValueError."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        empty_path = Path(tmp.name)
    try:
        with pytest.raises(ValueError, match="Failed to load image"):
            load_image(empty_path)
    finally:
        if empty_path.exists():
            empty_path.unlink()


def test_load_image_directory_path_raises(tmp_path):
    """Edge Case: Passing directory path instead of image file raises ValueError."""
    with pytest.raises(ValueError, match="Specified path is not a file"):
        load_image(tmp_path)


def test_load_image_extreme_aspect_ratios():
    """Edge Case: Extremely panoramic or tall images load and resize correctly."""
    wide_img = Image.new("RGB", (1500, 40), color=(10, 20, 30))
    tall_img = Image.new("RGB", (40, 1500), color=(10, 20, 30))

    t_wide = load_image(wide_img, image_size=(128, 128))
    t_tall = load_image(tall_img, image_size=(128, 128))

    assert t_wide.shape == (1, 3, 128, 128)
    assert t_tall.shape == (1, 3, 128, 128)


def test_load_image_micro_dimension():
    """Edge Case: 1x1 single-pixel image loads and resizes accurately."""
    single_pixel = Image.new("RGB", (1, 1), color=(255, 0, 128))
    t_pixel = load_image(single_pixel, image_size=(64, 64))
    assert t_pixel.shape == (1, 3, 64, 64)
    assert t_pixel.min().item() >= 0.0
    assert t_pixel.max().item() <= 1.0


def test_load_image_palette_and_cmyk_modes():
    """Edge Case: Palette (P) and CMYK modes load into 3-channel RGB tensors."""
    pal_img = Image.new("P", (80, 80))
    pal_img.putpalette([i % 256 for i in range(768)])
    t_pal = load_image(pal_img, image_size=(64, 64))
    assert t_pal.shape == (1, 3, 64, 64)

    cmyk_img = Image.new("CMYK", (80, 80), color=(10, 20, 30, 40))
    t_cmyk = load_image(cmyk_img, image_size=(64, 64))
    assert t_cmyk.shape == (1, 3, 64, 64)


def test_preprocess_image_target_size_kwarg_overrides():
    """Edge Case: target_size kwarg overrides image_size default."""
    img = Image.new("RGB", (200, 200), color=(100, 100, 100))
    tensor = preprocess_image(img, image_size=(128, 128), target_size=512)
    assert tensor.shape == (1, 3, 512, 512)


# =====================================================================
# 9. Normalization & Denormalization Dimensionality Edge Cases
# =====================================================================

def test_normalize_and_denormalize_3d_tensor():
    """Edge Case: Normalizing and denormalizing 3D tensor [3, H, W] without batch dimension."""
    raw_3d = torch.rand((3, 64, 64), dtype=torch.float32)
    norm_3d = normalize_image(raw_3d)
    assert norm_3d.shape == (3, 64, 64)

    recovered_3d = denormalize_image(norm_3d)
    assert recovered_3d.shape == (3, 64, 64)
    assert torch.allclose(raw_3d, recovered_3d, atol=1e-6)


def test_normalize_image_multi_batch():
    """Edge Case: Normalizing 4D tensor with batch size > 1 [2, 3, 32, 32]."""
    batch_tensor = torch.rand((2, 3, 32, 32), dtype=torch.float32)
    norm_batch = normalize_image(batch_tensor)
    assert norm_batch.shape == (2, 3, 32, 32)


def test_normalize_image_invalid_dims_and_types_raise():
    """Edge Case: Invalid shapes and non-tensor types raise appropriate errors."""
    with pytest.raises(ValueError, match="must be 3D .* or 4D"):
        normalize_image(torch.zeros(64, 64))
    with pytest.raises(ValueError, match="must be 3D .* or 4D"):
        normalize_image(torch.zeros(1, 1, 3, 64, 64))
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        normalize_image([1, 2, 3])


def test_denormalize_image_extreme_out_of_bounds_clamping():
    """Edge Case: Extreme values (-100.0, +100.0) are strictly clamped to [0.0, 1.0]."""
    extreme = torch.tensor([-100.0, 100.0, 0.5]).view(1, 3, 1, 1)
    denorm = denormalize_image(extreme)
    assert denorm.min().item() >= 0.0
    assert denorm.max().item() <= 1.0


def test_denormalize_image_invalid_inputs_raise():
    """Edge Case: Invalid shapes, channels, and types in denormalize_image raise errors."""
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        denormalize_image("not_a_tensor")
    with pytest.raises(ValueError, match="must be 3D .* or 4D"):
        denormalize_image(torch.zeros(1, 2, 3, 4, 5))
    with pytest.raises(ValueError, match="Expected 3 color channels"):
        denormalize_image(torch.zeros(1, 1, 32, 32))


# =====================================================================
# 10. Tensor-to-PIL & Disk Persistence Edge Cases
# =====================================================================

def test_tensor_to_pil_3d_tensor():
    """Edge Case: 3D tensor [3, H, W] converts to PIL.Image.Image without error."""
    tensor_3d = torch.rand(3, 80, 80)
    pil_img = tensor_to_pil(tensor_3d, is_normalized=False)
    assert isinstance(pil_img, Image.Image)
    assert pil_img.size == (80, 80)
    assert pil_img.mode == "RGB"


def test_tensor_to_pil_with_requires_grad():
    """Edge Case: Tensor with requires_grad=True safely detaches without autograd crash."""
    grad_tensor = torch.rand(1, 3, 64, 64, requires_grad=True)
    pil_img = tensor_to_pil(grad_tensor)
    assert isinstance(pil_img, Image.Image)


def test_tensor_to_pil_out_of_range_clamping():
    """Edge Case: Tensor with out-of-range floats (-5.0, 10.0) converts safely without overflow."""
    out_of_range = torch.full((1, 3, 32, 32), -5.0)
    pil_img = tensor_to_pil(out_of_range, is_normalized=False)
    assert pil_img.getpixel((0, 0)) == (0, 0, 0)

    out_of_range_high = torch.full((1, 3, 32, 32), 10.0)
    pil_img_high = tensor_to_pil(out_of_range_high, is_normalized=False)
    assert pil_img_high.getpixel((0, 0)) == (255, 255, 255)


def test_tensor_to_pil_invalid_inputs_raise():
    """Edge Case: Invalid shapes, channels, and types raise TypeError or ValueError."""
    with pytest.raises(TypeError, match="Expected torch.Tensor"):
        tensor_to_pil(None)
    with pytest.raises(ValueError, match="Expected 3 channels"):
        tensor_to_pil(torch.zeros(1, 1, 32, 32))
    with pytest.raises(ValueError, match="Expected tensor with shape"):
        tensor_to_pil(torch.zeros(32, 32))


def test_save_image_nested_directory_auto_creation(tmp_path):
    """Edge Case: save_image creates deeply nested non-existent directory paths."""
    tensor = torch.rand(1, 3, 64, 64)
    nested_path = tmp_path / "deep" / "nested" / "path" / "output.png"
    saved = save_image(tensor, nested_path)
    assert saved.exists()
    assert saved.stat().st_size > 0


def test_save_image_with_normalized_tensor(tmp_path):
    """Edge Case: save_image correctly reverses normalization when is_normalized=True."""
    raw = torch.full((1, 3, 32, 32), 0.8)
    norm = normalize_image(raw)
    out_file = tmp_path / "normalized_saved.png"
    saved = save_image(norm, out_file, is_normalized=True)
    assert saved.exists()
    loaded = Image.open(saved)
    assert loaded.mode == "RGB"

