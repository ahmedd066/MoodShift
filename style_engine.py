"""Neural style-transfer losses and image-pixel optimization for MoodShift."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from utils.device_utils import get_default_device

STYLE_LAYERS: Tuple[str, ...] = (
    "conv1_1",
    "conv2_1",
    "conv3_1",
    "conv4_1",
    "conv5_1",
)
STYLE_LAYER_WEIGHTS = {layer: 1.0 / len(STYLE_LAYERS) for layer in STYLE_LAYERS}

_EXTRACTOR_CACHE = {}
_EXTRACTOR_CACHE_LOCK = threading.Lock()


def _validate_feature_tensor(feature_tensor: torch.Tensor, name: str) -> None:
    if not isinstance(feature_tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if feature_tensor.ndim != 4 or feature_tensor.shape[0] != 1:
        raise ValueError(f"{name} must have shape (1, C, H, W)")
    if any(dimension <= 0 for dimension in feature_tensor.shape[1:]):
        raise ValueError(f"{name} must have non-empty channel and spatial dimensions")
    if not feature_tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype")


def _feature(features: Mapping[str, torch.Tensor], layer: str, argument: str) -> torch.Tensor:
    if not isinstance(features, Mapping):
        raise TypeError(f"{argument} must be a mapping of feature layer names to tensors")
    if layer not in features:
        raise ValueError(f"{argument} is missing the required '{layer}' feature")
    result = features[layer]
    _validate_feature_tensor(result, f"{argument}['{layer}']")
    return result


def _check_compatible_tensors(first: torch.Tensor, second: torch.Tensor, description: str) -> None:
    if first.shape != second.shape:
        raise ValueError(f"{description} must have matching shapes, got {first.shape} and {second.shape}")
    if first.device != second.device:
        raise ValueError(f"{description} must be on the same device")
    if first.dtype != second.dtype:
        raise ValueError(f"{description} must have the same dtype")


def compute_gram_matrix(feature_tensor: torch.Tensor) -> torch.Tensor:
    """Return the normalized channel Gram matrix while preserving autograd."""
    _validate_feature_tensor(feature_tensor, "feature_tensor")
    _, channels, height, width = feature_tensor.shape
    flattened = feature_tensor.reshape(channels, height * width)
    return flattened @ flattened.transpose(0, 1) / (channels * height * width)


def compute_content_loss(
    generated_features: dict,
    content_features: dict,
) -> torch.Tensor:
    """Mean-squared feature error at VGG-19's conv4_2 content layer."""
    generated = _feature(generated_features, "conv4_2", "generated_features")
    target = _feature(content_features, "conv4_2", "content_features")
    _check_compatible_tensors(generated, target, "Content feature maps")
    return F.mse_loss(generated, target)


def _target_style_grams(style_features: Mapping[str, torch.Tensor]) -> dict:
    return {
        layer: compute_gram_matrix(_feature(style_features, layer, "mood_features"))
        for layer in STYLE_LAYERS
    }


def _style_loss_from_grams(
    generated_features: Mapping[str, torch.Tensor],
    target_grams: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    weighted_losses = []
    for layer in STYLE_LAYERS:
        generated = _feature(generated_features, layer, "generated_features")
        target_gram = target_grams[layer]
        generated_gram = compute_gram_matrix(generated)
        _check_compatible_tensors(generated_gram, target_gram, f"'{layer}' Gram matrices")
        weighted_losses.append(STYLE_LAYER_WEIGHTS[layer] * F.mse_loss(generated_gram, target_gram))
    return torch.stack(weighted_losses).sum()


def compute_style_loss(
    generated_features: dict,
    mood_features: dict,
) -> torch.Tensor:
    """Compare equally weighted, normalized Gram matrices across five style layers."""
    return _style_loss_from_grams(generated_features, _target_style_grams(mood_features))


def compute_tv_loss(image: torch.Tensor) -> torch.Tensor:
    """Sum squared horizontal and vertical neighbors (sum reduction)."""
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a torch.Tensor")
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
        raise ValueError("image must have shape (1, 3, H, W)")
    if image.shape[2] <= 0 or image.shape[3] <= 0:
        raise ValueError("image must have non-empty spatial dimensions")
    if not image.is_floating_point():
        raise TypeError("image must have a floating-point dtype")

    horizontal = image[:, :, :, 1:] - image[:, :, :, :-1]
    vertical = image[:, :, 1:, :] - image[:, :, :-1, :]
    return horizontal.square().sum() + vertical.square().sum()


def _validate_loss_weight(weight: float, name: str) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"{name} must be a real number")
    weight = float(weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return weight


def compute_total_loss(
    content_loss: torch.Tensor,
    style_loss: torch.Tensor,
    tv_loss: torch.Tensor,
    content_weight: float,
    style_weight: float,
    tv_weight: float,
) -> torch.Tensor:
    """Combine content, style, and total-variation scalar losses."""
    losses = (content_loss, style_loss, tv_loss)
    if any(not isinstance(loss, torch.Tensor) for loss in losses):
        raise TypeError("content_loss, style_loss, and tv_loss must be tensors")
    if any(loss.ndim != 0 for loss in losses):
        raise ValueError("content_loss, style_loss, and tv_loss must be scalar tensors")
    if len({loss.device for loss in losses}) != 1:
        raise ValueError("All loss tensors must be on the same device")
    if len({loss.dtype for loss in losses}) != 1:
        raise ValueError("All loss tensors must have the same dtype")

    alpha = _validate_loss_weight(content_weight, "content_weight")
    beta = _validate_loss_weight(style_weight, "style_weight")
    gamma = _validate_loss_weight(tv_weight, "tv_weight")
    return alpha * content_loss + beta * style_loss + gamma * tv_loss


def _get_cached_extractor(device: torch.device) -> torch.nn.Module:
    key = str(device)
    with _EXTRACTOR_CACHE_LOCK:
        extractor = _EXTRACTOR_CACHE.get(key)
        if extractor is None:
            try:
                from models.vgg_features import VGGFeatureExtractor
            except ImportError as error:
                raise RuntimeError(
                    "MoodShift's VGG feature extractor dependencies are unavailable. "
                    "Install the project requirements before running style transfer."
                ) from error
            extractor = VGGFeatureExtractor(device=device)
            _EXTRACTOR_CACHE[key] = extractor

    extractor.eval()
    for parameter in extractor.parameters():
        parameter.requires_grad_(False)
    return extractor


def _validate_pil_image(image: Image.Image, name: str) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise TypeError(f"{name} must be a PIL.Image.Image")
    try:
        image.load()
        if image.width <= 0 or image.height <= 0:
            raise ValueError(f"{name} must have non-zero dimensions")
        return image.convert("RGB")
    except (OSError, ValueError) as error:
        raise ValueError(f"{name} is not a readable image: {error}") from error


def run_mood_transfer(
    content_img: Image.Image,
    mood_img: Image.Image,
    style_weight: float = 1e5,
    content_weight: float = 1.0,
    tv_weight: float = 1e-4,
    iterations: int = 300,
    image_size: int = 512,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> Tuple[Image.Image, list[float]]:
    """Optimize RGB pixels to preserve content while matching a mood image's style."""
    style_weight = _validate_loss_weight(style_weight, "style_weight")
    content_weight = _validate_loss_weight(content_weight, "content_weight")
    tv_weight = _validate_loss_weight(tv_weight, "tv_weight")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 16:
        raise ValueError("image_size must be an integer of at least 16 pixels")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")

    content_img = _validate_pil_image(content_img, "content_img")
    mood_img = _validate_pil_image(mood_img, "mood_img")
    device = get_default_device()

    try:
        from utils.image_utils import preprocess_image, tensor_to_pil
    except ImportError as error:
        raise RuntimeError(
            "MoodShift's image preprocessing dependencies are unavailable. "
            "Install the project requirements before running style transfer."
        ) from error

    content_tensor = preprocess_image(content_img, image_size=image_size, device=device)
    mood_tensor = preprocess_image(mood_img, image_size=image_size, device=device)
    if content_tensor.shape != mood_tensor.shape:
        raise ValueError("Preprocessed content and mood images must have matching dimensions")

    try:
        extractor = _get_cached_extractor(device)
        extractor.eval()
        for parameter in extractor.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            content_features = {
                "conv4_2": extractor(content_tensor)["conv4_2"]
            }
            mood_features = extractor(mood_tensor)
            mood_grams = _target_style_grams(mood_features)
            del mood_features
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            "Insufficient GPU memory for feature extraction. Retry with a smaller image_size."
        ) from error
    except MemoryError as error:
        raise RuntimeError(
            "Insufficient system memory for feature extraction. Retry with a smaller image_size."
        ) from error

    generated_image = content_tensor.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([generated_image], lr=0.02)
    loss_history: list[float] = []
    lower_bound = torch.zeros((1, 3, 1, 1), device=device, dtype=generated_image.dtype)
    upper_bound = torch.ones_like(lower_bound)

    try:
        for iteration in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            generated_features = extractor(generated_image)
            content_loss = compute_content_loss(generated_features, content_features)
            style_loss = _style_loss_from_grams(generated_features, mood_grams)
            tv_loss = compute_tv_loss(generated_image)
            total_loss = compute_total_loss(
                content_loss,
                style_loss,
                tv_loss,
                content_weight,
                style_weight,
                tv_weight,
            )
            if not torch.isfinite(total_loss).item():
                raise FloatingPointError(
                    f"Non-finite total loss encountered at iteration {iteration + 1}"
                )

            total_loss.backward()
            optimizer.step()
            with torch.no_grad():
                generated_image.clamp_(min=lower_bound, max=upper_bound)

            loss_value = float(total_loss.detach().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError(
                    f"Non-finite total loss encountered at iteration {iteration + 1}"
                )
            loss_history.append(loss_value)
            if progress_callback is not None:
                progress_callback(iteration + 1, iterations, loss_value)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            "Insufficient GPU memory for this transfer. Retry with a smaller image_size."
        ) from error
    except MemoryError as error:
        raise RuntimeError(
            "Insufficient system memory for this transfer. Retry with a smaller image_size."
        ) from error

    output_image = tensor_to_pil(generated_image)
    if output_image.mode != "RGB":
        output_image = output_image.convert("RGB")
    return output_image, loss_history
