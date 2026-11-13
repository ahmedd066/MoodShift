"""
Image Preprocessing and Utility Module for Neural Style Transfer (NST).
Ahmed: Data Pipeline and Feature Extraction.

This module provides utilities to:
1. Load images from file paths or PIL Images.
2. Convert images to RGB format.
3. Resize images to configurable resolutions (default 256x256, 384x384, etc.).
4. Convert images into PyTorch FloatTensors [1, 3, H, W] in the [0, 1] range.
5. Normalize [0, 1] tensors using ImageNet statistics for VGG-19 consumption.
6. Reverse-normalize tensors back to [0, 1] range.
7. Convert [0, 1] or normalized tensors back to displayable/saveable PIL Images.
8. Support CPU and accelerator devices seamlessly with robust error handling.

Architectural Contract:
- The style engine optimizes pixel values strictly in the [0, 1] range.
- VGG-19 feature extraction expects ImageNet-normalized tensors.
- Therefore, the raw [0, 1] tensor and the normalized tensor are maintained as separate objects.
"""
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union
import torch
import torchvision.transforms.functional as TF
from PIL import Image

# Standard ImageNet normalization statistics required for pretrained VGG-19
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Default resolution
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (256, 256)


def _resolve_target_size(
    image_size: Union[int, Tuple[int, int], Sequence[int]]
) -> Tuple[int, int]:
    """
    Validates and formats the requested image resolution into a (height, width) tuple.

    Args:
        image_size: Either an integer (for square size) or a (height, width) sequence.

    Returns:
        Tuple of (height, width) with positive integers.

    Raises:
        ValueError: If dimensions are non-positive or sequence length is invalid.
        TypeError: If image_size is not int or sequence of ints.
    """
    if isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError(f"Image dimension must be positive, got {image_size}")
        return (image_size, image_size)

    if isinstance(image_size, (tuple, list)):
        if len(image_size) != 2:
            raise ValueError(
                f"Expected image_size as (height, width) with 2 elements, got {len(image_size)}"
            )
        h, w = int(image_size[0]), int(image_size[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"Both height and width must be positive, got ({h}, {w})")
        return (h, w)

    raise TypeError(
        f"image_size must be an int or a (height, width) tuple/list, got {type(image_size).__name__}"
    )


def load_image(
    image_input: Union[str, Path, Image.Image],
    image_size: Union[int, Tuple[int, int]] = DEFAULT_IMAGE_SIZE,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """
    Loads an image from a file path or PIL Image, converts it to RGB, resizes it,
    and returns a 4D PyTorch FloatTensor [1, 3, H, W] with pixel values in [0.0, 1.0].

    Note: This returns the RAW [0, 1] tensor (unnormalized) suitable for initialization
    and optimization by downstream modules.

    Args:
        image_input: Path to an image file or an already opened PIL.Image.Image.
        image_size: Target resolution as (height, width) or integer size. Defaults to (256, 256).
        device: PyTorch device ('cpu', 'cuda', DirectML, etc.). If None, remains on default CPU.

    Returns:
        torch.Tensor of shape [1, 3, H, W] with values in [0.0, 1.0].

    Raises:
        FileNotFoundError: If the specified image path does not exist.
        TypeError: If image_input is neither a valid path nor PIL Image.
        ValueError: If the file cannot be opened as an image.
    """
    if isinstance(image_input, (str, Path)):
        file_path = Path(image_input)
        if not file_path.exists():
            raise FileNotFoundError(f"Image file does not exist: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Specified path is not a file: {file_path}")
        try:
            pil_image = Image.open(file_path)
            pil_image.load()  # Force load image data
        except Exception as e:
            raise ValueError(f"Failed to load image from '{file_path}': {e}") from e
    elif isinstance(image_input, Image.Image):
        pil_image = image_input
    else:
        raise TypeError(
            f"Expected file path (str, Path) or PIL.Image.Image, got {type(image_input).__name__}"
        )

    # 1. Guarantee RGB mode (handles RGBA, grayscale L, palette P, CMYK, etc.)
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # 2. Resize to requested dimensions (height, width) using high-quality BICUBIC resampling
    target_h, target_w = _resolve_target_size(image_size)
    # PIL resize takes (width, height)
    if pil_image.size != (target_w, target_h):
        pil_image = pil_image.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)

    # 3. Convert PIL Image to PyTorch FloatTensor in range [0.0, 1.0] with shape [3, H, W]
    tensor = TF.to_tensor(pil_image)

    # 4. Add batch dimension -> [1, 3, H, W]
    tensor = tensor.unsqueeze(0)

    # 5. Move to target device if specified
    if device is not None:
        tensor = tensor.to(device)

    return tensor


def preprocess_image(
    image_input: Union[str, Path, Image.Image],
    image_size: Union[int, Tuple[int, int]] = DEFAULT_IMAGE_SIZE,
    device: Optional[Union[str, torch.device]] = None,
    target_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Convenience wrapper for loading and preparing an image into a [1, 3, H, W]
    tensor with pixel values in [0.0, 1.0]. Supports target_size for contract compatibility.

    Args:
        image_input: Path to image or PIL.Image instance.
        image_size: Target (height, width) or int size. Defaults to 256x256.
        device: Target PyTorch device ('cpu', 'cuda', DirectML, etc.).
        target_size: Square target dimension (overrides image_size if provided).

    Returns:
        Raw [0.0, 1.0] image tensor of shape [1, 3, H, W].
    """
    effective_size = target_size if target_size is not None else image_size
    return load_image(image_input=image_input, image_size=effective_size, device=device)


def normalize_image(
    tensor: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """
    Applies standard ImageNet normalization to an image tensor with values in [0, 1].

    Formula: normalized = (tensor - mean) / std

    Architectural requirement:
    Returns a NEW normalized tensor without modifying the original [0, 1] tensor.
    Supports autograd tracking and tensors on CPU or accelerator devices, with
    shape [B, 3, H, W] or [3, H, W].

    Args:
        tensor: Input tensor with values in [0.0, 1.0].
        mean: Channel means (default ImageNet: [0.485, 0.456, 0.406]).
        std: Channel standard deviations (default ImageNet: [0.229, 0.224, 0.225]).

    Returns:
        Normalized torch.Tensor with the same shape, dtype, and device.

    Raises:
        TypeError: If tensor is not a torch.Tensor.
        ValueError: If tensor does not have 3 color channels.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Input must be a torch.Tensor, got {type(tensor).__name__}")

    if tensor.dim() not in (3, 4):
        raise ValueError(
            f"Input tensor must be 3D [3, H, W] or 4D [B, 3, H, W], got shape {list(tensor.shape)}"
        )

    channel_dim = 1 if tensor.dim() == 4 else 0
    if tensor.size(channel_dim) != 3:
        raise ValueError(
            f"Expected 3 color channels at dimension {channel_dim}, got {tensor.size(channel_dim)}"
        )

    # Construct mean and std tensors on the same device and dtype as input
    mean_tensor = torch.as_tensor(mean, dtype=tensor.dtype, device=tensor.device)
    std_tensor = torch.as_tensor(std, dtype=tensor.dtype, device=tensor.device)

    # Reshape for broadcasting: [1, 3, 1, 1] for 4D, [3, 1, 1] for 3D
    view_shape = [1, 3, 1, 1] if tensor.dim() == 4 else [3, 1, 1]
    mean_tensor = mean_tensor.view(*view_shape)
    std_tensor = std_tensor.view(*view_shape)

    return (tensor - mean_tensor) / std_tensor


def denormalize_image(
    tensor: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """
    Reverses ImageNet normalization and clamps the result back into the valid [0.0, 1.0] range.

    Formula: original = clamp((tensor * std) + mean, 0.0, 1.0)

    Args:
        tensor: Normalized input tensor of shape [B, 3, H, W] or [3, H, W].
        mean: Channel means used during normalization.
        std: Channel standard deviations used during normalization.

    Returns:
        Denormalized torch.Tensor with pixel values clamped to [0.0, 1.0].

    Raises:
        TypeError: If tensor is not a torch.Tensor.
        ValueError: If tensor does not have 3 channels.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Input must be a torch.Tensor, got {type(tensor).__name__}")

    if tensor.dim() not in (3, 4):
        raise ValueError(
            f"Input tensor must be 3D [3, H, W] or 4D [B, 3, H, W], got shape {list(tensor.shape)}"
        )

    channel_dim = 1 if tensor.dim() == 4 else 0
    if tensor.size(channel_dim) != 3:
        raise ValueError(
            f"Expected 3 color channels at dimension {channel_dim}, got {tensor.size(channel_dim)}"
        )

    mean_tensor = torch.as_tensor(mean, dtype=tensor.dtype, device=tensor.device)
    std_tensor = torch.as_tensor(std, dtype=tensor.dtype, device=tensor.device)

    view_shape = [1, 3, 1, 1] if tensor.dim() == 4 else [3, 1, 1]
    mean_tensor = mean_tensor.view(*view_shape)
    std_tensor = std_tensor.view(*view_shape)

    denorm = (tensor * std_tensor) + mean_tensor
    return torch.clamp(denorm, 0.0, 1.0)


def tensor_to_pil(
    tensor: torch.Tensor,
    is_normalized: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Image.Image:
    """
    Converts a PyTorch image tensor back into a displayable PIL.Image.Image (RGB).

    Supports CPU and accelerator tensors by detaching and transferring to CPU memory.

    Args:
        tensor: Image tensor of shape [1, 3, H, W] or [3, H, W].
        is_normalized: If True, reverses ImageNet normalization before conversion.
                       If False, assumes tensor is already in the [0.0, 1.0] range.
        mean: Channel means for denormalization if is_normalized is True.
        std: Channel standard deviations for denormalization if is_normalized is True.

    Returns:
        PIL.Image.Image in RGB mode with standard [0, 255] uint8 pixels.

    Raises:
        TypeError: If tensor is not a torch.Tensor.
        ValueError: If tensor shape is not [1, 3, H, W] or [3, H, W].
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}")

    # Detach from autograd computation graph, clone, and transfer to CPU
    img_t = tensor.detach().cpu().clone()

    # Validate shape and strip batch dimension
    if img_t.dim() == 4:
        if img_t.size(0) != 1:
            raise ValueError(
                f"tensor_to_pil expects a single image [1, 3, H, W], got batch size {img_t.size(0)}"
            )
        img_t = img_t.squeeze(0)  # Shape becomes [3, H, W]
    elif img_t.dim() != 3:
        raise ValueError(
            f"Expected tensor with shape [1, 3, H, W] or [3, H, W], got shape {list(tensor.shape)}"
        )

    if img_t.size(0) != 3:
        raise ValueError(f"Expected 3 channels for RGB conversion, got {img_t.size(0)}")

    # Denormalize if required
    if is_normalized:
        img_t = denormalize_image(img_t, mean=mean, std=std)
    else:
        # Clamp to safeguard against numerical overflows
        img_t = torch.clamp(img_t, 0.0, 1.0)

    # Convert FloatTensor [3, H, W] in [0, 1] to PIL Image (RGB, uint8 [0, 255])
    return TF.to_pil_image(img_t, mode="RGB")


# Contract alias: reverses ImageNet normalization before PIL conversion
def deprocess_tensor(tensor: torch.Tensor) -> Image.Image:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}")
    img_t = tensor.detach().cpu().clone()
    if img_t.dim() == 4:
        if img_t.size(0) != 1:
            raise ValueError(f"deprocess_tensor expects batch size 1, got {img_t.size(0)}")
        img_t = img_t.squeeze(0)
    elif img_t.dim() != 3:
        raise ValueError(f"Expected [1, 3, H, W] or [3, H, W], got {list(tensor.shape)}")
    if img_t.size(0) != 3:
        raise ValueError(f"Expected 3 channels, got {img_t.size(0)}")
    mean = torch.as_tensor(IMAGENET_MEAN, dtype=img_t.dtype, device=img_t.device).view(3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD, dtype=img_t.dtype, device=img_t.device).view(3, 1, 1)
    denorm = torch.clamp(img_t * std + mean, 0.0, 1.0)
    return TF.to_pil_image(denorm, mode="RGB")


def save_image(
    tensor: torch.Tensor,
    output_path: Union[str, Path],
    is_normalized: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Path:
    """
    Saves an image tensor directly to a file on disk.

    Args:
        tensor: Image tensor of shape [1, 3, H, W] or [3, H, W].
        output_path: Destination path for the image file (e.g. 'output/result.jpg').
        is_normalized: Set to True if tensor is ImageNet-normalized.
        mean: Channel means for denormalization if is_normalized is True.
        std: Channel standard deviations for denormalization if is_normalized is True.

    Returns:
        Path of the saved image file.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_img = tensor_to_pil(tensor, is_normalized=is_normalized, mean=mean, std=std)
    pil_img.save(dest)
    return dest
