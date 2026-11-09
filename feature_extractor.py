"""
Feature Extraction Module for MoodShift Neural Style Transfer.
Member 1 Contract: Ahmed (feature_extractor.py)

Global Rules & Architecture Compliance:
1. Inter-module Image Standard: Accepts and returns standard PIL.Image.Image (RGB mode).
2. Framework & Device: Automatically detects hardware:
     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
3. File Structure: Single root-level module feature_extractor.py.

Contract Functions:
- preprocess_image(pil_image: Image.Image, target_size: int = 512) -> torch.Tensor
- deprocess_tensor(tensor: torch.Tensor) -> Image.Image
- get_vgg_extractor() -> nn.Module
"""
from typing import Dict
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import VGG19_Weights, vgg19

# Global Rule 2: Hardware detection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Post-ReLU layer index mapping in torchvision VGG-19 features:
# conv1_1: Conv 0, ReLU 1
# conv2_1: Conv 5, ReLU 6
# conv3_1: Conv 10, ReLU 11
# conv4_1: Conv 19, ReLU 20
# conv4_2: Conv 21, ReLU 22
# conv5_1: Conv 28, ReLU 29
LAYER_INDEX_MAP: Dict[int, str] = {
    1: "conv1_1",
    6: "conv2_1",
    11: "conv3_1",
    20: "conv4_1",
    22: "conv4_2",
    29: "conv5_1",
}


def preprocess_image(pil_image: Image.Image, target_size: int = 512) -> torch.Tensor:
    """
    Member 1 Function 1: Image-to-tensor preprocessing.

    Resizes the RGB PIL.Image to (target_size, target_size), converts it to a
    normalized PyTorch tensor of shape (1, 3, H, W) using ImageNet mean
    [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225], and moves it to device.

    Args:
        pil_image: Standard PIL.Image.Image input.
        target_size: Square target dimension (default 512).

    Returns:
        Normalized torch.Tensor with shape (1, 3, target_size, target_size) on device.
    """
    if not isinstance(pil_image, Image.Image):
        raise TypeError(f"pil_image must be a PIL.Image.Image, got {type(pil_image).__name__}")

    # Ensure 3-channel RGB mode
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Resize using high-quality BICUBIC resampling
    if pil_image.size != (target_size, target_size):
        pil_image = pil_image.resize((target_size, target_size), resample=Image.Resampling.BICUBIC)

    # Convert to FloatTensor in [0.0, 1.0] with shape (3, H, W)
    tensor = TF.to_tensor(pil_image)

    # Apply ImageNet normalization: (x - mean) / std
    tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

    # Add batch dimension: (1, 3, H, W) and transfer to device
    return tensor.unsqueeze(0).to(device)


def deprocess_tensor(tensor: torch.Tensor) -> Image.Image:
    """
    Member 1 Function 2: Tensor-to-image postprocessing.

    Detaches the tensor from the computation graph, moves it to CPU, reverses
    ImageNet normalization, clamps pixel values between 0.0 and 1.0, and returns
    a standard PIL.Image.Image in RGB mode.

    Args:
        tensor: Image tensor of shape (1, 3, H, W) or (3, H, W).

    Returns:
        PIL.Image.Image in RGB mode.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"tensor must be a torch.Tensor, got {type(tensor).__name__}")

    # Detach from autograd and transfer to CPU
    img_t = tensor.detach().cpu().clone()

    # Squeeze batch dimension if present
    if img_t.ndim == 4:
        if img_t.shape[0] != 1:
            raise ValueError(f"deprocess_tensor expects batch size 1, got {img_t.shape[0]}")
        img_t = img_t.squeeze(0)
    elif img_t.ndim != 3:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {list(img_t.shape)}")

    if img_t.shape[0] != 3:
        raise ValueError(f"Expected 3 color channels, got {img_t.shape[0]}")

    # Reverse ImageNet normalization: original = tensor * std + mean
    mean = torch.tensor(IMAGENET_MEAN, dtype=img_t.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img_t.dtype).view(3, 1, 1)
    denorm = img_t * std + mean

    # Clamp pixel values strictly between 0.0 and 1.0
    denorm = torch.clamp(denorm, 0.0, 1.0)

    # Convert to PIL Image (RGB uint8 [0, 255])
    return TF.to_pil_image(denorm, mode="RGB")


class _VGGFeatureExtractorWrapper(nn.Module):
    """
    Wrapper module for VGG-19 feature extraction.

    Extracts intermediate representations from layers up to conv5_1.
    All parameters are frozen and the model stays in eval() mode.
    """

    def __init__(self, features: nn.Sequential):
        super().__init__()
        self.features = features
        self.layer_map = dict(LAYER_INDEX_MAP)

    def train(self, mode: bool = True):
        # Override to lock permanently in eval mode
        return super().train(False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through VGG-19 feature extractor.

        Args:
            x: Pre-normalized input tensor of shape (1, 3, H, W).

        Returns:
            Dictionary mapping layer names to their output feature tensors:
            {
                "conv1_1": torch.Tensor,
                "conv2_1": torch.Tensor,
                "conv3_1": torch.Tensor,
                "conv4_1": torch.Tensor,
                "conv4_2": torch.Tensor,
                "conv5_1": torch.Tensor,
            }
        """
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Input must have shape (1, 3, H, W), got {list(x.shape)}")

        out = x
        extracted: Dict[str, torch.Tensor] = {}

        for idx, layer in enumerate(self.features):
            out = layer(out)
            if idx in self.layer_map:
                extracted[self.layer_map[idx]] = out

        return {
            "conv1_1": extracted["conv1_1"],
            "conv2_1": extracted["conv2_1"],
            "conv3_1": extracted["conv3_1"],
            "conv4_1": extracted["conv4_1"],
            "conv4_2": extracted["conv4_2"],
            "conv5_1": extracted["conv5_1"],
        }


def get_vgg_extractor() -> nn.Module:
    """
    Member 1 Function 3: VGG-19 feature extractor factory.

    Loads pre-trained vgg19 weights, freezes all parameters (requires_grad = False),
    replaces MaxPool2d with AvgPool2d, sets the model to .eval() mode on device,
    and returns a wrapper/model whose forward pass accepts an input tensor and
    returns a dictionary mapping layer names ('conv1_1', 'conv2_1', 'conv3_1',
    'conv4_1', 'conv4_2', 'conv5_1') to their output feature tensors.

    Returns:
        nn.Module feature extractor on device.
    """
    # 1. Load pretrained torchvision VGG-19
    vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)

    # 2. Slice required convolutional features up to index 29 (ReLU of conv5_1)
    max_idx = max(LAYER_INDEX_MAP.keys())  # Index 29
    layers = []
    for i in range(max_idx + 1):
        layer = vgg.features[i]

        # Mandate: Replace MaxPool2d with AvgPool2d
        if isinstance(layer, nn.MaxPool2d):
            layer = nn.AvgPool2d(
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                ceil_mode=layer.ceil_mode,
            )
        # Ensure out-of-place ReLUs for safe gradient backpropagation
        elif isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)

        layers.append(layer)

    features = nn.Sequential(*layers)

    # 3. Freeze all parameters
    for param in features.parameters():
        param.requires_grad = False

    # 4. Construct wrapper, place in eval mode on device
    extractor = _VGGFeatureExtractorWrapper(features)
    extractor.eval()
    extractor.to(device)

    return extractor


# Backward-compatible alias for existing tests and scripts
VGGFeatureExtractor = get_vgg_extractor

