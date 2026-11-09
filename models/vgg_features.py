"""
VGG-19 Feature Extraction Module for Neural Style Transfer (NST).
MoodShift - Ahmed: Data Pipeline and Feature Extraction.

This module encapsulates a pretrained VGG-19 network specifically configured
to extract content and style representation feature maps for Neural Style Transfer.

Target Layers (captured after ReLU activations):
  - conv1_1: convolution index 0, ReLU index 1  (Style - low-level colors & textures)
  - conv2_1: convolution index 5, ReLU index 6  (Style - basic patterns & edges)
  - conv3_1: convolution index 10, ReLU index 11 (Style - complex textures & motifs)
  - conv4_1: convolution index 19, ReLU index 20 (Style - high-level composition)
  - conv4_2: convolution index 21, ReLU index 22 (Content - scene structure & objects)
  - conv5_1: convolution index 28, ReLU index 29 (Style - global mood & style)

Key Architectural Properties:
  1. Parameters are frozen (requires_grad = False) and permanently in eval mode.
  2. Input images in [0, 1] range are normalized internally using ImageNet statistics.
  3. No torch.no_grad() is used in forward(), allowing gradients to propagate back to
    the input image during NST optimization (Talha's style engine).
  4. Slices and prunes all layers after index 29 (ReLU of conv5_1) and discards the
     classifier to optimize memory and computation speed.
  5. Supports optional MaxPool-to-AvgPool replacement (default: MaxPool).
"""
from typing import Dict, Optional, Union
import torch
import torch.nn as nn
from torchvision.models import VGG19_Weights, vgg19
from utils.device_utils import get_default_device


# Target feature extraction mapping in torchvision VGG-19:
# Maps the sequential feature layer index (after ReLU) to its canonical NST layer name.
NST_LAYER_MAPPING: Dict[int, str] = {
    1: "conv1_1",   # Style: shallow features, colors, brush strokes
    6: "conv2_1",   # Style: simple edges and micro-textures
    11: "conv3_1",  # Style: intermediate motifs and patterns
    20: "conv4_1",  # Style: complex structural textures
    22: "conv4_2",  # Content: spatial structure, semantic geometry, object layout
    29: "conv5_1",  # Style: high-level artistic mood and atmosphere
}

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class VGGFeatureExtractor(nn.Module):
    """
    VGG-19 Feature Extractor for Neural Style Transfer.

    Extracts content and style feature maps from selected convolutional blocks
    after ReLU activations. Accepts raw [0, 1] image tensors and normalizes
    them internally.
    """

    def __init__(
        self,
        use_avg_pool: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ):
        """
        Initializes and configures the VGG-19 feature extractor.

        The model is downloaded/loaded once during instantiation.

        Args:
            use_avg_pool: If True, replaces all nn.MaxPool2d layers with nn.AvgPool2d
                          (recommended by Gatys et al. for smoother gradients).
                          Default is False (standard MaxPool) to allow empirical comparison.
            device: Target torch device ('cpu', 'cuda', or DirectML). If None,
                    automatically selects the best available device.
        """
        super().__init__()

        self.use_avg_pool = use_avg_pool
        self.layer_mapping = dict(NST_LAYER_MAPPING)
        max_required_index = max(self.layer_mapping.keys())  # Index 29 (conv5_1 ReLU)

        # 1. Resolve device automatically if not specified
        if device is None:
            self.target_device = get_default_device()
        else:
            self.target_device = torch.device(device)

        # 2. Register ImageNet mean and std as persistent buffers so they move with .to(device)
        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

        # 3. Load official torchvision pretrained VGG-19 model (ImageNet weights)
        # Using VGG19_Weights.IMAGENET1K_V1 as specified
        weights = VGG19_Weights.IMAGENET1K_V1
        raw_vgg = vgg19(weights=weights)

        # 4. Slice only the required convolutional features up to max_required_index (index 29)
        # Pruning layers 30-36 and the fully connected classifier saves memory & latency.
        extracted_layers = []
        for i in range(max_required_index + 1):
            layer = raw_vgg.features[i]

            # Optional MaxPool -> AvgPool replacement
            if isinstance(layer, nn.MaxPool2d) and self.use_avg_pool:
                layer = nn.AvgPool2d(
                    kernel_size=layer.kernel_size,
                    stride=layer.stride,
                    padding=layer.padding,
                    ceil_mode=layer.ceil_mode,
                )
            # Critical NST detail: ensure ReLUs are NOT in-place to prevent backprop corruption
            elif isinstance(layer, nn.ReLU):
                layer = nn.ReLU(inplace=False)

            extracted_layers.append(layer)

        self.features = nn.Sequential(*extracted_layers)

        # 5. Freeze all network parameters so VGG-19 is never updated
        for param in self.features.parameters():
            param.requires_grad = False

        # 6. Put model permanently in evaluation mode (disables dropout, fixes batchnorm)
        self.eval()

        # 7. Move entire module to target device
        self.to(self.target_device)

    def train(self, mode: bool = True):
        """
        Overrides nn.Module.train() to ensure VGG-19 remains permanently in evaluation mode.
        """
        return super().train(False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extracts content and style feature maps from an input image batch.

        CRITICAL ARCHITECTURAL DETAIL:
        This forward pass does NOT use `torch.no_grad()`. While VGG-19 parameters
        are frozen (requires_grad=False), gradients can and must propagate through
        the computational graph back to the input tensor `x` during the optimization
        loop implemented in the style engine.

        Args:
            x: Input image tensor with pixel values in range [0.0, 1.0].
               Shape must be [B, 3, H, W] (typically B=1 for NST).

        Returns:
            Dictionary mapping exact layer names to their extracted feature tensors:
            {
                "conv1_1": torch.Tensor,
                "conv2_1": torch.Tensor,
                "conv3_1": torch.Tensor,
                "conv4_1": torch.Tensor,
                "conv4_2": torch.Tensor,
                "conv5_1": torch.Tensor,
            }

        Raises:
            ValueError: If input tensor does not have shape [B, 3, H, W].
        """
        if x.dim() != 4 or x.size(1) != 3:
            raise ValueError(
                f"Input tensor must have shape [B, 3, H, W] with 3 color channels, got {list(x.shape)}"
            )

        # Automatically align device
        current_device = self.mean.device
        if x.device != current_device:
            x = x.to(current_device)

        # Internal ImageNet normalization: (x - mean) / std
        # Uses differentiable tensor operations preserving autograd graph for x
        out = (x - self.mean) / self.std

        # Sequential extraction through convolutional and ReLU layers
        extracted_features: Dict[str, torch.Tensor] = {}
        for idx, layer in enumerate(self.features):
            out = layer(out)
            if idx in self.layer_mapping:
                layer_name = self.layer_mapping[idx]
                extracted_features[layer_name] = out

        # Return exact dictionary matching technical specification
        return {
            "conv1_1": extracted_features["conv1_1"],
            "conv2_1": extracted_features["conv2_1"],
            "conv3_1": extracted_features["conv3_1"],
            "conv4_1": extracted_features["conv4_1"],
            "conv4_2": extracted_features["conv4_2"],
            "conv5_1": extracted_features["conv5_1"],
        }


def get_vgg_extractor() -> nn.Module:
    """
    Factory function for VGG-19 feature extractor matching Member 1 contract.
    Mandates AvgPool2d replacement on device.
    """
    from feature_extractor import get_vgg_extractor as _root_get_vgg_extractor
    return _root_get_vgg_extractor()


