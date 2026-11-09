"""
Configuration and hyperparameters for Ahmed: Data Pipeline and Feature Extraction.
MoodShift - Neural Style Transfer
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
from utils.device_utils import get_default_device

# Official ImageNet normalization statistics required for pretrained VGG-19
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Standard image resolutions
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (256, 256)
HIGH_RES_IMAGE_SIZE: Tuple[int, int] = (384, 384)

# Target feature layers in VGG-19 (captured after ReLU activations)
# In PyTorch torchvision.models.vgg19.features:
# Index 1:  ReLU (after conv1_1) -> Style
# Index 6:  ReLU (after conv2_1) -> Style
# Index 11: ReLU (after conv3_1) -> Style
# Index 20: ReLU (after conv4_1) -> Style
# Index 22: ReLU (after conv4_2) -> Content
# Index 29: ReLU (after conv5_1) -> Style
CONTENT_LAYER: str = "conv4_2"
STYLE_LAYERS: List[str] = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]

# Mapping from PyTorch torchvision vgg19.features module index (after ReLU) to target layer name
VGG19_LAYER_INDEX_MAP: Dict[int, str] = {
    1: "conv1_1",
    6: "conv2_1",
    11: "conv3_1",
    20: "conv4_1",
    22: "conv4_2",
    29: "conv5_1",
}


@dataclass
class NSTConfig:
    """Configuration class for image dimensions and model extraction."""
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
    use_avg_pool: bool = False  # MaxPool is default initially
    device: str = str(get_default_device())
    content_layer: str = CONTENT_LAYER
    style_layers: Tuple[str, ...] = tuple(STYLE_LAYERS)
