from typing import Dict

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import VGG19_Weights, vgg19

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

LAYER_INDEX_MAP: Dict[int, str] = {
    1: "conv1_1",
    6: "conv2_1",
    11: "conv3_1",
    20: "conv4_1",
    22: "conv4_2",
    29: "conv5_1",
}


def preprocess_image(pil_image: Image.Image, target_size: int = 512) -> torch.Tensor:
    if not isinstance(pil_image, Image.Image):
        raise TypeError(f"pil_image must be a PIL.Image.Image, got {type(pil_image).__name__}")
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    if pil_image.size != (target_size, target_size):
        pil_image = pil_image.resize((target_size, target_size), resample=Image.Resampling.BICUBIC)
    tensor = TF.to_tensor(pil_image)
    tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return tensor.unsqueeze(0).to(device)


def deprocess_tensor(tensor: torch.Tensor) -> Image.Image:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"tensor must be a torch.Tensor, got {type(tensor).__name__}")
    img_t = tensor.detach().cpu().clone()
    if img_t.ndim == 4:
        if img_t.shape[0] != 1:
            raise ValueError(f"deprocess_tensor expects batch size 1, got {img_t.shape[0]}")
        img_t = img_t.squeeze(0)
    elif img_t.ndim != 3:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {list(img_t.shape)}")
    if img_t.shape[0] != 3:
        raise ValueError(f"Expected 3 color channels, got {img_t.shape[0]}")
    mean = torch.tensor(IMAGENET_MEAN, dtype=img_t.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img_t.dtype).view(3, 1, 1)
    denorm = img_t * std + mean
    denorm = torch.clamp(denorm, 0.0, 1.0)
    return TF.to_pil_image(denorm, mode="RGB")


class _VGGFeatureExtractorWrapper(nn.Module):
    def __init__(self, features: nn.Sequential):
        super().__init__()
        self.features = features
        self.layer_map = dict(LAYER_INDEX_MAP)

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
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
    vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
    max_idx = max(LAYER_INDEX_MAP.keys())
    layers = []
    for i in range(max_idx + 1):
        layer = vgg.features[i]
        if isinstance(layer, nn.MaxPool2d):
            layer = nn.AvgPool2d(
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                ceil_mode=layer.ceil_mode,
            )
        elif isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)
        layers.append(layer)
    features = nn.Sequential(*layers)
    for param in features.parameters():
        param.requires_grad = False
    extractor = _VGGFeatureExtractorWrapper(features)
    extractor.eval()
    extractor.to(device)
    return extractor


VGGFeatureExtractor = get_vgg_extractor
