# Ahmed: Data Pipeline and Feature Extraction Integration Guide
**Project:** MoodShift — Mood Transfer using Neural Style Transfer (NST)  
**Module Owner:** Ahmed  
**Target Audience:** Talha (Loss Functions & Optimization Loop), Member 3 (UI / Application)

---

## 1. Environment & Dependency Installation

To ensure package isolation, run inside the project virtual environment (`.venv`):

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies via requirements.txt
pip install -r requirements.txt
```

Alternatively, to manually install the CPU PyTorch build alongside supporting imaging packages:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pillow matplotlib pytest
```

> **Note for Windows 11 Users:** If you see `[WinError 4551] An Application Control policy has blocked this file` when importing PyTorch, turn **Smart App Control to Off** in **Windows Security → App & browser control → Smart App Control settings**.

---

## 2. Module Imports

All required components are directly importable from the project packages:

```python
# Main VGG-19 Feature Extractor
from models.vgg_features import VGGFeatureExtractor

# Image loading, preprocessing, tensor conversion, and visual export
from utils.image_utils import (
    load_image,
    preprocess_image,
    normalize_image,
    denormalize_image,
    tensor_to_pil,
    save_image,
)

# Optional: Global configuration constants
from config import DEFAULT_IMAGE_SIZE, HIGH_RES_IMAGE_SIZE
```

---

## 3. Initializing the Pretrained Model

Instantiate `VGGFeatureExtractor` **once** outside your optimization loop:

```python
import torch
from models.vgg_features import VGGFeatureExtractor

# Automatically prefer CUDA, then DirectML, otherwise CPU
from utils.device_utils import get_default_device
device = get_default_device()

# Initialize feature extractor with standard MaxPool2d (default)
extractor = VGGFeatureExtractor(use_avg_pool=False, device=device)
```

### What happens during initialization:
- Downloads/loads official torchvision pretrained weights: `VGG19_Weights.IMAGENET1K_V1`.
- Extracts only the convolutional feature extraction layers (`vgg19.features`) up to index 29 (ReLU of `conv5_1`).
- Prunes all subsequent layers (indices 30–36) and completely drops the 3 dense classification layers.
- Re-instantiates all `nn.ReLU` layers with `inplace=False` to preserve computational graph integrity during backpropagation.
- Freezes all parameters (`requires_grad = False`).
- Permanently locks the network into evaluation mode (`.eval()`).
- Registers ImageNet mean and std as persistent buffers so device placement is automatic.

---

## 4. Loading and Preprocessing Content and Style Images

Use `load_image()` to load an image from a file path or existing `PIL.Image`:

```python
from utils.image_utils import load_image

# Default resolution (256x256)
content_tensor = load_image("data/content/sample_content.jpg", image_size=(256, 256), device=device)
style_tensor = load_image("data/style/sample_style.jpg", image_size=(256, 256), device=device)

# Configurable high-resolution (384x384)
content_384 = load_image("data/content/sample_content.jpg", image_size=(384, 384), device=device)
```

### Key Preprocessing Contract:
1. Images in any color mode (RGBA, Grayscale `L`, Palette `P`) are automatically converted to standard 3-channel **RGB**.
2. Resized using high-quality `BICUBIC` interpolation.
3. Pixel values are strictly scaled to the **`[0.0, 1.0]`** range.
4. Returns a 4D PyTorch FloatTensor of shape **`[1, 3, H, W]`**.
5. **No ImageNet normalization is applied to this raw tensor.** This keeps the optimization tensor cleanly separated from normalized model inputs.

---

## 5. Extracting Feature Maps

Pass your image tensor directly to the extractor:

```python
# Pass raw [0, 1] tensor - extractor applies ImageNet normalization internally
features = extractor(content_tensor)
```

### Precomputing Fixed Target Features (Talha's Recommended Pattern):
Because content and style images are fixed targets during optimization, wrap target extraction in `torch.no_grad()`:

```python
with torch.no_grad():
    target_content_features = extractor(content_tensor)
    target_style_features = extractor(style_tensor)
```

---

## 6. Exact Input and Output Tensor Shapes

### Input Requirements:
- **Shape**: `[B, 3, H, W]` (typically batch size $B = 1$ for NST).
- **Type**: `torch.float32`.
- **Value Range**: `[0.0, 1.0]`.

### Output Dictionary:
The forward pass returns a dictionary mapping exact layer names to their feature tensors:

```python
features = extractor(image_tensor)
# features is a Dict[str, torch.Tensor]
```

#### Feature Map Dimensions Table:

| Layer Key | Layer Type | Spatial Scale | Output Shape ($256 \times 256$) | Output Shape ($384 \times 384$) | Channels |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`"conv1_1"`** | Conv Block 1 (post-ReLU) | $H \times W$ | `[1, 64, 256, 256]` | `[1, 64, 384, 384]` | 64 |
| **`"conv2_1"`** | Conv Block 2 (post-ReLU) | $\frac{H}{2} \times \frac{W}{2}$ | `[1, 128, 128, 128]` | `[1, 128, 192, 192]` | 128 |
| **`"conv3_1"`** | Conv Block 3 (post-ReLU) | $\frac{H}{4} \times \frac{W}{4}$ | `[1, 256, 64, 64]` | `[1, 256, 96, 96]` | 256 |
| **`"conv4_1"`** | Conv Block 4 (post-ReLU) | $\frac{H}{8} \times \frac{W}{8}$ | `[1, 512, 32, 32]` | `[1, 512, 48, 48]` | 512 |
| **`"conv4_2"`** | Conv Block 4 (post-ReLU) | $\frac{H}{8} \times \frac{W}{8}$ | `[1, 512, 32, 32]` | `[1, 512, 48, 48]` | 512 |
| **`"conv5_1"`** | Conv Block 5 (post-ReLU) | $\frac{H}{16} \times \frac{W}{16}$ | `[1, 512, 16, 16]` | `[1, 512, 24, 24]` | 512 |

---

## 7. Content vs. Style Layer Roles

Activations are captured **after non-linear ReLU activation**:

- **Content Representation**:
  - **`conv4_2`**: Captures high-level geometric layout, scene composition, and spatial structure without retaining precise pixel-level color or fine texture.

- **Style Representations (Multi-Scale Mood Capture)**:
  - **`conv1_1`**: Fine-grained color distribution, raw localized palette, and micro-brush strokes.
  - **`conv2_1`**: Simple geometric primitives, directional edges, and line orientation.
  - **`conv3_1`**: Intermediate visual textures, repetitive surface motifs, and cloth/shading patterns.
  - **`conv4_1`**: Higher-level structural textures and complex artistic formations.
  - **`conv5_1`**: Broad, global mood, thematic lighting, and overall aesthetic atmosphere.

---

## 8. Enabling AvgPool vs. MaxPool

Gatys et al. observed that replacing MaxPool with AvgPool improves gradient propagation and suppresses high-frequency checkerboard artifacts.

To toggle between pooling modes, use the `use_avg_pool` flag:

```python
# Standard MaxPool (default)
extractor_max = VGGFeatureExtractor(use_avg_pool=False, device=device)

# Gatys et al. AvgPool replacement
extractor_avg = VGGFeatureExtractor(use_avg_pool=True, device=device)
```

When `use_avg_pool=True`, all `nn.MaxPool2d` layers are automatically substituted with `nn.AvgPool2d(kernel_size=2, stride=2, padding=0)` preserving identical spatial output shapes.

---

## 9. CPU / GPU Selection

The module provides device-agnostic execution:

```python
# 1. Automatic device selection (Recommended)
from utils.device_utils import get_default_device
device = get_default_device()
extractor = VGGFeatureExtractor(device=device)

# 2. Explicit device placement
extractor_cpu = VGGFeatureExtractor(device="cpu")
extractor_gpu = VGGFeatureExtractor(device=device)
```

- Automatic selection prefers CUDA, then DirectML when `torch-directml` is
    installed, then CPU. DirectML can use supported DirectX 12 GPUs on Windows.
- When moving `extractor.to(device)`, internal ImageNet normalization buffers (`mean` and `std`) move automatically.
- In `forward()`, if an input tensor is on a different device than the model, `VGGFeatureExtractor` automatically aligns the input to the model's device without crashing.

---

## 10. Gradient Propagation Mechanics

Neural Style Transfer optimizes the **image pixels**, not the network weights.

```
                  ┌──────────────────────────────┐
                  │ Generated Image Tensor G     │  (requires_grad = True)
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                     normalize_image(G)
                                 │
                                 ▼
                   VGGFeatureExtractor(G)          (requires_grad = False on all weights)
                                 │
                  ┌──────────────┴───────────────┐
                  ▼                              ▼
             conv4_2 (Content)             conv1_1 .. conv5_1 (Style)
                  │                              │
                  ▼                              ▼
             Content Loss                   Style Loss
                  │                              │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                             Total Loss
                                 │
                        loss.backward()
                                 │
                                 ▼
                    d(Total Loss) / d(G)           ◄── Computed & written to G.grad
                 (Zero gradients to VGG weights)
```

### Why this works seamlessly in Ahmed's code:
1. **Frozen Parameters**: All VGG parameters have `param.requires_grad = False`. No gradients or optimizer states are ever calculated for VGG weights.
2. **No `torch.no_grad()` in `forward()`**: The forward pass builds a dynamic computation graph connecting the input image tensor $G$ to the output feature maps.
3. **Out-of-place ReLUs**: All ReLU activations have `inplace=False`, allowing multiple loss functions (content + 5 style layers) to backpropagate through the same activations without runtime modification conflicts.
4. **Talha initializes**:
   ```python
   generated_image = content_tensor.clone().requires_grad_(True)
   ```
   When `loss.backward()` is called, PyTorch calculates $\frac{\partial \mathcal{L}}{\partial G}$ and writes it to `generated_image.grad`.

---

## 11. Minimal Copy-Paste Integration Example for Talha

Talha can copy and adapt this minimal template to integrate the loss functions and optimization loop:

```python
"""
MoodShift - Talha's Optimization Module Integration Template.
Demonstrates how to integrate Ahmed's Data Pipeline and Feature Extractor.
"""
from pathlib import Path
import torch
import torch.optim as optim

from models.vgg_features import VGGFeatureExtractor
from utils.image_utils import load_image, save_image, tensor_to_pil


def run_style_transfer_stub():
    # -------------------------------------------------------------
    # Step 1: Select Compute Device
    # -------------------------------------------------------------
    from utils.device_utils import get_default_device
    device = get_default_device()
    print(f"Executing on device: {device}")

    # -------------------------------------------------------------
    # Step 2: Initialize VGG-19 Feature Extractor (Loaded ONCE)
    # -------------------------------------------------------------
    # Toggle use_avg_pool=True for Gatys AvgPool replacement
    extractor = VGGFeatureExtractor(use_avg_pool=False, device=device)

    # -------------------------------------------------------------
    # Step 3: Load Content and Style Images (in [0, 1] range)
    # -------------------------------------------------------------
    content_path = "data/content/sample_content.jpg"
    style_path = "data/style/sample_style.jpg"

    content_img = load_image(content_path, image_size=(256, 256), device=device)
    style_img = load_image(style_path, image_size=(256, 256), device=device)

    # -------------------------------------------------------------
    # Step 4: Precompute Fixed Target Representations
    # -------------------------------------------------------------
    with torch.no_grad():
        target_content = extractor(content_img)
        target_style = extractor(style_img)

    # -------------------------------------------------------------
    # Step 5: Initialize Generated Image Tensor to be Optimized
    # -------------------------------------------------------------
    # Starting from a clone of the content image (or random noise torch.rand_like)
    generated_img = content_img.clone().requires_grad_(True)

    # -------------------------------------------------------------
    # Step 6: Setup Optimizer (L-BFGS is standard for NST)
    # -------------------------------------------------------------
    optimizer = optim.LBFGS([generated_img])

    print("Target representations loaded successfully.")
    print("Ready for Talha's loss functions and optimization loop.")

    # --- Talha's Optimization Integration ---
    # def closure():
    #     optimizer.zero_grad()
    #     with torch.no_grad():
    #         generated_img.clamp_(0.0, 1.0)
    #
    #     gen_features = extractor(generated_img)
    #
    #     # Talha calculates:
    #     # c_loss = compute_content_loss(gen_features["conv4_2"], target_content["conv4_2"])
    #     # s_loss = compute_style_loss(gen_features, target_style)
    #     # total_loss = content_weight * c_loss + style_weight * s_loss
    #     # total_loss.backward()
    #     # return total_loss
    #
    # optimizer.step(closure)

    # -------------------------------------------------------------
    # Step 7: Export / Save Final Image
    # -------------------------------------------------------------
    # Because generated_img stays in [0, 1], save directly:
    output_path = Path("output/mood_transfer_result.jpg")
    save_image(generated_img, output_path, is_normalized=False)
    print(f"Saved initial output to {output_path}")


if __name__ == "__main__":
    run_style_transfer_stub()
```

