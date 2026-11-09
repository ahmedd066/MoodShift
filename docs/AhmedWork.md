# Ahmed: Data Pipeline and Feature Extraction Integration Guide
**Project:** MoodShift — Mood Transfer using Neural Style Transfer (NST)  
**Module Owner:** Ahmed (Member 1)  
**Target Audience:** Talha (Member 2: style_engine.py), Member 3 (app.py)

---

## 1. Global Rules for All Members

1. **Image Format Standard**: All functions passing images between modules must strictly accept and return `PIL.Image.Image (RGB mode)` objects. Tensors and NumPy arrays must stay internal to each module.
2. **Framework & Device**: All PyTorch code must automatically detect hardware using:
   ```python
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   ```
3. **File Structure**: The project consists of three separate Python files in the same root directory:
   - `feature_extractor.py` (Member 1: Ahmed)
   - `style_engine.py` (Member 2: Talha)
   - `app.py` (Member 3)

---

## 2. Member 1 Module Specification: `feature_extractor.py`

### Function 1: `preprocess_image`
```python
def preprocess_image(pil_image: Image.Image, target_size: int = 512) -> torch.Tensor:
```
- **Inputs**: `pil_image: Image.Image`, `target_size: int = 512` (default 512).
- **Behavior**:
  1. Guarantees RGB mode (converts RGBA, Grayscale, Palette).
  2. Resizes to `(target_size, target_size)` using high-quality `BICUBIC` interpolation.
  3. Converts image to a normalized PyTorch tensor of shape `(1, 3, target_size, target_size)` using ImageNet statistics:
     - $\text{Mean} = [0.485, 0.456, 0.406]$
     - $\text{Std} = [0.229, 0.224, 0.225]$
  4. Moves the tensor directly to `device` (`cuda` if available, else `cpu`).
- **Returns**: Normalized `torch.Tensor` of shape `(1, 3, target_size, target_size)` on `device`.

---

### Function 2: `deprocess_tensor`
```python
def deprocess_tensor(tensor: torch.Tensor) -> Image.Image:
```
- **Inputs**: `tensor: torch.Tensor` of shape `(1, 3, H, W)` or `(3, H, W)`.
- **Behavior**:
  1. Detaches tensor from the computation graph.
  2. Moves tensor to CPU memory.
  3. Reverses ImageNet normalization: $\text{original} = \text{tensor} \cdot \text{std} + \text{mean}$.
  4. Clamps pixel values strictly between $0.0$ and $1.0$.
  5. Returns a standard `PIL.Image.Image` in RGB mode (`[0, 255]` uint8 pixels).
- **Returns**: `PIL.Image.Image` (RGB mode).

---

### Function 3: `get_vgg_extractor`
```python
def get_vgg_extractor() -> nn.Module:
```
- **Behavior**:
  1. Loads pre-trained `vgg19` weights (`VGG19_Weights.IMAGENET1K_V1`).
  2. Freezes 100% of parameters (`requires_grad = False`).
  3. Replaces all `nn.MaxPool2d` layers with `nn.AvgPool2d` (Gatys et al. mandate for smoother gradients).
  4. Slices features up to index `29` (ReLU of `conv5_1`) and prunes all subsequent layers and classifier.
  5. Re-instantiates all `nn.ReLU` layers with `inplace=False` for safe gradient backpropagation.
  6. Sets model to `.eval()` mode on `device`.
  7. Returns the feature extractor module whose forward pass accepts the normalized input tensor and returns a dictionary mapping layer names to their output feature tensors:
     ```python
     {
         "conv1_1": torch.Tensor,  # Shape: (1, 64, H, W)
         "conv2_1": torch.Tensor,  # Shape: (1, 128, H/2, W/2)
         "conv3_1": torch.Tensor,  # Shape: (1, 256, H/4, W/4)
         "conv4_1": torch.Tensor,  # Shape: (1, 512, H/8, W/8)
         "conv4_2": torch.Tensor,  # Shape: (1, 512, H/8, W/8) - Content Target
         "conv5_1": torch.Tensor,  # Shape: (1, 512, H/16, W/16)
     }
     ```

---

## 3. How Member 2 (`style_engine.py`) Integrates with Ahmed's Work

Member 2 imports the three contract functions directly from `feature_extractor`:

```python
from PIL import Image
from feature_extractor import preprocess_image, deprocess_tensor, get_vgg_extractor

def run_mood_transfer(
    content_img: Image.Image,
    mood_img: Image.Image,
    style_weight: float = 1e5,
    content_weight: float = 1.0,
    tv_weight: float = 1e-4,
    iterations: int = 300,
    image_size: int = 512,
    progress_callback = None
):
    # 1. Preprocess both PIL images to normalized tensors on device
    content_tensor = preprocess_image(content_img, target_size=image_size)
    mood_tensor = preprocess_image(mood_img, target_size=image_size)
    
    # 2. Load VGG-19 feature extractor (loaded once)
    extractor = get_vgg_extractor()
    
    # 3. Clone content tensor as the optimizable target
    generated_tensor = content_tensor.clone().requires_grad_(True)
    
    # 4. Run optimization loop...
    # (Member 2 minimizes content_loss + style_loss + tv_loss)
    
    # 5. Convert optimized tensor back to PIL Image
    output_image = deprocess_tensor(generated_tensor)
    return output_image, loss_history
```
