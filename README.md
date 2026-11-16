# MoodShift

An AI-powered Mood Transfer application that transforms the mood and atmosphere of images using Neural Style Transfer (NST) with a pre-trained VGG-19 model, preserving the original content while applying artistic visual styles.

---

## Project Architecture & Group Responsibilities

- **Ahmed: Data Pipeline & Feature Extraction** (`feature_extractor.py`)
  - Inter-module image I/O with standard `PIL.Image.Image` (RGB mode)
  - `preprocess_image(pil_image, target_size=512)`: ImageNet normalization & tensor conversion on `device`
  - `deprocess_tensor(tensor)`: Reverses ImageNet normalization, clamps $[0, 1]$, returns RGB PIL Image
  - `get_vgg_extractor()`: Pretrained VGG-19 with mandated AvgPool2d replacement, frozen weights, eval mode
  - Features extracted: `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv4_2`, `conv5_1`
- **Talha: Style Losses & Optimization Module** (`style_engine.py`)
  - Content loss (`conv4_2` MSE)
  - Style loss (Gram matrix computation on `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv5_1`)
  - Optional Total Variation (TV) loss
  - Adam pixel-optimization loop
- **Zain: UI & Application Deployment (`app.py`)**
  - Streamlit frontend with `def main() -> None:` entry point
  - Two image uploaders: Content Image and Mood Reference
  - Sidebar controls: style weight, iterations, resolution, transfer mode
  - Three YCbCr transfer modes: Full Mood, Color-Only Mood, Lighting-Only Mood
  - `apply_color_mode()` for channel blending after neural transfer
  - PNG download of generated result
  - Execution timer and run details (time, steps, resolution, mode)
  - Loss convergence line chart with initial/final loss metrics
  - Progress bar with real-time loss updates during optimization
  - Reset button and error handling
  - Modern dark UI with responsive layout
  - Integrates `run_mood_transfer()` from `style_engine.py`
  - Returns PIL.Image.Image (RGB) only -> no tensors to UI
  - Authored comprehensive test cases and performed thorough end-to-end application testing
  - Compiled the complete project report available in the [`/docs`](./docs) directory.
  - Led full-stack integration of team modules and resolved cross-component bugs
  - Responsible for code integration, bug fixing, and feature development

---

## Directory Structure

```text
MoodShift/
├── feature_extractor.py          # Member 1 (Ahmed): Image preprocessing, VGG-19, deprocessing
├── style_engine.py               # Member 2 (Talha): Style losses and image optimization
├── app.py                        # Member 3: Streamlit UI and color mode blending
├── config.py                     # Central configuration (resolutions, ImageNet stats, layer names)
├── requirements.txt              # Project dependencies
├── demo_pipeline.py              # Pipeline demonstration script
├── test_runner.py                # 12-point automated verification test runner
├── data/
│   ├── content/                  # Sample content images
│   └── style/                    # Sample style/mood images
├── models/
│   ├── __init__.py
│   └── vgg_features.py           # VGGFeatureExtractor (VGG-19 ImageNet1K_V1, frozen, pruned)
├── utils/
│   ├── __init__.py
│   └── image_utils.py            # load_image, normalize, denormalize, tensor_to_pil, save_image
├── tests/
│   ├── __init__.py
│   ├── test_image_utils.py       # Unit tests for image utilities
│   ├── test_vgg_features.py      # Unit tests for VGG-19 extractor and gradient flow
│   └── test_style_engine.py      # Loss and optimization tests using a small test extractor
└── docs/
    ├── AhmedWork.md              # Integration guide for Member 1's pipeline
    └── TalhaWork.md              # Talha's style engine and DirectML work
```

---

## Getting Started

### 1. Set Up Virtual Environment & Dependencies

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch CPU build and dependencies
pip install -r requirements.txt
```

For GPU acceleration on Windows with a supported AMD GPU, use the virtual
environment above but replace the CPU dependency install with:

```powershell
python -m pip install torch-directml pillow matplotlib pytest
```

`requirements.txt` installs CPU-only PyTorch, so do not install it in the
DirectML environment. `torch-directml` installs its compatible PyTorch and
torchvision versions. The app detects DirectML automatically, but neural
optimization currently runs on CPU because multi-step DirectML gradients can
become non-finite. CUDA remains NVIDIA-only.

_(Windows 11 note: Ensure Smart App Control is turned off in Windows Security so PyTorch's native C++ library `c10.dll` can load)._

### 2. Run Ahmed's Demonstration

```powershell
python demo_pipeline.py
```

### 3. Run Verification Tests

```powershell
python test_runner.py
# or
pytest tests/ -v
```

For complete integration instructions and API usage details, see [**`docs/AhmedWork.md`**](docs/AhmedWork.md).
For Talha's style engine, DirectML setup, verification, and integration, see [**`docs/TalhaWork.md`**](docs/TalhaWork.md).
