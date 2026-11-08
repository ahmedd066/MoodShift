# MoodShift

An AI-powered Mood Transfer application that transforms the mood and atmosphere of images using Neural Style Transfer (NST) with a pre-trained VGG-19 model, preserving the original content while applying artistic visual styles.

---

## Project Architecture & Group Responsibilities

- **Ahmed: Data Pipeline & Feature Extraction** (Implemented)
  - Image loading, RGB conversion, resolution scaling (256×256 & 384×384)
  - ImageNet normalization & inverse de-normalization utilities
  - Pretrained VGG-19 feature extraction (`conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv4_2`, `conv5_1`)
  - Out-of-place ReLUs and optional MaxPool-to-AvgPool replacement
  - Differentiable forward pass for image optimization
- **Member 2: Loss Functions & Optimization Module** (Next step)
  - Content loss (`conv4_2` MSE)
  - Style loss (Gram matrix computation on `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv5_1`)
  - Optional Total Variation (TV) loss
  - L-BFGS / Adam optimization loop
- **Member 3 / 4: UI & Application Deployment**
  - Streamlit / Gradio interface
  - Interactive mood selection presets

---

## Directory Structure

```text
MoodShift/
├── config.py                     # Central configuration (resolutions, ImageNet stats, layer names)
├── requirements.txt              # Project dependencies
├── demo_pipeline.py              # Full pipeline demonstration script (Ahmed)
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
│   └── test_vgg_features.py      # Unit tests for VGG-19 extractor and gradient flow
└── docs/
    └── AhmedWork.md              # Integration Guide for Member 2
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

*(Windows 11 note: Ensure Smart App Control is turned off in Windows Security so PyTorch's native C++ library `c10.dll` can load).*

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
