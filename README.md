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
  - Progress callback reporting `(current_step, total_steps, current_loss)` each iteration

- **Zain: UI & Application Deployment** (`app.py`)
  - Streamlit frontend with `def main() -> None:` entry point
  - Two image uploaders: Content Image and Mood Reference
  - Sidebar controls: style weight (mood intensity), iterations, resolution, transfer mode
  - Three YCbCr transfer modes: Full Mood, Color-Only Mood, Lighting-Only Mood
  - `apply_color_mode()` for channel blending after neural transfer
  - PNG download of generated result
  - Execution timer and run details (time, steps, resolution, mode)
  - Loss convergence line chart with initial/final loss metrics
  - Progress bar with real-time loss updates during optimization
  - Reset button and error handling
  - Modern dark UI with responsive layout
  - Integrates `run_mood_transfer()` from `style_engine.py`
  - Returns `PIL.Image.Image` (RGB) only — no tensors to UI
  - Authored comprehensive test cases and performed thorough end-to-end application testing
  - Led full-stack integration of team modules and resolved cross-component bugs
  - Responsible for code integration, bug fixing, and feature development

---

## Directory Structure

```text
MoodShift/
├── app.py                        # Streamlit UI and color mode blending
├── feature_extractor.py          # Image preprocessing, VGG-19, deprocessing
├── style_engine.py               # Style losses and image optimization
├── config.py                     # Central configuration (resolutions, ImageNet stats, layer names)
├── requirements.txt              # Project dependencies
├── README.md                     # Project documentation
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
│   └── image_utils.py            # load_image, normalize, denormalize, tensor_to_pil, save_image, deprocess_tensor
├── tests/
│   ├── __init__.py
│   ├── test_image_utils.py       # Unit tests for image utilities
│   ├── test_vgg_features.py      # Unit tests for VGG-19 extractor and gradient flow
│   ├── test_feature_extractor.py # Unit tests for root-level feature_extractor.py
│   └── test_style_engine.py      # Loss and optimization tests using a small test extractor
├── docs/
│   └── Project Report            # Final project report documentation
```

---

## Getting Started

### 1. Set Up Virtual Environment & Dependencies

```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install PyTorch CPU build and dependencies
pip install -r requirements.txt
```

### 2. Install Test Dependencies

```powershell
pip install pytest
```

### 3. Run Verification Tests

```powershell
python test_runner.py
# or
pytest tests/ -v
```

### 4. Run the Application

```powershell
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## How to Use

1. Upload a **Content Image** (the photograph whose structure stays).
2. Upload a **Mood Reference** (the image that supplies the atmosphere).
3. Adjust sidebar controls:
   - **Mood intensity** — style weight for transfer strength
   - **Optimization steps** — number of iterations (50–500)
   - **Resolution** — processing size (256–512 px)
   - **Transfer mode** — Full Mood, Color-Only Mood, or Lighting-Only Mood
4. Click **Generate mood transfer** to run neural style transfer.
5. View the result, loss convergence chart, and execution metrics.
6. Click **Download PNG** to save the output.

---

## Verification

All modules are verified with automated tests:

- **`pytest tests/ -v`** — 42 tests pass covering preprocessing, VGG-19 extraction, image utilities, Gram matrix, content/style/TV losses, total loss, progress callback, parameter freezing, and end-to-end optimization.
- **`python test_runner.py`** — 12-point verification suite passes for image loading, pixel range, feature maps, frozen parameters, eval mode, gradient propagation, CPU support, and MaxPool/AvgPool configurations.
