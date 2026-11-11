# Talha's Work: Style Transfer and DirectML

This document records Talha's style-transfer implementation, AMD DirectML
integration, environment setup, and verification results.

## Work Completed

- Implemented differentiable Gram-matrix, content, style, total-variation, and
  weighted total-loss operations in `style_engine.py`.
- Implemented `run_mood_transfer` with frozen, cached VGG-19 features, Adam
  pixel optimization in raw RGB space, ImageNet normalization at VGG input,
  `[0, 1]` clamping, finite-loss checks, progress callbacks, and RGB PIL output.
- Added shared device selection in `utils/device_utils.py`: CUDA first,
  DirectML second, and CPU fallback. The style engine uses CPU for optimization
  when DirectML is selected because multi-step DirectML gradients became
  non-finite in testing.
- Updated the verification runner to exercise whichever GPU backend is
  selected. Kept CPU-only unit tests explicitly on CPU so results stay
  deterministic when DirectML is installed.
- Updated setup and integration documentation for DirectML and AMD GPUs.

## DirectML Setup and RX 580 Verification

The system Python remains unchanged and still has a CPU-only PyTorch build.
DirectML was installed into the project-local `.venv` so its required PyTorch
version does not replace the system installation. In a fresh virtual
environment, use:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch-directml pillow matplotlib pytest
```

Do not install `requirements.txt` in the DirectML environment: that file
selects CPU-only PyTorch. `torch-directml` installs the compatible PyTorch and
torchvision packages. In the verified environment, the adapter was reported
as `Radeon RX 580 Series` and PyTorch exposed it as `privateuseone:0`.

DirectML is a distinct PyTorch backend, not CUDA. Therefore
`torch.cuda.is_available()` correctly remains `False` on this AMD GPU. The
project's shared resolver selects DirectML automatically when the package is
available; otherwise it falls back to CPU.

## Verification Results

In the DirectML virtual environment:

- `python test_runner.py`: all 12 checks passed, including VGG feature
  extraction on `privateuseone:0`.
- `python -m pytest tests/ -q`: 33 passed, 1 CUDA-only test skipped.
- A real VGG-based 32x32, one-iteration DirectML style-transfer smoke test
  completed, including backpropagation and output conversion to RGB.
- A DirectML tensor operation returned the expected result and the selected
  adapter name matched the RX 580.

Longer DirectML optimization runs produced non-finite gradients (reproduced at
128x128 and 384x384), even though losses remained finite before the failing
backward pass. A 300-step 128x128 CPU run and a 300-step 384x384 CPU-fallback
run completed with finite losses. CPU optimization is substantially slower;
the engine uses it when DirectML is selected and displays this fallback in the
app.

## Loss Operations

- `compute_gram_matrix` reshapes a single feature map from `(1, C, H, W)` to
  `(C, H*W)` and returns `F @ F.T / (C*H*W)`, preserving autograd.
- `compute_content_loss` computes mean squared error for VGG `conv4_2`.
- `compute_style_loss` compares normalized Gram matrices at `conv1_1`,
  `conv2_1`, `conv3_1`, `conv4_1`, and `conv5_1` with equal layer weights.
- `compute_tv_loss` sums squared horizontal and vertical pixel differences.
- `compute_total_loss` combines the scalar losses with validated,
  non-negative weights.

## Optimization API

`run_mood_transfer` accepts readable PIL content and mood images, converts them
to RGB, resizes them to a square, and optimizes only the generated image
pixels. It returns `(output_image, loss_history)` where the image is RGB and
each history entry is a finite Python float. An optional callback receives
`(current_step, total_steps, current_loss)` after every iteration.

Defaults are `style_weight=1e5`, `content_weight=1.0`, `tv_weight=1e-4`,
`iterations=300`, and `image_size=512`. The suggested weights are starting
points; total variation uses sum reduction, so its relative contribution
changes with image resolution. Input images are stretched to a square by the
current preprocessor.

```python
from PIL import Image
from style_engine import run_mood_transfer

result, losses = run_mood_transfer(
    content_img=Image.open("data/content/sample_content.jpg"),
    mood_img=Image.open("data/style/sample_style.jpg"),
    iterations=300,
    image_size=256,
)
result.save("output/mood_transfer.png")
```

The implementation uses the repository's `VGGFeatureExtractor`,
`preprocess_image`, and `tensor_to_pil` interfaces. It does not require the
separately named `feature_extractor.py` or `deprocess_tensor` mentioned in the
original group contract.

## Tests

Run the CPU/unit tests and the device verification runner from the repository
root:

```powershell
python -m pytest tests/ -q
python test_runner.py
```

Activate the DirectML virtual environment before running these commands to
exercise the RX 580 backend.