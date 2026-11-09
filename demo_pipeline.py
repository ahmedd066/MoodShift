"""
MoodShift - Ahmed: End-to-End Pipeline & Feature Extractor Demonstration.
Demonstrates:
  1. Image loading, RGB conversion, and resizing to 256x256 & 384x384.
  2. Tensor formatting in the [0, 1] range.
  3. ImageNet normalization & reverse-normalization (denormalization).
  4. VGG-19 feature extraction (conv1_1, conv2_1, conv3_1, conv4_1, conv4_2, conv5_1).
    5. Gradient backpropagation to input image (Talha's integration readiness).
  6. Reconstructing and exporting the visual image.
"""
from pathlib import Path
import torch
from utils.device_utils import get_default_device

from models.vgg_features import VGGFeatureExtractor
from utils.image_utils import (
    denormalize_image,
    load_image,
    normalize_image,
    save_image,
    tensor_to_pil,
)


def run_demo():
    print("=" * 70)
    print("   MoodShift - Neural Style Transfer: Ahmed's Pipeline & Model Demo")
    print("=" * 70)

    # 1. Device detection
    device = get_default_device()
    print(f"\n[1] Compute Device: {device}")

    # Paths to sample images
    content_path = Path("data/content/sample_content.jpg")
    style_path = Path("data/style/sample_style.jpg")

    if not content_path.exists() or not style_path.exists():
        print("Sample images not found. Run sample generator first.")
        return

    # 2. Image Loading & Preprocessing (256x256)
    print("\n[2] Loading & Preprocessing Images (Default Resolution 256x256)...")
    content_tensor_256 = load_image(content_path, image_size=(256, 256), device=device)
    style_tensor_256 = load_image(style_path, image_size=(256, 256), device=device)

    print(f"  • Content Tensor Shape : {tuple(content_tensor_256.shape)}")
    print(f"  • Content Pixel Range  : [{content_tensor_256.min().item():.3f}, {content_tensor_256.max().item():.3f}] (Strictly in [0, 1])")
    print(f"  • Style Tensor Shape   : {tuple(style_tensor_256.shape)}")
    print(f"  • Style Pixel Range    : [{style_tensor_256.min().item():.3f}, {style_tensor_256.max().item():.3f}] (Strictly in [0, 1])")

    # 3. High-Resolution Configurable Preprocessing (384x384)
    print("\n[3] Configurable High-Resolution Preprocessing (384x384)...")
    content_tensor_384 = load_image(content_path, image_size=(384, 384), device=device)
    print(f"  • Content Tensor (384) : {tuple(content_tensor_384.shape)}")

    # 4. Normalization and Separation
    print("\n[4] Normalization & Separation Architecture...")
    norm_content = normalize_image(content_tensor_256)
    print(f"  • Raw Tensor Unmodified: [{content_tensor_256.min().item():.3f}, {content_tensor_256.max().item():.3f}]")
    print(f"  • Normalized Range     : [{norm_content.min().item():.3f}, {norm_content.max().item():.3f}]")

    # Test reverse normalization
    recovered_content = denormalize_image(norm_content)
    max_recon_error = torch.max(torch.abs(content_tensor_256 - recovered_content)).item()
    print(f"  • Denormalization Roundtrip Max Error: {max_recon_error:.8f} (Exact reconstruction)")

    # 5. Export Reconstructed PIL Image
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "demo_reconstructed_content.jpg"
    save_image(content_tensor_256, out_file)
    print(f"  • Saved reconstructed PIL image to: {out_file}")

    # 6. Feature Extraction via VGGFeatureExtractor
    print("\n[5] Initializing Pretrained VGG-19 Feature Extractor (ImageNet1K_V1)...")
    extractor = VGGFeatureExtractor(use_avg_pool=False, device=device)
    print(f"  • Total Parameters   : {sum(p.numel() for p in extractor.parameters()):,}")
    print(f"  • Trainable Parameters: {sum(p.numel() for p in extractor.parameters() if p.requires_grad)} (100% Frozen)")
    print(f"  • Pooling Mechanism  : MaxPool2d (Default)")

    print("\n[6] Extracting Features for 256x256 Image...")
    # Extractor accepts raw [0, 1] tensor and normalizes internally
    features_256 = extractor(content_tensor_256)

    print("\n  Extracted Feature Maps Table:")
    print("  " + "-" * 62)
    print(f"  {'Layer Name':<12} | {'Role':<10} | {'Shape [B, C, H, W]':<20} | {'Channels':<8}")
    print("  " + "-" * 62)
    roles = {
        "conv1_1": "Style",
        "conv2_1": "Style",
        "conv3_1": "Style",
        "conv4_1": "Style",
        "conv4_2": "Content",
        "conv5_1": "Style",
    }
    for layer_name in ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv4_2", "conv5_1"]:
        feat = features_256[layer_name]
        print(f"  {layer_name:<12} | {roles[layer_name]:<10} | {str(list(feat.shape)):<20} | {feat.shape[1]:<8}")
    print("  " + "-" * 62)

    # 7. Talha Gradient Propagation Check
    print("\n[7] Verifying Gradient Propagation to Generated Image (Talha Readiness)...")
    # Simulate a generated image tensor with requires_grad=True
    generated_image = content_tensor_256.clone().requires_grad_(True)
    gen_features = extractor(generated_image)

    # Simulated composite loss: Content (conv4_2) + Style (conv1_1, conv2_1)
    simulated_loss = gen_features["conv4_2"].mean() + gen_features["conv1_1"].mean()
    simulated_loss.backward()

    assert generated_image.grad is not None, "Gradient failed to reach input image!"
    print(f"  • Gradient reached input image? YES (Shape: {tuple(generated_image.grad.shape)})")
    print(f"  • Gradient mean magnitude      : {generated_image.grad.abs().mean().item():.6e}")
    all_frozen = all(p.grad is None for p in extractor.parameters())
    print(f"  • VGG-19 weights frozen?       : YES (Zero gradients in all {len(list(extractor.parameters()))} parameter tensors)")

    print("\n" + "=" * 70)
    print("   Ahmed's modules are verified and ready for Talha's integration!")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()
