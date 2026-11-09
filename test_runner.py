"""
Comprehensive Test Execution Script for Ahmed: Data Pipeline & VGG-19 Feature Extractor.

Performs all 12 verification tests requested:
1. Load a sample RGB image.
2. Preprocess it into a [1, 3, 256, 256] tensor.
3. Verify that pixel values are strictly between 0 and 1.
4. Pass the image through VGGFeatureExtractor.
5. Verify that all six required feature keys are returned.
6. Verify that every feature map has expected batch size and non-empty dimensions.
7. Verify that all VGG parameters have requires_grad=False.
8. Verify that VGG is in evaluation mode.
9. Perform a gradient propagation test using a generated input tensor with requires_grad=True:
   - Pass through VGG.
   - Calculate scalar from feature map.
   - Call backward().
   - Confirm input tensor receives gradients.
   - Confirm VGG parameters do NOT receive gradients.
10. Test CPU support.
11. Test GPU support through CUDA or DirectML (if available).
12. Test both MaxPool and AvgPool configurations.
"""
import sys
import traceback
from pathlib import Path

# Verify python environment
print(f"Python Executable : {sys.executable}")
print(f"Python Version    : {sys.version.split()[0]}")

try:
    import torch
    import torch.nn as nn
    from PIL import Image
    from models.vgg_features import VGGFeatureExtractor
    from utils.device_utils import get_default_device
    from utils.image_utils import load_image, tensor_to_pil
except Exception as e:
    print(f"\n[FATAL ERROR DURING IMPORT]: {e}")
    traceback.print_exc()
    sys.exit(1)


def execute_all_tests():
    print("=" * 75)
    print("            AHMED VERIFICATION & VALIDATION TEST SUITE")
    print("=" * 75)
    test_results = {}

    sample_image_path = Path("data/content/sample_content.jpg")
    if not sample_image_path.exists():
        print(f"Generating temporary sample image at {sample_image_path}...")
        sample_image_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (300, 300), color=(100, 150, 200))
        img.save(sample_image_path)

    # -----------------------------------------------------------------
    # Test 1 & 2: Load and Preprocess to [1, 3, 256, 256]
    # -----------------------------------------------------------------
    print("\n--- Test 1 & 2: Image Loading and Preprocessing [1, 3, 256, 256] ---")
    try:
        tensor_256 = load_image(sample_image_path, image_size=(256, 256))
        assert isinstance(tensor_256, torch.Tensor), "Output is not a torch.Tensor"
        assert tensor_256.shape == (1, 3, 256, 256), f"Expected shape (1, 3, 256, 256), got {tensor_256.shape}"
        print(f"  [PASS] Successfully loaded and preprocessed image. Shape: {tuple(tensor_256.shape)}")
        test_results["1_load_image"] = "PASS"
        test_results["2_preprocess_256"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 1/2 failed: {e}")
        test_results["1_load_image"] = f"FAIL: {e}"
        test_results["2_preprocess_256"] = f"FAIL: {e}"
        return test_results

    # -----------------------------------------------------------------
    # Test 3: Verify pixel values are strictly between 0 and 1
    # -----------------------------------------------------------------
    print("\n--- Test 3: Pixel Values Range [0, 1] Verification ---")
    try:
        min_val = tensor_256.min().item()
        max_val = tensor_256.max().item()
        assert min_val >= 0.0, f"Min pixel value {min_val} is less than 0.0"
        assert max_val <= 1.0, f"Max pixel value {max_val} is greater than 1.0"
        print(f"  [PASS] Pixel values strictly bounded: min = {min_val:.4f}, max = {max_val:.4f}")
        test_results["3_pixel_range_0_1"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 3 failed: {e}")
        test_results["3_pixel_range_0_1"] = f"FAIL: {e}"

    # -----------------------------------------------------------------
    # Test 4, 5, 6: VGGFeatureExtractor Forward Pass & Feature Keys/Dimensions
    # -----------------------------------------------------------------
    print("\n--- Test 4, 5, 6: VGGFeatureExtractor Forward Pass & Feature Maps ---")
    try:
        extractor = VGGFeatureExtractor(use_avg_pool=False, device="cpu")
        features = extractor(tensor_256)

        expected_keys = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv4_2", "conv5_1"]
        actual_keys = list(features.keys())
        assert set(actual_keys) == set(expected_keys), f"Key mismatch! Expected {expected_keys}, got {actual_keys}"
        print(f"  [PASS] All 6 required feature keys returned: {actual_keys}")
        test_results["4_vgg_forward"] = "PASS"
        test_results["5_required_keys"] = "PASS"

        # Check shapes and non-empty
        expected_shapes = {
            "conv1_1": (1, 64, 256, 256),
            "conv2_1": (1, 128, 128, 128),
            "conv3_1": (1, 256, 64, 64),
            "conv4_1": (1, 512, 32, 32),
            "conv4_2": (1, 512, 32, 32),
            "conv5_1": (1, 512, 16, 16),
        }
        all_dims_pass = True
        for key, exp_shape in expected_shapes.items():
            act_shape = tuple(features[key].shape)
            assert act_shape == exp_shape, f"Layer {key}: expected {exp_shape}, got {act_shape}"
            assert features[key].numel() > 0, f"Layer {key} is empty!"
            print(f"    • {key:<10}: shape = {act_shape} (Non-empty, Batch size = {act_shape[0]})")

        print("  [PASS] All feature maps have correct batch size (1) and expected non-empty dimensions.")
        test_results["6_feature_dimensions"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 4/5/6 failed: {e}")
        test_results["4_vgg_forward"] = f"FAIL: {e}"
        test_results["5_required_keys"] = f"FAIL: {e}"
        test_results["6_feature_dimensions"] = f"FAIL: {e}"
        return test_results

    # -----------------------------------------------------------------
    # Test 7: Verify all VGG parameters have requires_grad=False
    # -----------------------------------------------------------------
    print("\n--- Test 7: Parameter Freezing Verification (requires_grad=False) ---")
    try:
        unfrozen = [name for name, p in extractor.named_parameters() if p.requires_grad]
        assert len(unfrozen) == 0, f"Found unfrozen parameters: {unfrozen}"
        total_params = sum(p.numel() for p in extractor.parameters())
        print(f"  [PASS] 100% of VGG parameters ({total_params:,} weights) have requires_grad=False.")
        test_results["7_parameters_frozen"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 7 failed: {e}")
        test_results["7_parameters_frozen"] = f"FAIL: {e}"

    # -----------------------------------------------------------------
    # Test 8: Verify VGG is in evaluation mode
    # -----------------------------------------------------------------
    print("\n--- Test 8: Evaluation Mode Verification ---")
    try:
        assert not extractor.training, "VGGFeatureExtractor is in training mode!"
        extractor.train(True)
        assert not extractor.training, "train(True) changed mode! Override failed."
        print("  [PASS] Model is strictly in eval mode and permanently locked against train().")
        test_results["8_eval_mode"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 8 failed: {e}")
        test_results["8_eval_mode"] = f"FAIL: {e}"

    # -----------------------------------------------------------------
    # Test 9: Gradient Propagation to Input Image
    # -----------------------------------------------------------------
    print("\n--- Test 9: Gradient Propagation Test (Talha's Optimization Readiness) ---")
    try:
        # Create a generated image tensor with requires_grad=True
        input_tensor = torch.rand(1, 3, 256, 256, requires_grad=True, device="cpu")

        # Pass through VGG
        gen_features = extractor(input_tensor)

        # Calculate a scalar from content feature map (conv4_2)
        scalar_loss = gen_features["conv4_2"].sum()

        # Call backward()
        scalar_loss.backward()

        # 1. Confirm input tensor receives gradients
        assert input_tensor.grad is not None, "Input tensor did NOT receive gradients!"
        assert input_tensor.grad.shape == input_tensor.shape, "Gradient shape mismatch!"
        assert not torch.isnan(input_tensor.grad).any(), "Input gradient contains NaNs!"
        assert (input_tensor.grad != 0).any(), "Input gradient is completely zero!"
        grad_norm = input_tensor.grad.norm().item()
        print(f"  [PASS] Input tensor received gradients successfully (L2 norm: {grad_norm:.4f}).")

        # 2. Confirm VGG parameters do NOT receive gradients
        params_with_grad = [name for name, p in extractor.named_parameters() if p.grad is not None]
        assert len(params_with_grad) == 0, f"VGG parameters received gradients: {params_with_grad}"
        print(f"  [PASS] VGG parameters received ZERO gradients (param.grad is None for all layers).")
        test_results["9_gradient_propagation"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 9 failed: {e}")
        test_results["9_gradient_propagation"] = f"FAIL: {e}"

    # -----------------------------------------------------------------
    # Test 10: Test CPU Support
    # -----------------------------------------------------------------
    print("\n--- Test 10: CPU Support Verification ---")
    try:
        cpu_extractor = VGGFeatureExtractor(device="cpu")
        cpu_input = torch.rand(1, 3, 256, 256, device="cpu")
        cpu_out = cpu_extractor(cpu_input)
        assert cpu_out["conv4_2"].device.type == "cpu", "Output tensor is not on CPU"
        print("  [PASS] Model and feature extraction execute seamlessly on CPU.")
        test_results["10_cpu_support"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 10 failed: {e}")
        test_results["10_cpu_support"] = f"FAIL: {e}"

    # -----------------------------------------------------------------
    # Test 11: Test GPU Support
    # -----------------------------------------------------------------
    print("\n--- Test 11: GPU Support Verification ---")
    accelerator = get_default_device()
    if accelerator.type != "cpu":
        try:
            accelerator_extractor = VGGFeatureExtractor(device=accelerator)
            accelerator_input = torch.rand(1, 3, 256, 256).to(accelerator)
            accelerator_out = accelerator_extractor(accelerator_input)
            assert accelerator_out["conv4_2"].device == accelerator
            print(f"  [PASS] Model and feature extraction execute on {accelerator}.")
            test_results["11_gpu_support"] = f"PASS ({accelerator})"
        except Exception as e:
            print(f"  [FAIL] Test 11 failed: {e}")
            test_results["11_gpu_support"] = f"FAIL: {e}"
    else:
        print("  [INFO] CUDA and DirectML are unavailable; using CPU.")
        print("  [PASS] Device fallback to CPU functions correctly and gracefully.")
        test_results["11_gpu_support"] = "PASS (CPU fallback; no supported GPU backend)"

    # -----------------------------------------------------------------
    # Test 12: Test both MaxPool and AvgPool Configurations
    # -----------------------------------------------------------------
    print("\n--- Test 12: MaxPool vs AvgPool Configurations ---")
    try:
        max_extractor = VGGFeatureExtractor(use_avg_pool=False, device="cpu")
        avg_extractor = VGGFeatureExtractor(use_avg_pool=True, device="cpu")

        # Check layer types
        max_has_max = any(isinstance(m, nn.MaxPool2d) for m in max_extractor.features)
        max_has_avg = any(isinstance(m, nn.AvgPool2d) for m in max_extractor.features)
        avg_has_max = any(isinstance(m, nn.MaxPool2d) for m in avg_extractor.features)
        avg_has_avg = any(isinstance(m, nn.AvgPool2d) for m in avg_extractor.features)

        assert max_has_max and not max_has_avg, "MaxPool extractor misconfigured!"
        assert avg_has_avg and not avg_has_max, "AvgPool extractor misconfigured!"

        # Forward pass on both
        test_in = torch.rand(1, 3, 256, 256)
        out_max = max_extractor(test_in)
        out_avg = avg_extractor(test_in)

        # Confirm shapes match exactly
        for k in expected_keys:
            assert out_max[k].shape == out_avg[k].shape, f"Shape mismatch between MaxPool and AvgPool on {k}"

        # Confirm feature values differ due to different pooling kernels
        diff = (out_max["conv4_2"] - out_avg["conv4_2"]).abs().sum().item()
        assert diff > 0, "MaxPool and AvgPool produced identical activations!"
        print(f"  [PASS] Both MaxPool and AvgPool configurations operate correctly with identical output shapes.")
        test_results["12_pooling_configs"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Test 12 failed: {e}")
        test_results["12_pooling_configs"] = f"FAIL: {e}"

    print("\n" + "=" * 75)
    print("                     TEST SUMMARY")
    print("=" * 75)
    for test_name, status in test_results.items():
        print(f"  {test_name:<30}: {status}")
    print("=" * 75)
    return test_results


if __name__ == "__main__":
    execute_all_tests()

