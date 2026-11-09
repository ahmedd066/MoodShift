"""Compute-device selection for CUDA, DirectML, and CPU."""

import torch


def get_default_device() -> torch.device:
    """Prefer CUDA, then DirectML, and fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    try:
        import torch_directml

        return torch_directml.device()
    except (ImportError, OSError, RuntimeError):
        return torch.device("cpu")