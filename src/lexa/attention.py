"""Attention implementation check.

``flash_attention_2`` (used by every reported run) means the external Dao-AILab
``flash-attn`` package, pinned to the version below.
"""
import importlib.metadata as metadata

import torch

FLASH_ATTN_VERSION = "2.8.3"
IMPLEMENTATIONS = ("eager", "sdpa", "flash_attention_2")


def validate_attention_implementation(implementation, device):
    """Reject unavailable requested execution paths before model construction."""
    if implementation not in IMPLEMENTATIONS:
        raise ValueError("attention_implementation must be eager, sdpa, or flash_attention_2")
    if implementation != "flash_attention_2":
        return
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("flash_attention_2 requires a visible CUDA device")
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("flash_attention_2 BF16 requires an Ampere-or-newer CUDA GPU")
    try:
        version = metadata.version("flash-attn")
    except metadata.PackageNotFoundError:
        raise RuntimeError(f"flash-attn=={FLASH_ATTN_VERSION} is required") from None
    if version != FLASH_ATTN_VERSION:
        raise RuntimeError(f"flash-attn=={FLASH_ATTN_VERSION} is required; found {version}")
