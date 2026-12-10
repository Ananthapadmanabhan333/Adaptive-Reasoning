"""Device resolution supporting CUDA acceleration with deterministic CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

DevicePreference = Literal["auto", "cuda", "cpu"]


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware execution metadata logged with each experimental run."""

    device: torch.device
    device_type: str
    cuda_available: bool
    device_name: str


def resolve_device(preference: DevicePreference = "auto") -> DeviceInfo:
    """Resolve PyTorch execution device with graceful CPU fallback.

    Args:
        preference: Desired device mode ("auto", "cuda", or "cpu").

    Returns:
        DeviceInfo containing the resolved torch.device and hardware description.
    """
    cuda_avail = torch.cuda.is_available()

    if preference == "cuda":
        if cuda_avail:
            dev = torch.device("cuda")
            name = torch.cuda.get_device_name(0)
            return DeviceInfo(device=dev, device_type="cuda", cuda_available=True, device_name=name)
        dev = torch.device("cpu")
        return DeviceInfo(
            device=dev,
            device_type="cpu",
            cuda_available=False,
            device_name="CPU (CUDA requested but unavailable; fell back to CPU)",
        )

    if preference == "cpu":
        return DeviceInfo(
            device=torch.device("cpu"),
            device_type="cpu",
            cuda_available=cuda_avail,
            device_name="CPU",
        )

    # preference == "auto"
    if cuda_avail:
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        return DeviceInfo(device=dev, device_type="cuda", cuda_available=True, device_name=name)

    return DeviceInfo(
        device=torch.device("cpu"),
        device_type="cpu",
        cuda_available=False,
        device_name="CPU",
    )
