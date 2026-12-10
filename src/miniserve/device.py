import platform
import subprocess

import torch

DEVICE_NAMES = ("cpu", "mps", "cuda")


def open_device(name: str) -> torch.device:
    if name not in DEVICE_NAMES:
        raise ValueError(f"unsupported device {name!r}")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("mps unavailable")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda unavailable")
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def release_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def describe_hardware(device: torch.device) -> dict[str, str]:
    if device.type == "cuda":
        return {
            "accelerator": torch.cuda.get_device_name(device),
            "cuda": str(torch.version.cuda),
            "host": platform.platform(),
        }
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return {"accelerator": chip, "host": platform.platform()}
    return {"accelerator": platform.processor(), "host": platform.platform()}
