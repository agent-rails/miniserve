import pytest
import torch

from miniserve.device import describe_hardware, open_device, release_cache, synchronize


def test_open_cpu_device():
    assert open_device("cpu") == torch.device("cpu")


def test_unsupported_device_name_fails_fast():
    with pytest.raises(ValueError):
        open_device("tpu")


def test_unavailable_cuda_fails_fast(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        open_device("cuda")


def test_unavailable_mps_fails_fast(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        open_device("mps")


def test_cuda_synchronize_and_release_reach_the_backend(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(f"sync:{device}"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("release"))
    device = torch.device("cuda")
    synchronize(device)
    release_cache(device)
    assert calls == ["sync:cuda", "release"]


def test_cpu_synchronize_and_release_touch_no_backend(monkeypatch):
    def fail(*_args: object) -> None:
        raise AssertionError("backend called for cpu")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    monkeypatch.setattr(torch.cuda, "empty_cache", fail)
    monkeypatch.setattr(torch.mps, "synchronize", fail)
    monkeypatch.setattr(torch.mps, "empty_cache", fail)
    synchronize(torch.device("cpu"))
    release_cache(torch.device("cpu"))


def test_describe_hardware_names_the_accelerator():
    described = describe_hardware(torch.device("cpu"))
    assert described["accelerator"]
    assert described["host"]
