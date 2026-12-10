import pytest

from miniserve.bench.publishable import find_leaks, scan_tree

CLEAN = '{"accelerator": "NVIDIA L4", "torch": "2.14.0", "cuda": "12.8", "step_ms": [4.25, 4.31], "ts": 1024.5}'


def test_clean_results_pass():
    assert find_leaks(CLEAN, ("gpu-box-7",)) == []


@pytest.mark.parametrize(
    ("text", "leak"),
    [
        ("connected from 203.0.113.9", "ipv4 address"),
        ("File /home/ubuntu/miniserve/run.py", "home directory"),
        ("/root/.cache/huggingface", "home directory"),
        ("GPU-3f2a9c1e-7b4d-4e2a-9c1f-0a1b2c3d4e5f", "gpu uuid"),
        ("00000000:00:04.0", "pci bus id"),
        ("hf_" + "a1B2" * 8, "hugging face token"),
        ("ssh-ed25519 AAAAC3Nza", "ssh key"),
        ('{"host_name": "GPU-Box-7"}', "forbidden literal 'gpu-box-7'"),
    ],
)
def test_each_identifying_string_is_reported(text, leak):
    assert leak in find_leaks(text, ("gpu-box-7",))


def test_version_numbers_are_not_addresses():
    assert find_leaks("torch 2.14.0 vllm 0.35.0 z3 4.15.4.0.1", ("x-host",)) == []


def test_empty_forbidden_literal_is_rejected():
    with pytest.raises(ValueError):
        find_leaks(CLEAN, ("",))


def test_scan_reports_only_the_leaking_file(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "ok.jsonl").write_text(CLEAN)
    (tmp_path / "sub" / "trace.json").write_text('{"path": "/home/ubuntu/out"}')
    assert scan_tree(tmp_path, ("gpu-box-7",)) == {"sub/trace.json": ["home directory"]}


def test_scan_of_an_empty_tree_is_refused(tmp_path):
    with pytest.raises(ValueError):
        scan_tree(tmp_path, ("gpu-box-7",))
