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
        ("gpu-box-7.internal.example", "forbidden literal 'gpu-box-7'"),
        ("2001:db8:85a3:0:0:8a2e:370:7334", "ipv6 address"),
        ("fe80::42:acff:fe11:2%eth0", "ipv6 address"),
        ("42:01:0a:80:00:02", "mac address"),
        ("MIG-3f2a9c1e-7b4d-4e2a-9c1f-0a1b2c3d4e5f", "gpu uuid"),
        ("ecdsa-sha2-nistp256 AAAAE2VjZHNh", "ssh key"),
        ("sk-ssh-ed25519@openssh.com AAAAGnNr", "ssh key"),
        ('{"path": "\\/home\\/ubuntu\\/out"}', "home directory"),
        ("~/.cache/huggingface", "home directory"),
    ],
)
def test_each_identifying_string_is_reported(text, leak):
    assert leak in find_leaks(text, ("gpu-box-7",))


def test_version_numbers_are_not_addresses():
    assert find_leaks("torch 2.14.0 vllm 0.35.0 z3 4.15.4.0.1", ("x-host",)) == []


def test_timestamps_and_operator_names_are_not_addresses():
    assert find_leaks("2026/12/10 14:03:22.123, aten::add std::abs c10::cuda", ("x-host",)) == []


def test_a_short_forbidden_literal_matches_whole_words_only():
    assert find_leaks("info for format", ("fo",)) == []
    assert find_leaks("/mnt/data/fo/out", ("fo",)) == ["forbidden literal 'fo'"]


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


def test_scan_reports_a_symbolic_link(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.json").write_text('{"path": "/home/ubuntu/out"}')
    results = tmp_path / "results"
    results.mkdir()
    (results / "ok.jsonl").write_text(CLEAN)
    (results / "linked").symlink_to(outside, target_is_directory=True)
    assert scan_tree(results, ("gpu-box-7",)) == {"linked": ["symbolic link"]}


def test_scan_reports_an_identifying_file_name(tmp_path):
    (tmp_path / "gpu-box-7-rep0.jsonl").write_text(CLEAN)
    assert scan_tree(tmp_path, ("gpu-box-7",)) == {"gpu-box-7-rep0.jsonl": ["forbidden literal 'gpu-box-7'"]}


@pytest.mark.parametrize(
    ("content", "leak"),
    [
        ("/home/ubuntu gpu-box-7".encode("utf-16-le"), "binary content"),
        ("caf\u00e9 /home/ubuntu".encode("latin-1"), "not utf-8 text"),
    ],
)
def test_scan_reports_a_file_it_cannot_read_as_text(tmp_path, content, leak):
    (tmp_path / "odd.bin").write_bytes(content)
    assert scan_tree(tmp_path, ("gpu-box-7",)) == {"odd.bin": [leak]}
