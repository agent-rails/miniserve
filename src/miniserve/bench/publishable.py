import re
from pathlib import Path

LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    "ipv4 address": re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"),
    "home directory": re.compile(r"/(?:home|Users|root)/"),
    "gpu uuid": re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE),
    "pci bus id": re.compile(r"\b[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]\b", re.IGNORECASE),
    "hugging face token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "ssh key": re.compile(r"ssh-(?:rsa|ed25519) AAAA|BEGIN [A-Z ]*PRIVATE KEY"),
}


def find_leaks(text: str, forbidden: tuple[str, ...]) -> list[str]:
    empty = [literal for literal in forbidden if not literal.strip()]
    if empty:
        raise ValueError("forbidden literals must not be empty")
    found = [name for name, pattern in LEAK_PATTERNS.items() if pattern.search(text)]
    lowered = text.lower()
    found.extend(f"forbidden literal {literal!r}" for literal in forbidden if literal.lower() in lowered)
    return found


def scan_tree(root: Path, forbidden: tuple[str, ...]) -> dict[str, list[str]]:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"{root} holds no files to check")
    leaks: dict[str, list[str]] = {}
    for path in files:
        found = find_leaks(path.read_text(), forbidden)
        if found:
            leaks[str(path.relative_to(root))] = found
    return leaks
