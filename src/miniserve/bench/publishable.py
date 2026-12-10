import re
from pathlib import Path

LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    "ipv4 address": re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"),
    "ipv6 address": re.compile(
        r"(?<![0-9a-z_:.])(?:(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}"
        r"|(?=[0-9a-f:]{0,38}::)(?:[0-9a-f]{0,4}:){3,7}[0-9a-f]{0,4})(?![0-9a-z_:])",
        re.IGNORECASE,
    ),
    "mac address": re.compile(r"(?<![0-9a-f:])(?:[0-9a-f]{2}:){5}[0-9a-f]{2}(?![0-9a-f:])", re.IGNORECASE),
    "home directory": re.compile(r"/(?:home|Users|root)\\?/|~/"),
    "gpu uuid": re.compile(r"(?:GPU|MIG)-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE),
    "pci bus id": re.compile(r"\b[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]\b", re.IGNORECASE),
    "hugging face token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "ssh key": re.compile(
        r"(?:ssh-(?:rsa|dss|ed25519)|ecdsa-sha2-[a-z0-9]+|sk-[a-z0-9-]+@openssh\.com) AAAA|BEGIN [A-Z ]*PRIVATE KEY"
    ),
}


def find_leaks(text: str, forbidden: tuple[str, ...]) -> list[str]:
    empty = [literal for literal in forbidden if not literal.strip()]
    if empty:
        raise ValueError("forbidden literals must not be empty")
    found = [name for name, pattern in LEAK_PATTERNS.items() if pattern.search(text)]
    lowered = text.lower()
    found.extend(
        f"forbidden literal {literal!r}"
        for literal in forbidden
        if re.search(rf"(?<![a-z0-9]){re.escape(literal.lower())}(?![a-z0-9])", lowered)
    )
    return found


def find_content_leaks(path: Path, forbidden: tuple[str, ...]) -> list[str]:
    content = path.read_bytes()
    if b"\x00" in content:
        return ["binary content"]
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return ["not utf-8 text"]
    return find_leaks(text, forbidden)


def scan_tree(root: Path, forbidden: tuple[str, ...]) -> dict[str, list[str]]:
    leaks: dict[str, list[str]] = {}
    files = 0
    for path in sorted(root.rglob("*")):
        name = str(path.relative_to(root))
        if path.is_symlink():
            found = ["symbolic link"]
        elif path.is_dir():
            found = find_leaks(name, forbidden)
        elif not path.is_file():
            found = ["not a regular file"]
        else:
            files += 1
            found = find_leaks(name, forbidden) + find_content_leaks(path, forbidden)
        if found:
            leaks[name] = found
    if not files:
        raise ValueError(f"{root} holds no files to check")
    return leaks
