"""Read-only SHA-256 verification helpers for ``data/raw/`` artifacts."""

import hashlib
from pathlib import Path


def compute_sha256(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256sums(sums_path: Path) -> dict[str, str]:
    """Parse a ``SHA256SUMS`` file into ``{posix_relative_path: hex_digest}``."""
    entries: dict[str, str] = {}
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = raw_line.split("  ", maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS entry on line {line_no}: {raw_line!r}")
        expected_hash, rel_path = parts
        expected_hash = expected_hash.strip().lower()
        if len(expected_hash) != 64 or any(ch not in "0123456789abcdef" for ch in expected_hash):
            raise ValueError(f"Invalid SHA-256 digest on line {line_no}: {expected_hash!r}")
        if not rel_path or Path(rel_path).is_absolute():
            raise ValueError(f"Invalid relative path on line {line_no}: {rel_path!r}")
        if rel_path in entries:
            raise ValueError(f"Duplicate path in SHA256SUMS on line {line_no}: {rel_path!r}")
        entries[rel_path] = expected_hash
    if not entries:
        raise ValueError(f"No checksum entries found in {sums_path}")
    return entries


def verify_raw_checksums(raw_dir: Path, sums_filename: str = "SHA256SUMS") -> dict[str, str]:
    """Verify every file in ``raw_dir`` against ``sums_filename`` and return verified digests."""
    resolved_raw = raw_dir.resolve()
    sums_path = resolved_raw / sums_filename
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing checksum file: {sums_path}")

    expected = parse_sha256sums(sums_path)
    actual: dict[str, str] = {}
    for candidate in sorted(resolved_raw.rglob("*")):
        if candidate.is_file() and candidate != sums_path:
            rel = candidate.relative_to(resolved_raw).as_posix()
            actual[rel] = compute_sha256(candidate)

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(
            f"Raw inventory mismatch (missing={missing}, extra={extra})."
        )

    mismatched = [rel for rel, digest in expected.items() if actual[rel] != digest]
    if mismatched:
        raise ValueError(f"SHA-256 mismatch for raw files: {mismatched}")

    return actual
