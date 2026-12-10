"""Tests for read-only SHA-256 verification of raw artifacts."""

import hashlib
from pathlib import Path

import pytest

from octtrust.integrity import compute_sha256, parse_sha256sums, verify_raw_checksums

EXPECTED_KEPT_MANIFEST_SHA256 = (
    "d09e38c2043e12468c2a488fc34fa4c321ef03200c33da59fc21514b8f8ac695"
)


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    payload = b"octtrust-sha256-check\n"
    sample.write_bytes(payload)
    assert compute_sha256(sample) == hashlib.sha256(payload).hexdigest()


def test_parse_sha256sums_valid_and_invalid(tmp_path: Path) -> None:
    digest = "a" * 64
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{digest}  sub/file.txt\n\n", encoding="utf-8")
    assert parse_sha256sums(sums) == {"sub/file.txt": digest}

    bad_format = tmp_path / "BAD1"
    bad_format.write_text("not-a-valid-line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed SHA256SUMS entry"):
        parse_sha256sums(bad_format)

    bad_digest = tmp_path / "BAD2"
    bad_digest.write_text("1234  sub/file.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
        parse_sha256sums(bad_digest)

    dup_path = tmp_path / "BAD3"
    dup_path.write_text(f"{digest}  a.txt\n{digest}  a.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate path"):
        parse_sha256sums(dup_path)

    empty = tmp_path / "EMPTY"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No checksum entries"):
        parse_sha256sums(empty)


def test_verify_raw_checksums_detects_tampering_missing_and_extra(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    nested = raw / "bundle"
    nested.mkdir(parents=True)
    file_a = nested / "a.txt"
    file_a.write_bytes(b"alpha")
    digest_a = compute_sha256(file_a)
    (raw / "SHA256SUMS").write_text(f"{digest_a}  bundle/a.txt\n", encoding="utf-8")

    verified = verify_raw_checksums(raw)
    assert verified == {"bundle/a.txt": digest_a}

    extra = nested / "extra.txt"
    extra.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Raw inventory mismatch"):
        verify_raw_checksums(raw)
    extra.unlink()

    file_a.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_raw_checksums(raw)

    file_a.unlink()
    with pytest.raises(ValueError, match="Raw inventory mismatch"):
        verify_raw_checksums(raw)


def test_verify_raw_checksums_missing_sums_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_raw_checksums(tmp_path)


def test_data_raw_matches_sha256sums_and_kept_manifest() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = repo_root / "data" / "raw"
    verified = verify_raw_checksums(raw_dir)
    assert len(verified) == 20
    assert (
        verified["20261122_003514_875687/kept_manifest.json"]
        == EXPECTED_KEPT_MANIFEST_SHA256
    )
