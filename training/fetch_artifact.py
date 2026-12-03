"""Fetch a checksum-verified DA4 release artifact before starting inference."""
import hashlib
import os
from pathlib import Path
import urllib.request
from urllib.parse import urlsplit


def main():
    url = os.getenv("MODEL_ARTIFACT_URL", "").strip()
    if not url:
        return
    expected = os.getenv("MODEL_ARTIFACT_SHA256", "").strip().lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise RuntimeError("MODEL_ARTIFACT_SHA256 must identify the selected release.")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "github.com" or not parsed.path.startswith(
        "/Kazuo2810/DA4-movie-recommendation/releases/download/"
    ):
        raise RuntimeError("Artifact URL must reference a DA4 GitHub release.")
    target = Path(os.getenv("MODEL_ARTIFACT_PATH", "/tmp/da4-model.joblib"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read(100 * 1024 * 1024 + 1)
    if len(payload) > 100 * 1024 * 1024 or hashlib.sha256(payload).hexdigest() != expected:
        raise RuntimeError("Artifact size or checksum validation failed.")
    temporary = target.with_suffix(".download")
    temporary.write_bytes(payload)
    temporary.replace(target)


if __name__ == "__main__":
    main()
