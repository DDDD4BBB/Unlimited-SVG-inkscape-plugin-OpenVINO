"""Fetch only the pinned inference files. Verify before publishing each file."""
import hashlib
from pathlib import Path

import requests

from infer_hf import MODEL, SNAPSHOT


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, expected in SNAPSHOT["sha256"].items():
        target = MODEL / name
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"Existing file differs: {target}")
            continue
        url = f"https://huggingface.co/baidu/Unlimited-SVG/resolve/{SNAPSHOT['revision']}/{name}"
        print(name, flush=True)
        temp = target.with_suffix(target.suffix + ".part")
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        if digest(temp) != expected:
            raise ValueError(f"Checksum mismatch: {temp}")
        temp.rename(target)


if __name__ == "__main__":
    main()
