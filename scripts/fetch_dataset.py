from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path


DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "vivek468/superstore-dataset-final"
)
CSV_NAME = "Sample - Superstore.csv"
CSV_SHA256 = "58fb59c63089e564d835e4aabe19d371757de1137a5bf1888243ae386c4b7a97"
OUTPUT_PATH = Path("data") / CSV_NAME


def fetch_dataset(output_path: Path = OUTPUT_PATH) -> Path:
    request = urllib.request.Request(
        DOWNLOAD_URL, headers={"User-Agent": "donation-forecasting-research/0.1"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = response.read()

    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        try:
            content = bundle.read(CSV_NAME)
        except KeyError as exc:
            raise ValueError(f"Expected {CSV_NAME!r} in the Kaggle archive") from exc

    actual_hash = hashlib.sha256(content).hexdigest()
    if actual_hash != CSV_SHA256:
        raise ValueError(
            f"Dataset checksum mismatch: expected {CSV_SHA256}, got {actual_hash}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(content)
    return output_path


if __name__ == "__main__":
    print(f"Saved verified source dataset to {fetch_dataset()}")
