"""Download the UCI Bike Sharing dataset and place hour.csv in data/raw/.

Usage (from the repo root):
    python scripts/download_data.py

Source: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5W894
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
EXPECTED_ROWS = 17_379  # data rows, excluding header
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "hour.csv"


def main() -> int:
    if DEST.exists():
        print(f"Already present: {DEST}")
        return 0

    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = resp.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        content = zf.read("hour.csv")

    n_rows = content.count(b"\n") - 1
    if n_rows != EXPECTED_ROWS:
        print(f"WARNING: expected {EXPECTED_ROWS} rows, got {n_rows}", file=sys.stderr)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(content)
    print(f"Saved {n_rows} rows to {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
