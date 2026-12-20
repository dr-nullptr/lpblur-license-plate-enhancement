"""Step 1 - Download and extract the LPBlur dataset from Google Drive.

Usage:  python scripts/01_download_dataset.py
If the automatic download fails, download the archive manually from
https://github.com/haoyGONG/LPDGAN (Google Drive link in the README)
and place it in data/raw/ - this script will then only extract it.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpe.config import load_config  # noqa: E402

GDRIVE_ID = "1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S"


def main() -> None:
    cfg = load_config()
    raw = Path(cfg["paths"]["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)

    archives = [p for p in raw.iterdir() if p.suffix.lower() in {".zip", ".rar", ".7z", ".tar", ".gz"}]
    if not archives:
        import gdown

        print("Downloading LPBlur from Google Drive ...")
        out = gdown.download(id=GDRIVE_ID, output=str(raw) + "/", quiet=False)
        if out is None:
            sys.exit("Download failed - please download the archive manually into data/raw/")
        archives = [Path(out)]

    for arc in archives:
        if arc.suffix.lower() == ".zip":
            print(f"Extracting {arc.name} ...")
            with zipfile.ZipFile(arc) as zf:
                zf.extractall(raw)
        else:
            print(f"Archive {arc.name} is not a .zip - extract it manually into {raw}")
    print("Done.")


if __name__ == "__main__":
    main()
