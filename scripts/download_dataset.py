"""Download the CICIDS2017 "MachineLearningCSV" flow files.

Official source (registration form required):
    https://www.unb.ca/cic/datasets/ids-2017.html  -> MachineLearningCSV.zip

The official link redirects to a registration form, so automated download uses
the public Hugging Face mirror `c01dsnap/CIC-IDS2017`, which hosts the same 8
CSV files. Each file is verified against the SHA-256 recorded by the mirror's
Git-LFS pointer. If you downloaded MachineLearningCSV.zip manually, run:

    python scripts/download_dataset.py --zip path/to/MachineLearningCSV.zip

Files are stored in $NIDS_DATA_DIR/raw (default: ~/nids-data/raw).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

MIRROR = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/"
FILES = {
    "Monday-WorkingHours.pcap_ISCX.csv": "852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851",
    "Wednesday-workingHours.pcap_ISCX.csv": "893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee",
}


def data_dir() -> Path:
    return Path(os.environ.get("NIDS_DATA_DIR", Path.home() / "nids-data"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, expected: str, dest: Path) -> None:
    target = dest / name
    if target.exists() and sha256(target) == expected:
        print(f"[ok]   {name} already present")
        return
    tmp = target.with_suffix(".part")
    print(f"[get]  {name}")
    with urllib.request.urlopen(MIRROR + name, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    digest = sha256(tmp)
    if digest != expected:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {name}: {digest}")
    tmp.replace(target)
    print(f"[ok]   {name} verified")


def import_zip(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            base = Path(member).name
            if base.endswith(".csv"):
                (dest / base).write_bytes(z.read(member))
                print(f"[unzip] {base}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", type=Path, help="import a manually downloaded MachineLearningCSV.zip")
    args = p.parse_args()
    dest = data_dir() / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    if args.zip:
        import_zip(args.zip, dest)
    else:
        for name, digest in FILES.items():
            download(name, digest, dest)
    print(f"Dataset ready in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
