#!/usr/bin/env python3
"""Download the Fluorescence Microscopy Denoising (FMD) dataset.

Source: Zhang et al., "A Poisson-Gaussian Denoising Dataset with Real
Fluorescence Microscopy Images", CVPR 2019.
https://github.com/yinhaoz/denoising-fluorescence

Requirements: Python 3.9+ only (standard library, no pip installs).
Disk space: ~9 GB for everything (~3.3 GB confocal, ~3.1 GB two-photon,
~2.2 GB widefield), plus ~850 MB free for one archive while it downloads.

Usage:
    python download_dataset.py                       # all three microscopes
    python download_dataset.py confocal              # just one
    python download_dataset.py twophoton widefield   # any combination
    python download_dataset.py --out D:/fmd          # somewhere else

Resulting layout (default: next to this script):
    confocal/   Confocal_BPAE_B, Confocal_BPAE_G, Confocal_BPAE_R,
                Confocal_FISH, Confocal_MICE, test_mix
    twophoton/  TwoPhoton_BPAE_B, TwoPhoton_BPAE_G, TwoPhoton_BPAE_R,
                TwoPhoton_MICE, test_mix
    widefield/  WideField_BPAE_B, WideField_BPAE_G, WideField_BPAE_R, test_mix

Each set contains raw/ (noisy), gt/ (ground truth, average of 50 frames) and
avg2/ avg4/ avg8/ avg16/ (partially averaged) subfolders, each split into
numbered field-of-view folders 1..20 with 50 PNGs apiece. test_mix is the
official held-out test set, split here so each microscope gets its own images.

Already-downloaded sets are skipped, so it is safe to re-run after a failure.
"""

import sys

if sys.version_info < (3, 9):
    sys.exit("Python 3.9 or newer is required (you have %s)" % sys.version.split()[0])

import argparse
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

# Google Drive file IDs, taken from denoising-fluorescence/denoising/download_dataset.sh
DATASETS = {
    "confocal": {
        "Confocal_BPAE_B": "1juaumcGn5QlFRXRQyrqfbZBhF7oX__iW",
        "Confocal_BPAE_G": "1Zofz11VmI1JfRIMF7rq40RVjpzM6A9vg",
        "Confocal_BPAE_R": "1QoD_vMvFdFg7yREfen3t-SGLFcnLg9YQ",
        "Confocal_FISH": "1SxmsythWfxnfKJfGWpT_7Adebi8jUK98",
        "Confocal_MICE": "11aflcrcatFRkv7EabjWjdlpT0DYRbUDZ",
    },
    "twophoton": {
        "TwoPhoton_BPAE_B": "1yVD_H_ZfNNSma5vtHZM_DTnSv1Bo1tfk",
        "TwoPhoton_BPAE_G": "125nqTfQQG1-YVUs256b2vTwt4aUNCgBt",
        "TwoPhoton_BPAE_R": "1rwxG6LYcKeiBKNT3Oq9lvwKu8mV3rz9P",
        "TwoPhoton_MICE": "1lhsFAlXsXk26yqHzT0_-3R8MUb7G0NVa",
    },
    "widefield": {
        "WideField_BPAE_B": "19rl8zFzfXIZ2drgodCGutLPLzL4kJq6d",
        "WideField_BPAE_G": "1H67O6GqIkIlQSX-n0vfMWGPwmd4zOHQr",
        "WideField_BPAE_R": "19HXb2Ftrb-M7Lr9ZlHWMcnNT0Sbu85YL",
    },
}
TEST_MIX_ID = "13bAS6Ipuk2xZkF99FTdanJ3fenvA3QDj"
# test_mix filenames start with these prefixes, e.g. Confocal_BPAE_B_1.png
TEST_MIX_PREFIX = {"confocal": "Confocal_", "twophoton": "TwoPhoton_", "widefield": "WideField_"}

DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
RETRIES = 3


def download(file_id, dest):
    """Stream a Google Drive file to dest, printing progress."""
    req = urllib.request.Request(DRIVE_URL.format(file_id), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        if "text/html" in resp.headers.get("Content-Type", ""):
            raise RuntimeError("Google Drive returned a web page instead of the file "
                               "(quota exceeded or link changed); try again later")
        total = int(resp.headers.get("Content-Length", 0))
        done, start = 0, time.time()
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            rate = done / max(time.time() - start, 1e-6) / 1e6
            pct = f"{100 * done / total:5.1f}%" if total else ""
            print(f"\r    {done / 1e6:7.0f} MB {pct}  {rate:5.1f} MB/s", end="", flush=True)
        print()
    if total and done != total:
        raise RuntimeError(f"incomplete download ({done} of {total} bytes)")


def extract(tar_path, dest):
    """Extract a tar archive, refusing any member that would escape dest."""
    dest = dest.resolve()
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if not (dest / m.name).resolve().is_relative_to(dest) or m.issym() or m.islnk():
                raise RuntimeError(f"unsafe path in archive: {m.name}")
        if hasattr(tarfile, "data_filter"):  # Python 3.12+ (and security backports)
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


def fetch(name, file_id, dest, tmp):
    """Download and extract one set into dest/<name>, retrying on failure."""
    tar_path = tmp / f"{name}.tar"
    for attempt in range(1, RETRIES + 1):
        try:
            print(f"  downloading {name}" + (f" (attempt {attempt})" if attempt > 1 else ""))
            download(file_id, tar_path)
            print(f"  extracting {name}")
            extract(tar_path, dest)
            if not (dest / name).is_dir():
                raise RuntimeError(f"archive did not contain a {name}/ folder")
            return
        except Exception as e:
            print(f"  failed: {e}")
            if attempt == RETRIES:
                raise
            time.sleep(5)
        finally:
            tar_path.unlink(missing_ok=True)


def remove_junk(root):
    # The archives were made on Windows and include desktop.ini files.
    for p in root.rglob("desktop.ini"):
        p.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("microscopes", nargs="*", metavar="microscope",
                        help="confocal, twophoton and/or widefield (default: all)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="where to put the dataset folders (default: this script's folder)")
    args = parser.parse_args()

    microscopes = [m.lower() for m in args.microscopes] or list(DATASETS)
    unknown = set(microscopes) - set(DATASETS)
    if unknown:
        parser.error(f"unknown microscope(s): {', '.join(sorted(unknown))} (choose from {', '.join(DATASETS)})")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    needed = sum(1 for m in microscopes for n in DATASETS[m] if not (out / m / n).is_dir())
    free_gb = shutil.disk_usage(out).free / 1e9
    print(f"Output: {out}  ({needed} set(s) to download, {free_gb:.0f} GB free)")
    if needed and free_gb < needed * 0.85 + 1:
        sys.exit(f"Not enough disk space: need roughly {needed * 0.85 + 1:.0f} GB")

    with tempfile.TemporaryDirectory(dir=out, prefix=".fmd_download_") as tmp:
        tmp = Path(tmp)

        for m in microscopes:
            print(f"\n== {m} ==")
            (out / m).mkdir(exist_ok=True)
            for name, file_id in DATASETS[m].items():
                if (out / m / name).is_dir():
                    print(f"  {name} already present, skipping")
                    continue
                fetch(name, file_id, out / m, tmp)
                remove_junk(out / m / name)

        # One shared test archive, split by filename prefix into each microscope folder.
        missing = [m for m in microscopes if not (out / m / "test_mix").is_dir()]
        if missing:
            print("\n== test_mix ==")
            fetch("test_mix", TEST_MIX_ID, tmp, tmp)
            src = tmp / "test_mix"
            for m in missing:
                for sub in sorted(p for p in src.iterdir() if p.is_dir()):
                    target = out / m / "test_mix" / sub.name
                    target.mkdir(parents=True, exist_ok=True)
                    for png in sub.glob(TEST_MIX_PREFIX[m] + "*.png"):
                        shutil.copy2(png, target / png.name)
                print(f"  {m}/test_mix: {len(list((out / m / 'test_mix' / 'raw').glob('*.png')))} raw test images")
        else:
            print("\ntest_mix already present, skipping")

    print("\nDone.")


if __name__ == "__main__":
    main()
