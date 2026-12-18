"""Restore only the 60 reference frames, using the Zenodo record or a local download."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent / "research"
URL = "https://zenodo.org/api/records/23320090/files/{}%20Series.zip/content"
ARCHIVES = {"HH":"18c13c2049b63f5d8c6fabeb5c5551f9", "CC":"925ad3c3d594c9c47ab694e4c5a728b2"}

def check(path, digest, algorithm="sha256"):
    with path.open("rb") as f:
        if hashlib.file_digest(f, algorithm).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch. Check the original download or move aside {path}.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="folder with the original HH Series.zip and CC Series.zip")
    args = parser.parse_args()
    hashes = {}
    for line in (ROOT/"raw.sha256").read_text().splitlines():
        sha, name = line.split(None, 1)
        p = ROOT / name
        if p.parent not in (ROOT/"raw"/"HH", ROOT/"raw"/"CC") or p.suffix != ".ibw":
            raise SystemExit("Invalid data manifest.")
        hashes[p] = sha
    if len(hashes) != 60:
        raise SystemExit("Expected exactly 60 source frames.")
    for series, md5 in ARCHIVES.items():
        dest = ROOT / "raw" / series
        dest.mkdir(parents=True, exist_ok=True)
        files = [p for p in hashes if p.parent == dest]
        if len(files) != (39 if series == "HH" else 21):
            raise SystemExit(f"Invalid file count for {series}.")
        for path in files:
            if path.exists():
                check(path, hashes[path])
        if all(p.exists() for p in files):
            print(series, "already verified")
            continue
        with tempfile.TemporaryDirectory(dir=dest) as d:
            archive = (args.archives or Path(d)) / f"{series} Series.zip"
            if not args.archives:
                print("Downloading", URL.format(series), flush=True)
                try:
                    with urllib.request.urlopen(URL.format(series), timeout=90) as resp, archive.open("wb") as f:
                        shutil.copyfileobj(resp, f)
                except OSError as err:
                    raise SystemExit(f"{err}. Download the two ZIP files from https://zenodo.org/records/23320090 and use --archives PATH.")
            check(archive, md5, "md5")
            with zipfile.ZipFile(archive) as z:
                for target in files:
                    if target.exists():
                        continue
                    member, = [k for k in z.namelist() if Path(k).name == target.name and "__MACOSX" not in k]
                    tmp = Path(d)/target.name
                    with z.open(member) as src, tmp.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    check(tmp, hashes[target])
                    tmp.replace(target)
        print(series, len(files), "verified")
    print("All 60 reference frames ready.")

if __name__ == "__main__":
    main()
