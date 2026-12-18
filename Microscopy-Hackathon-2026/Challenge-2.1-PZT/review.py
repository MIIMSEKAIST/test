"""Check the distributed results and display the matched ablation results. Python 3.11+."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

def verify():
    manifest = (HERE/"SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in manifest:
        expected, path = line.split("  ", 1)
        with (HERE/path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"File differs from this release: {path}")
    print(f"Release verified ({len(manifest)} files)", flush=True)

def read(path):
    with (HERE/path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))

def summarize():
    effects = read("research/expected/round33/ablate/effects.csv")
    gains = {}
    for r in effects:
        if (r["src"], r["mode"], r["subset"]) != ("tr","direct","all"):
            continue
        value = float(r["without"]) - float(r["full"])
        if abs(value - float(r["last"])) > 1e-9:
            raise ValueError("Inconsistent reference ablation")
        gains[r["baseline"], r["group"]] = value
    main = {r["model"]:float(r["rmse"]) for r in read("evidence/tables/progression.csv")
            if (r["src"], r["mode"]) == ("tr","direct")}
    print("\nMain HH test, time split. RMSE in nm")
    print("Matched model: increase after dropping each group and refitting")
    for key, label in zip("ABC", ("wall geometry", "switching at 40-120 nm", "switching at 160-500 nm")):
        print(f"  {key}  {label:26} {gains['r30',key]:+.3f}")
    print(f"  B  without neighbor motion    {gains['shape','B']:+.3f}")
    shams = [float(r["gain"]) for r in read("research/expected/round33/ablate/tr_sham.csv")]
    print(f"  B  shuffled neighbor motion   {min(shams):+.3f} to {max(shams):+.3f} ({len(shams)} runs)")
    print("Separate forecast comparison, with expanded features")
    print(f"  {main['r29']:.3f} to {main['r33']:.3f} nm ({100*(1-main['r33']/main['r29']):.1f}% reduction)")

if __name__ == "__main__":
    if sys.version_info < (3,11) or not __debug__:
        raise SystemExit("Use Python 3.11 or later without -O")
    verify()
    for script, *args in [("evidence/recompute.py",), ("evidence/test_evidence.py",), ("markers/run.py","--check")]:
        subprocess.run([sys.executable, "-B", str(HERE/script), *args], cwd=HERE, check=True)
    summarize()
