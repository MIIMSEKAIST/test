"""Load an Asylum PFM image series (.ibw) into one npz cache.

usage: python -I load_series.py <folder with .ibw> <out.npz> [retrace|trace]
Arrays: H (m), A (m), P (deg), D (m), V (tip DC bias, V), t (s from first frame), names
Retrace channels by default (CC and DD have only these); HH also has trace channels (amplitude, phase, deflection).
Height is always the retrace image (the only one saved).
"""
import sys, re, glob, os
import numpy as np
from igor2 import binarywave

def parse_note(note):
    kv = {}
    for line in note.replace("\r", "\n").split("\n"):
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
    return kv

def load_ibw(path):
    w = binarywave.load(path)["wave"]
    data = w["wData"].astype(np.float32)
    labels = [x.decode("latin1") if isinstance(x, bytes) else x for x in w["labels"][2]][1:]
    note = w["note"].decode("latin1", errors="replace") if isinstance(w["note"], bytes) else str(w["note"])
    chans = {lab: data[..., i] for i, lab in enumerate(labels)}
    return chans, parse_note(note)

def pick(chans, prefix, which="Retrace"):
    for want in (prefix + which, prefix + "Retrace"):     # e.g. AmplitudeTrace, else the retrace image
        for k in chans:
            if k.startswith(want):
                return chans[k]
    raise KeyError(prefix + which)

if __name__ == "__main__":
    folder, out = sys.argv[1], sys.argv[2]
    which = {"retrace": "Retrace", "trace": "Trace"}[sys.argv[3] if len(sys.argv) > 3 else "retrace"]
    files = sorted(glob.glob(os.path.join(folder, "*.ibw")), key=lambda p: int(re.search(r"(\d+)\.ibw$", p).group(1)))
    H, A, P, D, V, T, names = [], [], [], [], [], [], []
    for f in files:
        ch, kv = load_ibw(f)
        H.append(pick(ch, "Height")); A.append(pick(ch, "Amplitude", which)); P.append(pick(ch, "Phase", which))
        D.append(pick(ch, "Deflection", which))
        V.append(float(kv["TipVoltage"])); T.append(float(kv["Seconds"])); names.append(os.path.basename(f))
    T = np.array(T); T -= T[0]
    np.savez(out, H=np.stack(H), A=np.stack(A), P=np.stack(P), D=np.stack(D), V=np.array(V), t=T, names=np.array(names))
    print("frames", len(files), "shape", H[0].shape, which, "V range", min(V), max(V), "-> ", out)
