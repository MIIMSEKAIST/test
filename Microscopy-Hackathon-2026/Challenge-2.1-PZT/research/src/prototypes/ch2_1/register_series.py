"""Frame registration against a reference frame (possibly from another series of the same area).

Each frame is split into overlapping patches; each patch is registered to the same patch of the reference
(phase cross-correlation, 0.1 px, on high-passed height: plane + line levelled minus a Gaussian blur of
6 px), and a robust affine field  s(i, j) = a + b*i + c*j  (rows and cols separately) is fitted to the patch
shifts, dropping patches more than max(3 MAD, 0.5 px) off the fit.
Why: a single shift per frame was wrong on these data.
  - explore_cc.py (2026-12-15 afternoon), levelled height without high-pass: jumpy shifts, missed the drift.
  - whole-frame high-pass: a local anomaly in one band pulled the row shift of CC frame 80 to -2.2 px,
    while every band of the frame says -0.2 px. The column shift varies 1.8 -> 2.6 px from top to bottom (shear).
Which registration is right is judged on the PFM fit residual (separate_cc.py), not on height alone.
usage: python -I register_series.py <series.npz> <ref.npz> <ref_frame> <out_warp.npy> [patch px]
out: (n, 2, 3) affine coefficients; s_row = W[k,0] @ [1, i, j], s_col = W[k,1] @ [1, i, j] (i, j in px)
  DD: ref = CC.npz frame 0, so DD pixels sit on the CC pixel grid (same area, scanned right after CC).
"""
import sys
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


def level(h):
    ny, nx = h.shape
    yy, xx = np.mgrid[:ny, :nx]
    M = np.c_[xx.ravel(), yy.ravel(), np.ones(h.size)]
    c, *_ = np.linalg.lstsq(M, h.ravel(), rcond=None)
    r = h - (M @ c).reshape(h.shape)
    return r - np.median(r, axis=1, keepdims=True)


def highpass(h, sigma=6.0):
    x = level(h)
    return x - ndimage.gaussian_filter(x, sigma)


def patch_shifts(ref, mov, P):
    ny, nx = ref.shape
    out = []
    for i0 in range(0, ny - P + 1, P // 2):
        for j0 in range(0, nx - P + 1, P // 2):
            a, b = ref[i0:i0 + P, j0:j0 + P], mov[i0:i0 + P, j0:j0 + P]
            s = phase_cross_correlation(a, b, upsample_factor=10)[0]
            out.append((i0 + P / 2 - 0.5, j0 + P / 2 - 0.5, s[0], s[1]))
    return np.array(out)


def fit_affine(ps):
    X = np.c_[np.ones(len(ps)), ps[:, 0], ps[:, 1]]
    W, keep = np.zeros((2, 3)), np.ones(len(ps), bool)
    for _ in range(4):
        for c in range(2):
            W[c] = np.linalg.lstsq(X[keep], ps[keep, 2 + c], rcond=None)[0]
        res = np.abs(ps[:, 2:] - X @ W.T).max(1)
        mad = 1.4826 * np.median(res[keep])
        keep = res < max(3 * mad, 0.5)
    rms = np.sqrt(np.mean((ps[keep, 2:] - X[keep] @ W.T) ** 2))
    return W, keep.mean(), rms


def warp(img, W):
    """Resample a frame onto the reference grid: out(i, j) = img(i - s_row(i, j), j - s_col(i, j))."""
    ny, nx = img.shape
    ii, jj = np.mgrid[:ny, :nx].astype(np.float64)
    sr = W[0, 0] + W[0, 1] * ii + W[0, 2] * jj
    sc = W[1, 0] + W[1, 1] * ii + W[1, 2] * jj
    return ndimage.map_coordinates(img, [ii - sr, jj - sc], order=1, mode="nearest")


def field_range(W, ny, nx):
    """Shift at the four corners (rows, cols)."""
    cs = np.array([[1, 0, 0], [1, 0, nx - 1], [1, ny - 1, 0], [1, ny - 1, nx - 1]], float)
    return cs @ W.T


if __name__ == "__main__":
    src, refp, kref, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    d = np.load(src)
    H, V, t = d["H"].astype(float), d["V"], d["t"]
    ref = highpass(np.load(refp)["H"][kref].astype(float))
    n, ny, nx = H.shape
    P = int(sys.argv[5]) if len(sys.argv) > 5 else ny // 4
    Ws, kept, rmss = np.zeros((n, 2, 3)), np.zeros(n), np.zeros(n)
    m = 8
    ncc = lambda a, b: np.corrcoef(a[m:-m, m:-m].ravel(), b[m:-m, m:-m].ravel())[0, 1]
    cc = np.zeros(n)
    for k in range(n):
        hk = highpass(H[k])
        ps = patch_shifts(ref, hk, P)
        Ws[k], kept[k], rmss[k] = fit_affine(ps)
        cc[k] = ncc(ref, warp(hk, Ws[k]))
    npatch = len(patch_shifts(ref[:P, :P], ref[:P, :P], P))
    print(f"patch {P} px, {len(range(0, ny - P + 1, P // 2)) * len(range(0, nx - P + 1, P // 2))} patches/frame; "
          "shift at corners (rows, cols) px: top-left, top-right, bottom-left, bottom-right")
    step = max(1, n // 20)
    for k in sorted(set(list(range(0, n, step)) + [n - 1] + list(np.where(kept < 0.8)[0]))):
        fr = field_range(Ws[k], ny, nx)
        print(f"  frame {k:2d} V={V[k]:+5.1f} t={t[k] / 60:6.1f} min  " + "  ".join(f"({a:+5.1f},{b:+5.1f})" for a, b in fr)
              + f"  kept {kept[k]:.2f}  fit rms {rmss[k]:.2f} px  NCC {cc[k]:.3f}")
    print(f"patches kept: min {kept.min():.2f} (frame {kept.argmin()}); fit rms max {rmss.max():.2f} px (frame {rmss.argmax()}); "
          f"NCC min {cc.min():.3f} (frame {cc.argmin()})")
    np.save(out, Ws)
