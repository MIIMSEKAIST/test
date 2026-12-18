"""Two historical exclusions. Never used for training, prediction or eligibility."""
from maps import CACHE,warp,level
import numpy as np
from scipy import ndimage
def planefit(z, m):
    y, x = np.nonzero(m)
    A = np.c_[np.ones(len(x)), x, y]
    c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    return c


def deplane(z):
    c = planefit(z, np.ones(z.shape, bool))
    yy, xx = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    return z - (c[0] + c[1] * xx + c[2] * yy)


def risen(dH, thr):
    lab, _ = ndimage.label(dH > thr)
    sz = np.bincount(lab.ravel())[1:]
    if len(sz) == 0:
        return np.zeros(dH.shape, bool)
    return ndimage.binary_fill_holes(ndimage.binary_closing(lab == (np.argmax(sz) + 1), iterations=3))



folder=CACHE/'ch21hh'
z=np.load(folder/'HH.npz')['H'].astype(float)
w=np.load(folder/'warp.npy')
def mask(transform):
    def avg(frames):
        return np.mean([warp(transform(z[k])*1e9,w[k])[6:-6,6:-6] for k in frames],axis=0)
    return risen(deplane(avg(range(23,28))-avg(range(5,10))),12)
# R29 uses row leveling then registration, R34/pre follows R5's plane-only rule.
region=mask(level)
np.savez(folder/'height_event_HH.npz',region=region)
wide=ndimage.maximum_filter(mask(deplane)[4:-4,4:-4],17).astype(float)
(CACHE/'round5').mkdir(exist_ok=True)
np.savez(CACHE/'round5/HH_maps.npz',wide=wide)
print('Exclusion masks',region.sum(),wide.sum())
