"""Register cropped phase, amplitude and height. Phase reference comes from frame zero."""
from pathlib import Path
import os,sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np

from scipy import ndimage as nd
from skimage.registration import phase_cross_correlation
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
CACHE=ROOT/'runs/ch2_1'
OUT=CACHE/'round6'
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/'prototypes/ch2_1'))
from register_series import warp,level
gf=nd.gaussian_filter
def arrays(name):
    hh=name=='HH'
    folder=CACHE/('ch21hh' if hh else 'ch21')
    nm,m,n=(10000/512,10,39) if hh else (4000/256,4,21)
    fields=np.load(folder/'warp.npy')[:n]
    z=np.load(folder/f'{name}.npz')
    V,t=z['V'][:n],z['t'][:n]
    assert np.allclose(fields[0],0.)
    def prep(u,off=(0,0)):
        a=u['A'][:n].astype(float)*1e12
        s=np.exp(1j*np.deg2rad(u['P'][:n].astype(float)))
        phi=.5*np.angle(np.mean(s[0]**2))
        s*=np.exp(-1j*phi)
        def w(arr,k):
            q=warp(arr,fields[k])
            if max(abs(x) for x in off)>0:q=nd.shift(q,off,order=1,mode='nearest')
            return q[m:-m,m:-m].astype('f')
        amp=np.stack([w(q,k) for k,q in enumerate(a)])
        p=np.stack([w(q.real,k)+1j*w(q.imag,k) for k,q in enumerate(s)])
        return amp,p,phi
    a,p,phi=prep(z)
    h=np.stack([warp(level(q.astype(float))*1e9,w)[m:-m,m:-m] for q,w in zip(z['H'][:n],fields)]).astype('f')
    f=dict(h=h,a=a,p=p,nm=nm,v=V,t=t)
    if hh:
        trace=np.load(folder/'HH_trace.npz')
        def offset_field(b):
            v=b['A'][0].astype(float)*1e12*np.exp(1j*np.deg2rad(b['P'][0].astype(float)))
            q=(v*np.exp(-.5j*np.angle(((v-v.mean())**2).mean()))).real
            return q-gf(q,6)
        shift=phase_cross_correlation(offset_field(z),offset_field(trace),upsample_factor=10)[0]
        aa,pp,_=prep(trace,shift)
        f.update(trace=pp,ta=aa)
        print('trace shift',shift,flush=True)
    print(name,h.shape,'reference',np.degrees(phi),flush=True)
    np.savez(OUT/(name+'_raw.npz'),**f)
    return f

if __name__=='__main__':arrays(sys.argv[1])
