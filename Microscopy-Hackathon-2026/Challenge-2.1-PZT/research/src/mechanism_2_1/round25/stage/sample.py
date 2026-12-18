"""Stage-based comparison of persistent forward response on a currently single wall.
All coordinates in cropped frame-0 registration, distances in nm. No eligibility
depends on future data. P means negative response growing toward positive.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from skimage.measure import find_contours
D=Path(__file__).resolve().parent
CACHE=D.parents[2]/'runs/ch2_1'
def read(name):
    z=np.load(CACHE/f'round6/{name}_raw.npz')
    return z,float(z['nm'])
def centers(z,nm):
    result=[]
    for cid,coords in enumerate(find_contours(z,0)):
        v=coords[:,1]+1j*coords[:,0]
        arc=np.r_[0,np.cumsum(abs(np.diff(v))*nm)]
        if arc[-1]<560:continue
        closed=np.allclose(v[0],v[-1])
        r=np.arange(20 if closed else 80,arc[-1]-(0 if closed else 80),40.)
        def at(t):return np.interp(t%arc[-1] if closed else t,arc,v)
        p=at(r)
        tan=at(r+60)-at(r-60)
        normal=tan*1j/np.maximum(1.e-6,abs(tan))
        sample=lambda u:nd.map_coordinates(z,[u.imag,u.real],order=1)
        normal*=np.where(sample(p+normal*1.5)>sample(p-normal*1.5),1.,-1.)
        ok=(np.minimum.reduce([p.real,p.imag,len(z)-1-p.real,len(z)-1-p.imag])>125/nm)&(abs(tan)*nm>=98)
        df=pd.DataFrame(dict(id=cid,index=np.arange(len(p)),x=p.real,y=p.imag,nx=normal.real,ny=normal.imag,
              chord=abs(tan)*nm,ok=ok,narc=len(p),closed=closed,
              bend=((at(r+60)+at(r-60)-2*p)*normal.conj()).real*nm/2,
              broad=((at(r+120)+at(r-120)-2*p)*normal.conj()).real*nm/2))
        result.append(df)
    return pd.concat(result,ignore_index=True)
