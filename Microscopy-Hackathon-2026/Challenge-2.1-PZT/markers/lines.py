"""Joint initial markers from R25, R26 and R31. No outcome information is used to draw a line."""
import numpy as np,pandas as pd
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
keys=['field','k','id','index']
gf=nd.gaussian_filter
def structure(z,nm,scale=1.):
    x=z.astype(float)
    dy,dx=np.gradient(gf(x,24*scale/nm)-gf(x,150*scale/nm))
    g=dx+1j*dy
    return gf(g*g,60*scale/nm)/np.maximum(gf(abs(g)**2,60*scale/nm),1.e-14)
def normalize(z):return z/np.maximum(abs(z),1e-16)
def axes(raw,nm,scale=1):
    h=structure(raw['h'][0],nm,scale)
    a=structure(np.log(raw['a'][0]),nm,scale)
    j=normalize(normalize(a)+normalize(h))
    ha=(normalize(a)*normalize(h).conj()).real
    return dict(A=(a,abs(a)>=.5),H=(h,abs(h)>=.5),J=(j,(abs(h)>=.5)&(abs(a)>=.5)&(ha>=np.cos(np.deg2rad(30)))))
def principal(h):
    xx,yy,xy=[gf(h.astype(float),1.3,order=o) for o in [(0,2),(2,0),(1,1)]]
    t=(xx+yy)/2
    a=(xx-yy)/2+1j*xy
    s=np.where(t>=0,1,-1)
    return t+s*abs(a),np.exp(.5j*np.angle(a*s))
def select(raw):
    nm=float(raw['nm'])
    y,x=np.indices(raw['h'].shape[1:])
    far=np.minimum.reduce([x,y,x.max()-x,y.max()-y])>=6
    for key in ('p','trace'):
        if key in raw: far &= nd.distance_transform_edt(raw[key][0].real>0)>6
    (a,u),(b,v)=map(principal,raw['h'][:2])
    pick=far&(a*b>0)&(abs((u*v.conj()).real)>=np.cos(np.deg2rad(25)))
    for val in [a,b]: pick &= abs(val)>=np.quantile(abs(val[far]),.8)
    rows=[];k=0
    for polarity in [-1,1]:
        mask=pick&(a*polarity>0)
        lab,n=nd.label(mask,np.ones((3,3)))
        sk=skeletonize(mask)
        for i,sl in enumerate(nd.find_objects(lab),1):
            c=sk[sl]&(lab[sl]==i)
            if c.sum()<5:continue
            yp,xp=y[sl][c],x[sl][c]
            pts=xp+1j*yp
            d=abs(pts[:,None]-pts)
            j,l=np.unravel_index(d.argmax(),d.shape)
            if d[j,l]<4:continue
            t=(pts[j]-pts[l])/d[j,l]
            r=u[sl][c];axis=np.exp(.5j*np.angle((r*r).mean()))
            r=r*np.where((axis.conjugate()*r).real>=0,1,-1)
            w=r.mean()
            if abs(w)<.7 or abs((t*w.conjugate()).real)>abs(w)*.5:continue
            k+=1
            tile=int(yp.mean()*nm//1000)*20+int(xp.mean()*nm//1000)
            rows.append(pd.DataFrame(dict(id=k,x=xp,y=yp,nx=r.real,ny=r.imag,polarity=polarity,tile=tile,span_nm=d[j,l]*nm)))
    return pd.concat(rows,ignore_index=True),far,pick
def unit(z):return z/np.maximum(abs(z),1.e-10)
def project(a,b):return (a*b.conj()).real
def angle(a,b):return np.rad2deg(np.arccos(np.clip(abs(project(unit(a),unit(b))),0,1)))
def setup(folder,sample,out):
    with np.load(folder/f'{sample}_raw.npz',allow_pickle=False) as z:
        nm=float(z['nm'])
        m,_,_=select(z)
        v,agree=axes(z,nm)['J']
        nn=m.nx.values+1j*m.ny.values
        ij=(m.y.values,m.x.values)
        m['joint']=agree[ij]&(angle(np.exp(.5j*np.angle(v[ij])),nn)<=30)
        m=m[m.joint].reset_index(drop=True)
        m.to_csv(out/f'{sample}_points.csv',index=False)
        print(sample,'joint marker pixels',len(m),'lines',m.id.nunique(),flush=True)
        xy=m[['x','y']].to_numpy(int)
        alive=np.logical_and.accumulate(np.logical_and.reduce([nd.gaussian_filter(z[key].real,(0,20/nm,20/nm))>=0 for key in (['trace','p'] if sample=='HH' else ['p'])]))
    return cKDTree(xy),xy,m.id.to_numpy(),alive
def match(q,inputs,shift=(0,0)):
    t,xy,lines,alive=inputs
    u=q[['x','y']].to_numpy()-shift
    n=q[['nx','ny']].to_numpy()
    hits=cKDTree(u).sparse_distance_matrix(t,4.,output_type='coo_matrix')
    a,b=hits.row,hits.col
    delta=xy[b]-u[a]
    dx=(delta*n[a]).sum(axis=1)
    off=np.abs(delta[:,0]*n[a,1]-delta[:,1]*n[a,0])
    p=xy[b]+shift
    ok=(dx>=.5)&(dx<=3)&(off<=1)&alive[q.k.to_numpy()[a]-1,p[:,1],p[:,0]]
    order=np.flatnonzero(ok)[np.argsort(hits.data[ok],kind='stable')]
    row,first=np.unique(a[order],return_index=True)
    line=np.zeros(len(q),dtype=int);line[row]=lines[b[order[first]]]
    count=np.bincount(a,minlength=len(q))
    r=q[keys].copy()
    r['h4_near']=(line>0).astype(int)
    r['h4_far']=(count==0).astype(int)
    r['h4_line']=line
    return r
