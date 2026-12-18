"""Fixed pixel event matching only. No fitted prediction model."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy import ndimage as nd
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'round25/stage'))
from sample import read,CACHE

def wall(z,loc,nm):
    # Horizontal and vertical sign crossings, subpixel linear interpolation.
    rows=[]
    for ax in range(2):
        a=z if ax==0 else z.T
        i,j=np.where((a[:,:-1]<0)!=(a[:,1:]<0))
        x=j+a[i,j]/(a[i,j]-a[i,j+1])
        rows.append(np.c_[i,x] if ax==0 else np.c_[x,i])
    return cKDTree(np.vstack(rows)).query(loc)[0]*nm

def edges(xy,I,J,dist,ph,rp,full):
    tol=np.array([10.,20.,30.,.15,.25])
    z=np.column_stack([dist,ph,rp])/tol
    if not full:z=z[:,:1]
    h=np.column_stack([xy/600,z])
    g=cKDTree(h[I]).sparse_distance_matrix(cKDTree(h[J]),1.,p=np.inf,output_type='coo_matrix')
    i=I[g.row];j=J[g.col]
    dr=np.linalg.norm(xy[i]-xy[j],axis=1)
    ok=(dr>=80)&(dr<=600)
    i=i[ok];j=j[ok]
    cost=(dr[ok]/600)**2+((z[i]-z[j])**2).sum(1)
    found=np.zeros(len(xy),bool)
    keep=[]
    for a in np.argsort(cost,kind='stable'):
        if not found[i[a]] and not found[j[a]]:
            keep.append(a);found[i[a]]=found[j[a]]=True
    return i[keep],j[keep]

def analyze(src):
    hh=src!='cc'
    f,nm=read('HH' if hh else 'CC')
    amp=f['ta' if src=='tr' else 'a']
    raw=f['trace' if src=='tr' else 'p'].real
    raw2=f['p' if src=='tr' else 'trace'].real if hh else raw
    hhmask=np.load(CACHE/'round5/HH_maps.npz')['wide'] if hh else np.zeros_like(raw[0],bool)
    def gf(a):return nd.gaussian_filter(a,(0,20/nm,20/nm))
    s=gf(raw);u=gf(raw2) if hh else s
    valid=np.logical_and.accumulate((s>0)&(u>0),axis=0)
    # Inside 160 nm border
    keep=np.zeros_like(valid[0])
    w=int(np.ceil(160/nm));keep[w:-w,w:-w]=True
    out=[];cnt=[]
    for k in range(4,len(amp)-1):
        g=keep&valid[k-1]&((raw[k-3:k]>0)&(raw2[k-3:k]>0)).all(0)
        rough=nd.distance_transform_edt(s[k-1]>0)*nm
        g&=rough<=240+nm
        loc=np.argwhere(g)
        a,b=loc.T
        d=np.column_stack([wall(s[t],loc,nm) for t in range(k-1,k-4,-1)])
        d2=np.column_stack([wall(u[t],loc,nm) for t in range(k-1,k-4,-1)]) if hh else d
        d0=(d+d2)/2
        ok=(d0[:,0]<=120)&np.isfinite(d0).all(1)
        a,b=a[ok],b[ok];xy=loc[ok]*nm;dist=d0[ok]
        ph=(s[k-1,a,b]+u[k-1,a,b])/2;rp=raw[k-1,a,b]
        y=(u[k,a,b]<0)&(u[k+1,a,b]<0)
        y2=(s[k,a,b]<0)&(s[k+1,a,b]<0)
        I=np.where(y)[0];J=np.where(~y)[0]
        if len(I)*len(J)==0:continue
        for kind in ['full','distance']:
            i,j=edges(xy,I,J,dist,ph,rp,kind=='full')
            cnt.append(dict(src=src,k=k,kind=kind,risk=len(y),event=len(I),pairs=len(i)))
            if not len(i):continue
            row=dict(src=src,k=k,kind=kind,sep=np.linalg.norm(xy[i]-xy[j],axis=1))
            for t,ix in [('e',i),('c',j)]:
                ai,bi=a[ix],b[ix]
                row.update({t+'y':ai,t+'x':bi,t+'tile':100*(ai*nm//1000)+bi*nm//1000,
                    t+'ph':ph[ix],t+'rp':rp[ix],t+'rp2':raw2[k-1,ai,bi],
                    t+'bump':hhmask[ai,bi].astype(bool),t+'dual':y2[ix],
                    t+'d':d[ok,0][ix],t+'d2':d2[ok,0][ix],
                    t+'raw_future':((raw2[k,ai,bi]<0)&(raw2[k+1,ai,bi]<0)),
                    t+'still':(u[k,ai,bi]>0)&(u[k+1,ai,bi]>0)})
                for z in range(3):row[t+'wall'+str(z)]=dist[ix,z]
                for dt in range(-4,2):row[t+'a'+str(dt)]=amp[k+dt,ai,bi]
            out.append(pd.DataFrame(row))
    z=pd.concat(out,ignore_index=True)
    z.to_csv(D/f'{src}_pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    p=pd.DataFrame(cnt)
    p.to_csv(D/f'{src}_counts.csv',index=False)
    print(src,p.groupby('kind')[['risk','event','pairs']].sum(),flush=True)
if __name__=='__main__':analyze(sys.argv[1])
