"""Current and past PFM only. Geometric deficits, local growth and broad activity."""
from pathlib import Path
import sys, numpy as np, pandas as pd
from scipy import ndimage as nd
D=Path(__file__).resolve().parent
M=D.parents[1]
W=M/'round30/width'
sys.path.insert(0,str(W))
sys.path.insert(0,str(M/'round25/stage'))
from sample import read
KEY=['field','k','id','index']

def deficit(q,phase,nm):
    # Negative extent in parallel transects, in nm. Positive G indicates centre behind.
    c=q.x.values+1j*q.y.values
    n=q.nx.values+1j*q.ny.values
    pts=c[:,None,None]+n[:,None,None]*(1j*np.arange(-120,121,40)[None,:,None]+np.arange(-120,121,5.)[None,None,:])/nm
    def extent(z):
        x=nd.map_coordinates(z,[pts.imag,pts.real],order=1,mode='nearest')
        l=x[:,:,:-1];r=x[:,:,1:]
        sign=l<0
        frac=np.where(sign!=(r<0),np.where(sign,abs(l),abs(r))/np.maximum(abs(l)+abs(r),1.e-10),sign)
        return 5*frac.sum(2)
    cur,prev=extent(phase[-1]),extent(phase[-2])
    def arms(f):return f[:,:3].mean(1)-f[:,3],f[:,4:].mean(1)-f[:,3]
    a,b=arms(cur);c,d=arms(prev)
    now=(a+b)/2;old=(c+d)/2
    return {'A_gap':now,'A_asym':abs(a-b),'A_prev':old,'A_delta':now-old,
            'A_inner':(cur[:,2]+cur[:,4])/2-cur[:,3]}

def activity(q,phase,nm,tag):
    # Use all native pixel centres in the annulus. No dependence on future walls.
    r1,r2=(40,120) if tag=='B' else (160,500)
    y,x=q.y.values[:,None],q.x.values[:,None]
    n=int(np.ceil(r2/nm))
    r,s=np.mgrid[-n:n+1,-n:n+1]
    i=np.rint(y).astype(int)+r.ravel();j=np.rint(x).astype(int)+s.ravel()
    assert i.min()>=0 and j.min()>=0 and i.max()<phase.shape[1] and j.max()<phase.shape[2]
    dx=(j-x)*nm;dy=(i-y)*nm
    ring=(dx*dx+dy*dy>=r1**2)&(dx*dx+dy*dy<=r2**2)
    forward=dx*q.nx.values[:,None]+dy*q.ny.values[:,None]>=0
    def rate(vals,mask):
        den=mask.sum(1)
        assert (den>0).all()
        return np.sum(vals*mask,axis=1)/den
    v=[(z<0)[i,j] for z in phase]
    per=[(b&~a) for a,b in zip(v[:-1],v[1:])]
    grow=.5*(per[-1].astype('f')+per[-2])
    avail=.5*((~v[-2]).astype('f')+(~v[-3]))
    avg=rate(grow,ring)
    out=dict(area=avg,front=rate(grow,ring&forward),rear=rate(grow,ring&~forward),
             norm=(np.sum(grow*ring,axis=1)+.5)/(np.sum(avail*ring,axis=1)+1.))
    if tag=='B':
        left=dy*q.nx.values[:,None]-dx*q.ny.values[:,None]>=0
        l=rate(grow,ring&left);r=rate(grow,ring&~left)
        out.update(bilateral=np.minimum(l,r),asym=abs(l-r))
    else:
        out['prior']=rate(per[0],ring)
        out['prior_norm']=(np.sum(per[0]&ring,axis=1)+.5)/(np.sum(~v[0]&ring,axis=1)+1.)
    return {tag+'_'+key:x for key,x in out.items()}

def values(h,z,k,nm):
    assert h.k.eq(k).all()
    # t=k−1. Only the four frames k−4,...,k−1 enter all feature paths.
    phase=z[k-4:k]
    assert len(phase)==4
    parts=[]
    for i in range(0,len(h),96):
        q=h.iloc[i:i+96]
        x=deficit(q,phase,nm)
        x.update(activity(q,phase,nm,'B'));x.update(activity(q,phase,nm,'C'))
        parts.append(pd.DataFrame(x,index=q.index))
    df=pd.concat(parts)
    assert np.isfinite(df.values).all()
    return df

def main(src):
    f=pd.read_pickle(W/'features.pkl')
    f=f.loc[f.field==src,KEY+['x','y','nx','ny']].copy()
    raw,nm=read('CC' if src=='cc' else 'HH')
    def smooth(v):return nd.gaussian_filter(v.real,(0,20/nm,20/nm))
    p=smooth(raw['p'])
    if src=='cc':
        a,b=p,None
    else:
        trace=smooth(raw['trace'])
        a,b=(trace,p) if src=='tr' else (p,trace)
    parts=[]
    for k,h in f.groupby('k'):
        one=values(h,a,k,nm)
        if b is not None:two=values(h,b,k,nm)
        if k in (10,22):
            pd.testing.assert_frame_equal(one,values(h,a[:k],k,nm),check_exact=True)
            if b is not None:pd.testing.assert_frame_equal(two,values(h,b[:k],k,nm),check_exact=True)
        full=pd.concat([h[KEY],one,((one+two)/2 if b is not None else one).add_prefix('dual_')],axis=1)
        parts.append(full)
    vv=pd.concat(parts).sort_index()
    assert vv[KEY].equals(f[KEY])
    assert vv.filter(regex='^(dual_)?[BC]_').max().max()<=1.
    vv.to_csv(D/f'{src}_fields.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('Verified frame slices, finite ranges, R30 key order',src,len(vv))
if __name__=='__main__':main(sys.argv[1])
