"""R33. All features depend only on k-3, k-2, k-1. Distances in nm."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent/'round32/regress'
sys.path.insert(0,str(R))
import fields32 as old
from fields32 import W,KEY,read,np,pd,nd

def shape(q,p,nm):
    origin=q.x.to_numpy()+1j*q.y.to_numpy()
    v=q.nx.to_numpy()+1j*q.ny.to_numpy()
    s=np.arange(-120,121,5.)
    z=origin[:,None,None]+v[:,None,None]*(np.arange(-200,201,40.)[None,:,None]*1j+s[None,None,:])/nm
    loc=nd.map_coordinates(p,[z.imag,z.real],order=1,mode='nearest')
    neg=loc<0
    # Length in each 5 nm interval, linearly interpolated at the zero.
    a,b=loc[:,:,:-1],loc[:,:,1:]
    ratio=abs(a)/np.maximum(1.e-9,abs(a)+abs(b))
    length=5*np.where(a<0,np.where(b<0,1.,ratio),np.where(b<0,1.-ratio,0.))
    disp=length.sum(2)
    sides=np.array([disp[:,2:5].mean(1),disp[:,6:9].mean(1)])-disp[:,5]
    far=np.array([disp[:,:2].mean(1),disp[:,-2:].mean(1)])-disp[:,5]
    near=[2,3,4,6,7,8]
    return dict(short_low=sides.min(0),short_high=sides.max(0),
        fore=length[:,near,24:].sum(2).mean(1),rear=120-length[:,near,:24].sum(2).mean(1),
        crossings=(neg[:,near,1:]!=neg[:,near,:-1]).sum(2).mean(1),
        outer_low=far.min(0),outer_high=far.max(0))

def interval(z,w,nm):
    past=(z<0).astype('f')
    current=(w<0).astype('f')
    # Integral of gradient magnitude of a smoothed binary indicator approximates boundary length.
    th=nd.gaussian_filter(past,20/nm)
    dy,dx=np.gradient(-th)
    mag=np.hypot(dx,dy)
    grow=(current>past).astype('f')
    retreat=(past>current).astype('f')
    return grow,retreat,mag,dx,dy

def batch(q,pair,nm,lo,hi):
    y,x=q.y.to_numpy()[:,None],q.x.to_numpy()[:,None]
    n=int(np.ceil(hi/nm))
    u,v=np.mgrid[-n:n+1,-n:n+1]
    clip=(u*u+v*v)<=(hi/nm+1.)**2
    i=np.rint(y).astype(int)+u[clip];j=np.rint(x).astype(int)+v[clip]
    assert i.min()>=0 and j.min()>=0 and i.max()<pair[0][0].shape[0] and j.max()<pair[0][0].shape[1]
    dx=(j-x)*nm;dy=(i-y)*nm
    ring=((dx*dx+dy*dy>=lo**2)&(dx*dx+dy*dy<=hi**2))
    nx,ny=q.nx.to_numpy(dtype='f')[:,None],q.ny.to_numpy(dtype='f')[:,None]
    total=ring.sum(1)
    parts=[]
    for seq in pair:
        grow,back,mag,gx,gy=[w[i,j] for w in seq]
        cos=(gx*nx+gy*ny)/np.maximum(mag,1.e-4)
        # Soft weighting avoids assigning a direction to distant nucleations.
        weight=np.clip(cos,0.,1.)**2
        g=(grow*ring).sum(1);m=(mag*ring).sum(1)
        # 40 nm of pseudo-length avoids dividing by nearly absent walls.
        a=40./nm
        steps=[g/total,nm*g/(a+m),m/(total*nm),
            nm*(back*ring).sum(1)/(a+m),
            nm*(grow*weight*ring).sum(1)/(a+(mag*weight*ring).sum(1)),
            nm*(grow*(1.-weight)*ring).sum(1)/(a+(mag*(1.-weight)*ring).sum(1))]
        parts.append(np.stack(steps))
    first,last=parts
    avg=(first+last)*.5
    return dict(density=avg[2],speed=avg[1],reverse=avg[3],aligned=avg[4],rest=avg[5],
                change=last[1]-first[1],new=last[0],old=first[0])

def extract(q,f,k,nm):
    t=f[k-3:k]
    assert len(t)==3 and q.k.eq(k).all()
    pair=[interval(x,y,nm) for x,y in zip(t[:-1],t[1:])]
    pieces=[]
    for i in range(0,len(q),96):
        g=q.iloc[i:i+96]
        groups=dict(A=shape(g,t[-1],nm),B=batch(g,pair,nm,40,120),C=batch(g,pair,nm,160,500))
        out={a+'x_'+b:v for a,x in groups.items() for b,v in x.items()}
        pieces.append(pd.DataFrame(out,index=g.index))
    s=pd.concat(pieces)
    assert np.isfinite(s).all().all()
    return s

def build(src):
    g=pd.read_pickle(W/'features.pkl')
    f=g.loc[g.field==src,KEY+['x','y','nx','ny']]
    data,nm=read('CC' if src=='cc' else 'HH')
    def smooth(sig):return nd.gaussian_filter(sig.real,(0,20/nm,20/nm))
    b=smooth(data['p'])
    a=b if src=='cc' else smooth(data['trace'])
    if src=='rt':a,b=b,a
    rows=[]
    for k,q in f.groupby('k'):
        u=extract(q,a,k,nm);v=extract(q,b,k,nm) if src!='cc' else u
        if k in (10,22):
            pd.testing.assert_frame_equal(u,extract(q,a[:k],k,nm),check_exact=True)
            pd.testing.assert_frame_equal(v,extract(q,b[:k],k,nm),check_exact=True)
        rows.append(pd.concat([q[KEY],u,((u+v)*.5).add_prefix('dual_')],axis=1))
    new=pd.concat(rows).sort_index()
    ref=pd.read_csv(R/f'{src}_fields.csv.gz')
    assert np.array_equal(new[KEY],ref[KEY])
    for prefix in ('','dual_'):
        for tag in ['B','C']:
            a=prefix+tag
            np.testing.assert_allclose((new[a+'x_new']+new[a+'x_old'])*.5,ref[a+'_area'],atol=1.e-7)
    new.to_csv(D/f'{src}_geometry.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(src,new.shape,'OK: time truncation and previous area features reproduced.')
if __name__=='__main__':build(sys.argv[1])
