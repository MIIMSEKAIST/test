"""Diagnostic of fixed sampling vs. translation at measured past zero-crossing shifts."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parent/'round33'
sys.path.insert(0,str(R))
from geometry import W,KEY,read,nd,np,pd
from fit import setup,inputs,model,splits
LOC=np.array([-60.,-20.,10.,30.,60.,90.])
def extract(q,p,a,nm,k):
    assert q.k.eq(k).all() and q.earlier.all() and len(p)>=k
    coords=q.x.values+1j*q.y.values
    n=q.nx.values+1j*q.ny.values
    def sample(x,d):
        z=coords[:,None]+n[:,None]*d/nm
        assert min(z.real.min(),z.imag.min())>=0
        assert z.real.max()<x.shape[1]-1 and z.imag.max()<x.shape[0]-1
        return nd.map_coordinates(x,[z.imag,z.real],order=1,mode='nearest').astype(float)
    def zero(x):
        v=sample(x,np.arange(-120,121,5.)[None,:])
        neg=v<0
        assert (neg[:,0]&~neg[:,-1]&((neg[:,1:]!=neg[:,:-1]).sum(1)==1)).all()
        i=np.argmax(~neg,axis=1)-1
        l,r=[abs(v[np.arange(len(v)),i+h]) for h in [0,1]]
        return (-120+5*(i+l/(l+r+1e-12)))[:,None]
    pos=[zero(x) for x in p[k-3:k]]
    x=pos[-1]+LOC
    raw=[sample(z,x) for z in a[k-3:k]]
    follow=[sample(z,offset+LOC) for z,offset in zip(a[k-3:k],pos)]
    values={}
    for j,tag in [(2,'move'),(1,'past')]:
        disp=pos[j]-pos[j-1]
        back=sample(a[k-3+j-1],x-disp)
        readouts={'fixed':raw[j]-raw[j-1],'shift':back-raw[j-1],
            'resid':raw[j]-back,'follow':follow[j]-follow[j-1]}
        np.testing.assert_allclose(readouts['shift']+readouts['resid'],readouts['fixed'],atol=1e-10)
        if j==2:np.testing.assert_allclose(readouts['resid'],readouts['follow'],atol=1e-10)
        for feature,v in readouts.items():
            for m in range(6):values[f'{feature}_{tag}_{m}']=v[:,m]
        values[f'd_{tag}']=disp.ravel()
    return pd.DataFrame(values,index=q.index)
def build(src):
    f=pd.read_pickle(W/'features.pkl')
    f=f[(f.field==src)&f.earlier].copy()
    z,nm=read('CC' if src=='cc' else 'HH')
    def smooth(u):return nd.gaussian_filter(u,(0,20/nm,20/nm))
    data=[f[KEY]]
    for origin in ['primary','other']:
        trace=src!='cc' and ((src=='tr')==(origin=='primary'))
        p=smooth(z['trace' if trace else 'p'].real)
        a=smooth(np.log1p(z['ta' if trace else 'a']))
        rows=[]
        for k,q in f.groupby('k'):
            row=extract(q,p,a,nm,k)
            if k in [10,22]:pd.testing.assert_frame_equal(row,extract(q,p[:k],a[:k],nm,k),check_exact=True)
            rows.append(row)
        b=pd.concat(rows).sort_index()
        assert b.index.equals(f.index)
        suffix='2' if origin=='other' else ''
        np.testing.assert_allclose(b[['d_move','d_past']],f[['recent'+suffix,'prior'+suffix]],atol=3.e-5)
        data.append(b.add_prefix(origin+'_'))
    h=pd.concat(data,axis=1)
    ref=pd.read_csv(R/f'{src}_profile.csv.gz').merge(h[KEY],on=KEY,how='inner',validate='one_to_one')
    assert ref[KEY].equals(h[KEY].reset_index(drop=True))
    for col in [v for v in h if '_fixed_' in v]:
        np.testing.assert_allclose(h[col],ref[col.replace('_fixed_','_amp_')],atol=5.e-6)
    h.to_csv(D/f'{src}_motion.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('Verified R33 profiles, 3-frame support, past displacement and decomposition',src,len(h))
def dataset():
    f=setup()
    for parent,ending in [(R,'profile'),(D,'motion')]:
        g=pd.concat([pd.read_csv(parent/f'{s}_{ending}.csv.gz') for s in ['tr','rt','cc']])
        f=f.merge(g,on=KEY,how='left',validate='one_to_one')
    assert (f.other_d_past.notna()==f.earlier).all()
    return f
def fit(src,mode):
    f=dataset()
    paired=mode!='cc'
    abc=inputs(f,paired)[0]['r30ABC']
    pre='other_' if paired else 'primary_'
    now=[pre+'amp_now_'+str(j) for j in range(6)]
    direct=[pre+'amp_'+k+'_'+str(j) for k in ['move','past'] for j in range(6)]
    absolute=[pre+'phase_'+k+'_'+str(j) for k in ['now','move','past'] for j in range(6)]
    def part(tag):return [pre+tag+'_'+k+'_'+str(j) for k in ['move','past'] for j in range(6)]
    # All arms share identical R32 covariates including observed motion of the reference wall.
    rules={'now':[],'fixed':direct,'shift':part('shift'),'resid':part('resid'),
           'follow':part('follow'),'both':part('shift')+part('resid'),
           'phase':absolute,'phase_fixed':absolute+direct,'phase_shift':absolute+part('shift'),
           'phase_both':absolute+part('shift')+part('resid')}
    assert set(['recent2','prior2'] if paired else ['recent','prior']).issubset(abc)
    parts=[]
    for fold,tr,te in splits(f,src,mode):
        tr=tr&f.earlier;te=te&f.earlier
        q=f.loc[te,KEY+['other','dual','x','y','tile','bump','recent','recent2','prior','prior2','agree']].copy()
        q['fold']=fold
        for name,cols in rules.items():
            assert f.loc[tr|te,cols].notna().all().all()
            q[name]=model(f,tr,te,abc+now+cols)
        parts.append(q)
    u=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    ref=pd.read_csv(R/f'{src}_{mode}_amp.csv.gz')
    v=ref.merge(u[KEY],on=KEY,validate='one_to_one')
    assert v[KEY].equals(u[KEY])
    np.testing.assert_allclose(v[['other','dual']],u[['other','dual']])
    print(src,mode,'strict history subset',len(u),len(ref))
    for col in ['now','amp']:u['r33_'+col]=v[col]
    u.to_csv(D/f'{src}_{mode}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(((u[list(rules)].sub(u.other,axis=0)**2).mean()**.5).round(4).to_dict())
if __name__=='__main__':
    if sys.argv[1]=='build':build(sys.argv[2])
    else:fit(*sys.argv[1:])
