"""Probe whether current and past response along the forecast line changes the ABC comparison."""
from geometry import D,R,W,KEY,read,nd,np,pd,sys
from fit import splits
from fit32 import inputs,model,setup
from sklearn.ensemble import HistGradientBoostingClassifier

def read_lines(q,p,a,k,nm,offset):
    t=q.x.to_numpy()+1j*q.y.to_numpy()
    n=q.nx.to_numpy()+1j*q.ny.to_numpy()
    points=t[:,None]+n[:,None]*(offset[:,None]+np.array([-60,-20,10,30,60,90]))/nm
    assert (points.real>0).all() and (points.imag>0).all()
    assert (points.real<p.shape[2]-1).all() and (points.imag<p.shape[1]-1).all()
    out={}
    for label,signal in [('phase',p),('amp',a)]:
        v=[nd.map_coordinates(u,[points.imag,points.real],order=1,mode='nearest') for u in signal[k-3:k]]
        for suffix,z in [('now',v[2]),('move',v[2]-v[1]),('past',v[1]-v[0])]:
            for j in range(6):out[f'{label}_{suffix}_{j}']=z[:,j]
    return pd.DataFrame(out,index=q.index)

def build(f,src):
    raw,nm=read('CC' if src=='cc' else 'HH')
    def smooth(p):return nd.gaussian_filter(p,(0,20/nm,20/nm))
    rows=[]
    for direction in ['primary','other']:
        trace=src!='cc' and ((direction=='primary')==(src=='tr'))
        p=smooth(raw['trace' if trace else 'p'].real)
        a=smooth(np.log1p(raw['ta' if trace else 'a']))
        parts=[]
        for k,q in f[f.field==src].groupby('k'):
            # agree = primary zero minus other zero. Primary zero is close to 0 but not exactly 0.
            coords=q.x.to_numpy()+1j*q.y.to_numpy()
            n=q.nx.to_numpy()+1j*q.ny.to_numpy()
            pts=coords[:,None]+n[:,None]*np.arange(-120,121,5.)[None,:]/nm
            y=nd.map_coordinates(p[k-1],[pts.imag,pts.real],order=1,mode='nearest')
            sign=y<0
            assert ((sign[:,1:]!=sign[:,:-1]).sum(1)==1).all()
            ix=np.argmax(~sign,axis=1)-1
            u,v=[np.abs(y[np.arange(len(y)),ix+t]) for t in [0,1]]
            shift=-120+5*(ix+u/(u+v+1.e-12))
            z=read_lines(q,p,a,k,nm,shift)
            if k in (10,22):pd.testing.assert_frame_equal(z,read_lines(q,p[:k],a[:k],k,nm,shift),check_exact=True)
            z['shift']=shift
            parts.append(z)
        rows.append(pd.concat(parts).sort_index().add_prefix(direction+'_'))
    h=pd.concat([f.loc[f.field==src,KEY],*rows],axis=1)
    np.testing.assert_allclose(h.primary_shift-h.other_shift,f.loc[h.index,'agree'],atol=2.e-5)
    assert np.isfinite(h.iloc[:,4:]).all().all()
    h.drop(columns=['primary_shift','other_shift']).to_csv(D/f'{src}_profile.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(src,h.shape,'verified positions and past-only windows')

def fit(src):
    f=setup()
    v=pd.concat([pd.read_csv(D/f'{s}_profile.csv.gz') for s in ['tr','rt','cc']])
    f=f.merge(v,on=KEY,validate='one_to_one',how='left')
    for mode in ['direct','cc','spatial']:
        paired=mode!='cc'
        models,_=inputs(f,paired)
        pre='other_' if paired else 'primary_'
        extra=[c for c in f if c.startswith(pre) and c in v]
        assert len(extra)==36 and f[extra].notna().all().all()
        tests={k:models['r30'+k]+extra for k in ('','AB','AC','BC','ABC')}
        if paired:tests['ACsingle']=models['r30AC']+[c for c in v if c.startswith('primary_')]
        q=[]
        for i,tr,te in splits(f,src,mode):
            d=f.loc[te,KEY+['other','dual','bump']].copy()
            d['fold']=i
            for tag,cols in tests.items():
                name='p'+tag
                d[name]=model(f,tr,te,cols)
                if tag in ('','AC','ABC'):
                    clf=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=7,l2_regularization=4,min_samples_leaf=40,early_stopping=False,random_state=2912)
                    clf.fit(f.loc[tr,cols],f.other[tr]>=20)
                    d[name+'_p']=clf.predict_proba(f.loc[te,cols])[:,1]
            fake=f.copy()
            groups=[ix.to_numpy() for mask in (tr,te) for ix in f.loc[mask].groupby(['k','id']).groups.values()]
            for seed in range(10 if src=='tr' and mode=='direct' else 1):
                rng=np.random.default_rng(33500+seed);idx=np.arange(len(f))
                for ix in groups:idx[ix]=rng.permutation(ix)
                assert tr.iloc[idx[tr]].all() and te.iloc[idx[te]].all()
                fake.loc[:,extra]=f[extra].to_numpy()[idx]
                d[f'fake{seed}']=model(fake,tr,te,tests['AC'])
            q.append(d)
        u=pd.concat(q).sort_values(KEY).reset_index(drop=True)
        ref=pd.read_csv(R/f'{src}_{mode}.csv.gz')
        assert u[KEY].equals(ref[KEY])
        np.testing.assert_allclose(u[['other','dual','fold']],ref[['other','dual','fold']])
        print(src,mode,((u.iloc[:,8:].filter(regex='^p[A-Za-z]*$').sub(u.other,axis=0)**2).mean()**.5).round(4).to_dict())
        u.to_csv(D/f'{src}_{mode}_line.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    if sys.argv[1]=='build':
        f=pd.read_pickle(W/'features.pkl')
        for src in ['tr','rt','cc']:build(f,src)
    else:fit(sys.argv[1])
