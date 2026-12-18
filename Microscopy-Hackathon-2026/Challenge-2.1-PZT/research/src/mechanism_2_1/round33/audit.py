from fit import splits,setup,inputs,model,KEY,pd,np,D,R,sys

def audit(src,mode):
    f=setup()
    v=pd.concat([pd.read_csv(D/f'{s}_profile.csv.gz') for s in ['tr','rt','cc']])
    f=f.merge(v,on=KEY,validate='one_to_one',how='left')
    paired=mode!='cc'
    models,_=inputs(f,paired)
    cols=models['r30ABC']
    sig=[c for c in v if c.startswith('other_' if paired else 'primary_')]
    tests={'ref':[],'joint':sig,'one':[c for c in sig if '_now_' in c],
           'phase':[c for c in sig if '_phase_' in c],'amp':[c for c in sig if '_amp_' in c]}
    if paired:tests['primary']=[c for c in v if c.startswith('primary_')]
    nperm=20 if mode=='direct' else 3
    q=[]
    for fold,tr,te in splits(f,src,mode):
        d=f.loc[te,KEY+['other','dual','x','y','bump']].copy()
        for key,add in tests.items():d[key]=model(f,tr,te,cols+add)
        if mode=='direct':
            for k in range(4,19,3):
                train=tr&~f.k.between(k,k+2)
                d[f'b{k}']=model(f,train,te,cols)
                d[f'j{k}']=model(f,train,te,cols+sig)
        h=f.copy()
        groups=[ix.to_numpy() for mask in [tr,te] for ix in f.loc[mask].groupby(['k','id']).groups.values()]
        for j in range(nperm):
            rng=np.random.default_rng(33800+j)
            idx=np.arange(len(f))
            for ix in groups:idx[ix]=rng.permutation(ix)
            assert tr.iloc[idx[tr]].all() and te.iloc[idx[te]].all()
            h.loc[:,sig]=f[sig].to_numpy()[idx]
            d[f'perm{j}']=model(h,tr,te,cols+sig)
        q.append(d)
    u=pd.concat(q).sort_values(KEY).reset_index(drop=True)
    for t,ref,col in [('tree','ref','abc'),('line','joint','pABC')]:
        check=pd.read_csv(D/f'{src}_{mode}_{t}.csv.gz')
        assert u[KEY].equals(check[KEY])
        np.testing.assert_allclose(u[ref],check[col])
    u.to_csv(D/f'{src}_{mode}_audit.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(src,mode,(((u[list(tests)].sub(u.other,axis=0))**2).mean()**.5).round(5).to_dict())

def summarize():
    rows=[]
    for src in ['tr','rt']:
        for mode in ['direct','spatial','cc']:
            u=pd.read_csv(D/f'{src}_{mode}_audit.csv.gz')
            size=2000 if mode!='cc' else 1000
            nm=19.53125 if mode!='cc' else 15.625
            tile=(u.x*nm//size+100*(u.y*nm//size)).astype(int)
            def add(group,case,b,w,test=None):
                a=u if test is None else u[test]
                v=np.sqrt(((a[[b,w]].sub(a.other,axis=0))**2).mean())
                rows.append(dict(src=src,mode=mode,group=group,case=str(case),n=len(a),ref=v[b],score=v[w],gain=v[b]-v[w]))
            for c in ['joint','phase','amp','one','primary']:
                if c in u:add('feature',c,'ref',c)
            for c in [k for k in u if k.startswith('perm')]:add('shuffle',c,'ref',c)
            if mode=='direct':
                for k in range(4,19,3):add('exclude_train',k,'b'+str(k),'j'+str(k))
            for k in range(u.k.min(),u.k.max()-4):add('exclude_time',k,'ref','joint',~u.k.between(k,k+5))
            for t in sorted(tile.unique()):add('exclude_region',t,'ref','joint',tile!=t)
    s=pd.DataFrame(rows)
    s.to_csv(D/'audit.csv',index=False)
    print(s[s.group=='feature'].pivot(index=['src','mode'],columns='case',values='score').round(4))
    print(s[s.group!='feature'].groupby(['src','mode','group']).gain.agg(['size','min','max']).round(4))
if __name__=='__main__':
    if len(sys.argv)==3:audit(sys.argv[1],sys.argv[2])
    else:summarize()
