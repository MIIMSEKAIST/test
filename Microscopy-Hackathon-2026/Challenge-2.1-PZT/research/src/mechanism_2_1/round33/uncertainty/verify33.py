"""Independent pandas rerank of fixed and representative joint/drop subsets."""
from audit33 import D,R,np,pd,models,contrasts
r=pd.read_csv(D/'full.csv')
changes=pd.read_csv(D/'changes.csv')
assert np.array_equal(changes[['src','mode','which']],r[['src','mode','which']])
assert (changes.found-changes.missed==r.more).all()
assert (changes.strict_found-changes.strict_missed==r.strict_delta).all()
orig=pd.read_csv(R/'summary.csv').query('subset=="all"')
a=pd.read_csv(D/'subsets.csv.gz')
w=pd.read_csv(D/'weight.csv')
res=pd.read_csv(D/'resample.csv')
assert len(res)==96 and (res.lo<=res['median']).all() and (res.hi>=res['median']).all()
for (src,mode),g in r.groupby(['src','mode']):
    h=orig[(orig.src==src)&(orig['mode']==mode)].set_index('model')
    q=pd.read_csv(R/f'{src}_{mode}.csv.gz')
    for j,c in enumerate(contrasts,1):
        d=g[g.which==c].iloc[0]
        v=h.loc[models[j]];full=h.loc['r30ABC']
        np.testing.assert_allclose(d.gain,v.rmse-full.rmse,atol=1.e-9)
        assert d.n==full.n and d.chosen==full.chosen
        assert d.more==full.hits-v.hits and d.strict_delta==full.strict_hits-v.strict_hits
        if mode=='spatial':
            result=pd.read_csv(R/'quadrants.csv').query('src==@src').set_index('model')
            delta=result.loc[models[j],'equal_weight_rmse']-result.loc['r30ABC','equal_weight_rmse']
            np.testing.assert_allclose(delta,w.query('src==@src and mode==@mode and kind=="quad" and which==@c').equal_gain.item())
    subset=a.query('src==@src and mode==@mode and kind in ["joint","tile","time3","time6"]')
    for tag,b in subset.groupby('kind'):
        for rec in b.iloc[[0,len(b)//2,-1]].itertuples():
            ok=np.ones(len(q),dtype=bool)
            if rec.first>=0:ok&=~q.k.between(rec.first,rec.first+(2 if tag=='time3' else 5))
            if tag=='joint':ok&=((q.tile%100)//2+100*(q.tile//200))!=rec.tile
            if tag=='tile':ok&=q.tile!=rec.tile
            f=q[ok].copy()
            assert len(f)==rec.n
            methods=['r30ABC',models[1+contrasts.index(rec.which)]]
            ords=f.groupby('k')[methods].rank(ascending=False,method='first')
            count=(.1*f.groupby('k').k.transform('size')).round()
            top=ords.le(count,axis=0)
            hits=top.mul(f.other>=20,axis=0).sum()
            strict=top.mul(f.dual>=20,axis=0).sum()
            assert top.sum().eq(rec.chosen).all()
            assert hits[methods[0]]-hits[methods[1]]==rec.more
            assert strict[methods[0]]-strict[methods[1]]==rec.strict_delta
            rms=np.sqrt(f[methods].sub(f.other,axis=0).pow(2).mean())
            np.testing.assert_allclose(rms[methods[1]]-rms[methods[0]],rec.gain,atol=1.e-9)
    print(src,mode,'verified all R32 RMSE and hit differences, held-field weighting and 12 drop/rerank checks.')
