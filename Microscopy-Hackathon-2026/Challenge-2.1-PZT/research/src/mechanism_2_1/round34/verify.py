from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
R=D.parent/'round33'
key=['field','k','id','index']
scores=pd.read_csv(D/'summary.csv')
f=pd.read_pickle(D.parent/'round30/width/features.pkl')
for src in ['tr','rt','cc']:
    g=pd.read_csv(D/f'{src}_motion.csv.gz')
    r=pd.read_csv(R/f'{src}_profile.csv.gz')
    v=f[(f.field==src)&f.earlier].sort_values(key)
    g=g.sort_values(key)
    assert np.array_equal(v[key],g[key])
    t=g[key].merge(r,on=key,validate='one_to_one')
    for side,suffix in [('primary',''),('other','2')]:
        for tag,c in [('move','recent'),('past','prior')]:
            np.testing.assert_allclose(g[side+'_d_'+tag],v[c+suffix],atol=3e-5)
            def part(p):return g[[side+'_'+p+'_'+tag+'_'+str(i) for i in range(6)]].values
            np.testing.assert_allclose(part('shift')+part('resid'),part('fixed'),atol=1e-10)
            if tag=='move':np.testing.assert_allclose(part('resid'),part('follow'),atol=1e-10)
            np.testing.assert_allclose(part('fixed'),t[[side+'_amp_'+tag+'_'+str(i) for i in range(6)]],atol=5e-6)
    print('Measured displacement, R33 profiles and decomposition verified',src,len(g))
for src in ['tr','rt']:
    for mode in ['direct','spatial','cc']:
        z=pd.read_csv(D/f'{src}_{mode}.csv.gz')
        s=scores[(scores.src==src)&(scores['mode']==mode)]
        r=pd.read_csv(R/f'{src}_{mode}_amp.csv.gz')
        v=r.merge(f.loc[f.earlier,key],on=key,validate='one_to_one')
        assert z[key].equals(v[key])
        np.testing.assert_allclose(z[['other','dual','r33_now','r33_amp']],v[['other','dual','now','amp']])
        if mode=='spatial':assert ((z.y//246)*2+z.x//246==z.fold).all()
        for subset,g in s.groupby('subset'):
            idx={'all':z.k>0,'outside':~z.bump,'slow':(z[['recent','prior','recent2','prior2']].abs()<=20).all(axis=1),
                 'agree':(z.agree.abs()<=10)&((z.recent2-z.recent).abs()<=10)&((z.prior2-z.prior).abs()<=10)}
            idx['fast']=~idx['slow']
            size,nm=(248,15.625) if mode=='cc' else (492,19.53125)
            idx['interior']=(z[['x','y']].min(axis=1)*nm>=800)&((size-z[['x','y']].max(axis=1))*nm>=800)
            u=z[idx[subset]]
            cols=g.model.tolist()
            assert len(cols)==12 and g.n.eq(len(u)).all()
            err=u[cols].values-u.other.values[:,None]
            np.testing.assert_allclose(np.linalg.norm(err,axis=0)/np.sqrt(len(u)),g.rmse)
            np.testing.assert_allclose(np.mean(abs(err),axis=0),g.mae)
            chosen=0;hits=np.zeros(len(cols));dual=np.zeros(len(cols))
            for k,q in u.groupby('k'):
                n=round(len(q)/10)
                rank=np.argsort(-q[cols].values,axis=0,kind='stable')[:n]
                hits+=(q.other.values[rank]>=20).sum(0)
                dual+=(q.dual.values[rank]>=20).sum(0)
                chosen+=n
            assert g.picks.eq(chosen).all()
            np.testing.assert_array_equal(g.hits,hits)
            np.testing.assert_array_equal(g.strict,dual)
        print('Verified cohort, scores and top-10% budgets',src,mode,len(z))
