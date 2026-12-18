from pathlib import Path
import pandas as pd, numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]/'round33'
a=pd.read_csv(D/'scores.csv')
b=pd.read_csv(D/'frames.csv')
for s in ['tr','rt']:
    for m in ['direct','cc','spatial']:
        t=pd.read_csv(D/f'{s}_{m}.csv.gz')
        ref=pd.read_csv(R/f'{s}_{m}_amp.csv.gz')
        pd.testing.assert_frame_equal(t[ref.columns[:8]],ref.iloc[:,:8])
        shared=['none','amp','now','change']
        np.testing.assert_allclose(t[shared],ref[shared],atol=1e-10)
        cols=t.columns[8:]
        assert len(cols)==(13 if m=='cc' else 16)
        assert t[cols].ge(0).all().all() and t[cols].le(100).all().all()
        for sub,v in [('all',t)]+([('outside',t[~t.bump])] if m!='cc' else []):
            z=a[(a.src==s)&(a['mode']==m)&(a.subset==sub)].set_index('model').loc[cols]
            k=b[(b.src==s)&(b['mode']==m)]
            err=(v[cols].values-v.other.values[:,None])**2
            np.testing.assert_allclose(z.rmse,np.sqrt(err.mean(0)))
            if m=='spatial':
                np.testing.assert_allclose(z.equal_quad,np.sqrt(np.mean([err[v.fold==i].mean(0) for i in range(4)],axis=0)))
            hits=np.zeros((2,len(cols)),int)
            for day,seg in v.groupby('k'):
                n=round(.1*len(seg))
                order=np.argsort(-seg[cols].values,axis=0,kind='stable')[:n]
                counts=np.array([(seg[x].to_numpy()[order]>=20).sum(0) for x in ['other','dual']])
                hits+=counts
                if sub=='all':
                    r=k[k.k==day].set_index('model').loc[cols]
                    np.testing.assert_array_equal(r[['hits','strict']].values,counts.T)
                    np.testing.assert_allclose(r.rmse,np.sqrt(np.mean((seg[cols].values-seg.other.values[:,None])**2,axis=0)))
            np.testing.assert_array_equal(z[['hits','strict']].values,hits.T)
        print(s,m,'verified cohort, four references, per-frame ranks, hits, RMSE and equal quadrant score',len(t),len(cols))
o=pd.read_csv(D/'omit6.csv')
assert len(o)==30
for (s,m),e in o.groupby(['src','mode']):
    t=pd.read_csv(D/f'{s}_{m}.csv.gz')
    for _,r in e.iterrows():
        vals=[]
        for day in range(t.k.min(),t.k.max()-4):
            v=t[~t.k.between(day,day+5)]
            vals.append(np.mean((v.other-v[r.base])**2)**.5-np.mean((v.other-v[r.candidate])**2)**.5)
        np.testing.assert_allclose([r.min_gain,r.max_gain],[min(vals),max(vals)],atol=1.e-12)
print('Verified all 30 leave-six-out ranges')
sg=pd.read_csv(D/'sign.csv')
assert len(sg)==90 and (sg[sg.lag==1].opposite==0).all()
np.testing.assert_allclose(sg.opposite/sg.n,sg.fraction)
for s in ('tr','rt','cc'):
    u=pd.read_csv(R/f'{s}_profile.csv.gz')
    if s!='cc':u=u[u.k>=20]
    for _,r in sg[sg.src==s].iterrows():
        j=[-60,-20,10,30,60,90].index(r.offset)
        z=u[f'{r.profile}_phase_now_{j}'].to_numpy().copy()
        if r.lag>1:z-=u[f'{r.profile}_phase_move_{j}'].to_numpy()
        if r.lag>2:z-=u[f'{r.profile}_phase_past_{j}'].to_numpy()
        assert len(z)==r.n and np.count_nonzero(z*r.offset<0)==r.opposite
print('Verified sign history on both sides, 90 profiles')
