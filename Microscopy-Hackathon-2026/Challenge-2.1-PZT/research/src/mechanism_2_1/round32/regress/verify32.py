"""Reproduce model comparisons independently of the fit and scoring code."""
from fields32 import D,M,W,pd,np,KEY
def main():
    s=pd.read_csv(D/'summary.csv')
    c=pd.read_csv(D/'contribution.csv')
    out=[]
    for src in ['tr','rt']:
        f=pd.read_csv(D/f'{src}_follow.csv')
        for mode in ['direct','cc','spatial']:
            q=pd.read_csv(D/f'{src}_{mode}.csv.gz')
            assert not q.duplicated(KEY).any()
            assert q.field.eq(src if mode!='cc' else 'cc').all()
            assert q.k.min()==(4 if mode=='cc' else 20)
            assert q.k.max()==(19 if mode=='cc' else 37)
            if mode=='spatial':assert ((q.y//246)*2+q.x//246==q.fold).all()
            g=s.query('src==@src and mode==@mode and subset=="all"').set_index('model')
            for v in g.itertuples():
                m=v.Index
                err=q[m]-q.other
                np.testing.assert_allclose(np.linalg.norm(err)/np.sqrt(len(q)),v.rmse)
                take=pd.concat([b.nlargest(round(.1*len(b)),m) for _,b in q.groupby('k')])
                assert (len(take),sum(take.other>=20),sum(take.dual>=20))==(v.chosen,v.hits,v.strict_hits)
                assert q[m].between(0,100).all()
                if mode=='spatial':
                    rms=q.assign(se=err**2).groupby('fold').se.mean()**.5
                    out.append(dict(src=src,model=m,pooled=v.rmse,mean_quadrant_rmse=rms.mean(),
                                    equal_weight_rmse=np.sqrt((rms**2).mean()),**{f'q{i}':x for i,x in rms.items()}))
            if src=='tr' and mode=='direct':
                sham=g[g.index.str.startswith('sham')]
                assert len(sham)==20 and sham.rmse.min()>g.loc['r30ABC','rmse']
            for v in f.query('mode==@mode and subset=="all" and model.str.startswith("r30")',engine='python').itertuples():
                np.testing.assert_allclose(v.rmse,g.loc[v.model,'rmse'])
                assert v.hits==g.loc[v.model,'hits']
            for v in c.query('src==@src and mode==@mode and subset=="all"').itertuples():
                np.testing.assert_allclose(g.loc[v.base,'rmse']-g.loc[v.new,'rmse'],v.gain)
            print('Verified prior cohorts and forecasts, scores and hit counts:',src,mode,len(q))
    t=pd.DataFrame(out)
    t.to_csv(D/'quadrants.csv',index=False)
    print(t.query("model in ['r30','r30ABC']").round(3).to_string(index=False))
if __name__=='__main__':main()
