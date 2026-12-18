from train import np,pd,D,KEY,BASE,R,specs
def main():
    s=pd.read_csv(D/'scores.csv')
    d=pd.read_csv(D/'effects.csv')
    assert len(s)==24*12 and len(d)==9*12
    for src in ['tr','rt']:
        neg=pd.read_csv(D/f'{src}_sham.csv')
        assert neg.seed.nunique()==len(neg)==10
        np.testing.assert_allclose(neg.gain,neg.rmse_AC-neg.rmse_ABC)
        assert (neg.delta_hits==neg.hits_ABC-neg.hits_AC).all()
        for mode in ['direct','spatial','cc']:
            z=pd.read_csv(D/f'{src}_{mode}.csv.gz')
            x=pd.read_csv(R/f'{src}_{mode}.csv.gz')
            assert np.array_equal(z[KEY],x[KEY])
            np.testing.assert_allclose(z[['r29','r30','other','dual','fold']],x[['r29','r30','other','dual','fold']])
            q=s.query('src==@src and mode==@mode')
            e=d.query('src==@src and mode==@mode')
            models=specs(mode!='cc')
            assert len(models)==24
            for sub,g in q.groupby('subset'):
                tab=g.set_index('model')
                a=z[~z.bump] if sub=='omit' else z
                for v in g.itertuples():
                    assert v.model in models
                    pred=a[v.model]
                    err=(pred-a.other)**2
                    if sub=='equal_quadrants':
                        np.testing.assert_allclose(v.rmse,np.sqrt(np.mean([err[a.fold==j].mean() for j in range(4)])))
                    else:
                        np.testing.assert_allclose(v.rmse,np.sqrt(err.mean()))
                        picks=pd.concat([b.nlargest(round(.1*len(b)),v.model) for k,b in a.groupby('k')])
                        assert (v.selected,v.hits,v.strict)==(len(picks),sum(picks.other>=20),sum(picks.dual>=20))
                for b in BASE:
                    ts=e[(e.subset==sub)&(e.baseline==b)]
                    np.testing.assert_allclose(ts.shapley.sum(),tab.loc[b,'rmse']-tab.loc[b+'ABC','rmse'])
                    for v in ts.itertuples():
                        before=b+'ABC'.replace(v.group,'')
                        np.testing.assert_allclose(v.last,tab.loc[before,'rmse']-tab.loc[b+'ABC','rmse'])
                        if sub!='equal_quadrants':
                            assert v.last_hits==tab.loc[b+'ABC','hits']-tab.loc[before,'hits']
            print('Verified cohort, reference, 24 equal-size additions, rankings, gains and omission contrasts',src,mode)
        print('Verified 10 shuffles',src)
if __name__=='__main__':main()
