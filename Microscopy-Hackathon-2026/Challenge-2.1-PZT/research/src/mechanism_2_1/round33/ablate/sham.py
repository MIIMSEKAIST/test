from train import np,pd,KEY,D,sys,setup,specs,model
def evaluate(src):
    df=setup()
    f=df.loc[df.field==src].copy().reset_index(drop=True)
    use=specs(True)
    motion=use['r30'][len(use['shape']):]
    assert len(motion)==8 and all(col.startswith(('along_','scatter_')) for col in motion)
    tr=f.k<=18;te=f.k>=20
    test=f.loc[te,KEY+['other','dual']].copy()
    z=f[motion].to_numpy()
    mask=np.isnan(z)
    code=mask@2**np.arange(len(motion))
    groups=f.groupby(['k','id',code]).indices
    out=[]
    for n in range(10):
        rng=np.random.default_rng(33020+n)
        ids=np.arange(len(z))
        for ix in groups.values():ids[ix]=rng.permutation(ix)
        assert np.array_equal(mask[ids],mask)
        assert np.array_equal(f[['k','id']].values[ids],f[['k','id']].values)
        f.loc[:,motion]=z[ids]
        row=dict(src=src,seed=n,changed=np.mean(np.any(np.nan_to_num(z)!=np.nan_to_num(z[ids]),axis=1)))
        for tag in ['AC','ABC']:
            test['pred']=model(f,tr,te,use['r30'+tag])
            row['rmse_'+tag]=np.sqrt(np.mean((test.pred-test.other)**2))
            top=test.groupby('k').pred.rank(method='first',ascending=False)<=(test.groupby('k').k.transform('size')*.1).round()
            row['hits_'+tag]=(top&(test.other>=20)).sum()
        row['gain']=row['rmse_AC']-row['rmse_ABC']
        row['delta_hits']=row['hits_ABC']-row['hits_AC']
        out.append(row)
    d=pd.DataFrame(out)
    d.to_csv(D/f'{src}_sham.csv',index=False)
    print(d.select_dtypes('number').agg(['min','median','max']))
if __name__=='__main__':evaluate(sys.argv[1])
