"""Read the exported observations again and fit by partitioned regression."""
from read33 import D,np,pd,options,KEY
q=pd.read_csv(D/'used.csv.gz')
assert not q.duplicated(KEY).any()
main=pd.read_csv(D/'summary.csv')
drop=pd.read_csv(D/'drops.csv')
for src,z in q.groupby('field'):
    cols=list('ABC')+['other','dual']+options(src!='cc')['full']
    keys=['k','id','tile',z.recent//10]
    if src!='cc': keys.append(z.recent2//10)
    g=z.groupby(keys)
    assert g.size().min()>=2
    v=(z[cols]-g[cols].transform('mean')).values
    a,b=v[:,:5],v[:,5:]
    z0=a-b@np.linalg.lstsq(b,a,rcond=None)[0]
    bet=np.linalg.lstsq(z0[:,:3],z0[:,3:],rcond=None)[0]
    t=main[main.field==src].sort_values('key')
    assert (t.n==len(z)).all()
    np.testing.assert_allclose(t[['beta','strict']].values,bet,atol=1e-6)
    for c in ['k','tile']:
        u=drop[(drop['mode']=='leave')&(drop.field==src)&(drop.kind==c)]
        assert len(u)==3*z[c].nunique()
        np.testing.assert_allclose(t[[c+'_lo',c+'_hi']],u.groupby('key').beta.agg(['min','max']))
    print(src,len(z),g.ngroups,z.k.nunique(),z.tile.nunique(), 'estimated coefficients and omissions match')
s=pd.read_csv(D/'bvalue.csv').set_index('subset')
for key,x in s.groupby(['src','mode','before']):
    for cut in [('good','sparse'),('idle','active')]:
        z=x.loc[list(cut)]
        assert z.n.sum()==x.loc['all','n']
        for c in ['start','end']:
            np.testing.assert_allclose(np.average(z[c]**2,weights=z.n),x.loc['all',c]**2)
np.testing.assert_allclose(s.start-s.end,s.gain)
print('PASS',len(s),'paired B comparisons')
