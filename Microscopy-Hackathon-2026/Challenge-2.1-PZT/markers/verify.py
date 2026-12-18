"""Cross-check cohorts, coefficients by FWL projection, matched support and shams."""
from setup32 import D,BASE,pd,np,covars,key
d=pd.read_csv(D/'prepared.csv.gz')
fit=pd.read_csv(D/'fits.csv')
tab=pd.read_csv(D/'summary.csv').set_index('field')
matched=pd.read_csv(D/'matched.csv')
cov=pd.read_csv(D/'support.csv').set_index('field')
exposure=pd.read_csv(D/'contacts.csv')
base=pd.read_csv(BASE/'expected/reproduction.csv').set_index('field')
off=pd.read_csv(D/'offsets.csv')
assert len(off)==33 and not off.duplicated(['dx','dy']).any()
assert np.array_equal(d.mark0,np.where(d.h4_far>0,-1,d.h4_line)) and not d.duplicated(key).any()
for name,g in d.groupby('field'):
    row=tab.loc[name]
    keys=['k','id','tile',g.recent//10,g.recent2//10]
    col=covars(name)
    ref=g.groupby(keys)
    v=['activity','other']+col
    w=(g[v]-ref[v].transform('mean'))[ref.k.transform('size')>1]
    assert len(w)==base.loc[name,'h3_count']
    x=w[col].values
    m=w[['activity','other']].values
    y=m-x@np.linalg.lstsq(x,m,rcond=None)[0]
    np.testing.assert_allclose(20*y[:,0]@y[:,1]/(y[:,0]@y[:,0]),2*base.loc[name,'h3_beta_10nm'])
    h=g[g.mark0!=0].copy()
    h['group']=h.groupby(['k','id','tile',h.recent//10,h.recent2//10]).ngroup()
    groups=h.groupby('group')
    paired=(groups.mark0.transform('min')<0)&(groups.mark0.transform('max')>0)
    included=paired|((groups.mark0.transform('max')<0)&(groups.k.transform('size')>1))
    assert len(h[paired])==row.mixed_n
    assert len(h[included])==row.n
    u=h[paired]
    assert set(map(tuple,u[key].values))==set(map(tuple,matched.query('field==@name')[key].values))
    n=u.query('mark0>0')
    assert len(n)==row.n_near and n.mark0.nunique()==row.lines and len(u)-len(n)==row.n_far
    s=fit.query("field==@name and mode=='main' and shift>0")
    assert len(s)==32 and s.delta.count()==row.n_sham
    z=exposure[exposure.field==name]
    assert z.common.sum()==cov.loc[name,'common'] and z.above20.sum()==cov.loc[name,'high']
    if name=='cc':
        assert row.n_near<3 and np.isnan(row.delta)
        print('Verified CC support insufficient.')
        continue
    b=h[included].copy()
    b['a0']=(b.mark0<0)*b.activity/10
    b['a1']=(b.mark0>0)*b.activity/10
    v=['other','dual','err','a0','a1','h4_near']+col
    # Independent reparameterization with two separate slope columns, no product coefficient.
    z=b[v]-b.groupby('group')[v].transform('mean')
    coef=np.linalg.lstsq(z.values[:,3:],z.values[:,:3],rcond=None)[0]
    np.testing.assert_allclose(coef[:2,0],[row.far_beta,row.near_beta])
    np.testing.assert_allclose(coef[1]-coef[0],[row.delta,row.dual_delta,row.err_delta])
    assert s.delta.min()<=row.delta<=s.delta.max() and row.line_lo<0<row.line_hi
    print('Verified',name,'H3 coefficient, directional markers, matched cells, slopes and 32 translations.')
for path in sorted((BASE/'expected').glob('*.csv')):
    expected=pd.read_csv(path)
    result=pd.read_csv(D/path.name)[expected.columns]
    pd.testing.assert_frame_equal(result,expected,check_dtype=False,check_exact=False,rtol=1.e-7,atol=1.e-7)
    nums=expected.select_dtypes(include='number').columns
    err=np.nanmax(np.abs(result[nums]-expected[nums]).values)
    print('Verified',path.name,len(result),'rows. Maximum absolute numeric difference',err)
