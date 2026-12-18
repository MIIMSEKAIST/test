from pair import D,np,pd,read,nd
def verify(src):
    t=pd.read_csv(D/'summary.csv').query("src==@src")
    h=pd.read_csv(D/f'{src}_pairs.csv.gz')
    f,nm=read('CC' if src=='cc' else 'HH')
    a=f['ta' if src=='tr' else 'a']
    signs=[]
    for key in (['trace','p'] if src=='tr' else ['p','trace'] if src=='rt' else ['p']):
        p=f[key].real
        s=nd.gaussian_filter(p,(0,20/nm,20/nm))
        signs.append(s)
        for k,z in h.groupby('k'):
            for col in 'ec':
                y,x=z[col+'y'].values,z[col+'x'].values
                assert (s[:k,y,x]>0).all() and (p[k-3:k,y,x]>0).all()
                for dt in range(-4,2):np.testing.assert_allclose(a[k+dt,y,x],z[col+'a'+str(dt)])
    for k,z in h.groupby('k'):
        for col in 'ec':
            v=signs[-1][k:k+2,z[col+'y'],z[col+'x']]
            assert ((v<0).all(axis=0)==(col=='e')).all()
    for (k,kind),z in h.groupby(['k','kind']):
        coords=[(r,s) for p in ['e','c'] for r,s in zip(z[p+'x'],z[p+'y'])]
        assert len(set(coords))==2*len(z)
    sep=np.hypot(h.ex-h.cx,h.ey-h.cy)*nm
    assert np.all((sep>=80)&(sep<=600))
    assert (abs(h.ewall0-h.cwall0)<=10.00001).all()
    z=h[h.kind=='full']
    for c,lim in zip(['wall1','wall2','ph','rp'],[20,30,.15,.25]):
        assert abs(z['e'+c]-z['c'+c]).max()<=lim+1.e-6
    for r in t.query("subset=='all'").itertuples():
        q=h[h.kind==r.kind]
        if src!='cc':q=q[(q.k>=20)==(r.epoch=='late')]
        assert len(q)==r.n
        np.testing.assert_allclose((q['ea-1']-q['ca-1']).mean()-(q['ea-2']-q['ca-2']).mean(),r.pre,atol=1.e-7)
    print(src,len(h),'pairs across designs. Eligibility, persistence, allocation, calipers, source amplitude, mean changes verified')
for src in ['tr','rt','cc']:verify(src)
