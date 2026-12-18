from fields32 import D,W,M,KEY,pd,np,sys
from controls import options,extra,model

def setup():
    base=extra(pd.read_pickle(W/'features.pkl'))
    df=pd.concat([pd.read_csv(D/f'{s}_fields.csv.gz') for s in ['tr','rt','cc']],ignore_index=True)
    f=base.merge(df,on=KEY,how='left',validate='one_to_one')
    assert np.array_equal(base[KEY].values,f[KEY].values)
    assert not f.filter(regex='^(dual_)?[ABC]_').isna().any().any()
    return f

def inputs(f,paired):
    rules=options(paired)
    pre='dual_' if paired else ''
    groups={letter:[col for col in f if col.startswith(pre+letter+'_')] for letter in 'ABC'}
    assert list(map(len,groups.values()))==[5,6,6]
    fields=dict(r29=rules['base'],r30=rules['full'])
    for name in ['A','B','C','AB','AC','BC','ABC']:
        g=sum([groups[c] for c in name],[])
        fields['r30'+name]=rules['full']+g
        if name in ['A','B','C','ABC']:fields['r29'+name]=rules['base']+g
    for cols in fields.values():
        assert not set(cols)&{'other','same','dual','k','x','y','id','index','field','tile','bump','V'}
        assert len(cols)==len(set(cols))
    return fields,sum(groups.values(),[])

def fit(src,mode):
    paired=mode!='cc'
    f=setup()
    models,gn=inputs(f,paired)
    nperm=20 if mode=='direct' and src=='tr' else 1
    zs=[]
    for quad in (range(4) if mode=='spatial' else [-1]):
        tr=(f.field==src)&(f.k<=18)
        te=(f.field==src)&(f.k>=20) if paired else f.field=='cc'
        if quad>=0:
            a,b=divmod(quad,2)
            tr&=~((f.y>=a*246-74)&(f.y<(a+1)*246+74)&(f.x>=b*246-74)&(f.x<(b+1)*246+74))
            te&=((f.y//246)*2+f.x//246==quad)
        if paired:assert f.k[tr].max()+1<f.k[te].min()
        assert not (tr&te).any()
        q=f.loc[te,KEY+['x','y','tile','bump','other','dual','recent']].copy()
        q['fold']=quad
        for tag,cols in models.items():
            q[tag]=model(f,tr,te,cols)
        print('fitted',src,mode,quad,q.shape,flush=True)
        keys=['field','k','id']
        groups=[v for mask in [tr,te] for v in f.loc[mask].groupby(keys).groups.values()]
        assert sum(map(len,groups))==tr.sum()+te.sum()
        x=f[gn].to_numpy()
        h=f.copy()
        for j in range(nperm):
            p=np.arange(len(f))
            rng=np.random.default_rng(32090+j)
            for v in groups:p[v]=rng.permutation(v)
            assert tr.iloc[p[tr]].all() and te.iloc[p[te]].all()
            assert np.array_equal(f[keys].values,f[keys].iloc[p].values)
            h.loc[:,gn]=x[p]
            q[f'sham{j:02d}']=model(h,tr,te,models['r30ABC'])
        zs.append(q)
    z=pd.concat(zs).sort_values(KEY).reset_index(drop=True)
    z.to_csv(D/f'{src}_{mode}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('calculated',src,mode,len(z),np.sqrt(z[list(models)].sub(z.other,axis=0).pow(2).mean()).round(5).to_dict())
if __name__=='__main__':
    src=sys.argv[1]
    for name in sys.argv[2:]:fit(src,name)
