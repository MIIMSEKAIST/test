"""Paired out-of-time comparison. R32 predictions read only as references."""
from geometry import D,R,KEY,pd,np,sys
from fit32 import setup,inputs,model

def dataset():
    f=setup()
    u=pd.concat([pd.read_csv(D/f'{s}_geometry.csv.gz') for s in ['tr','rt','cc']],ignore_index=True)
    x=f.merge(u,on=KEY,how='left',validate='one_to_one')
    assert x[KEY].equals(f[KEY]) and x[u.columns].notna().all().all()
    return x

def rules(f,paired):
    prev,_=inputs(f,paired)
    base=prev['r30']
    p='dual_' if paired else ''
    a,b,c=[[v for v in f if v.startswith(p+h+'x_')] for h in 'ABC']
    assert list(map(len,[a,b,c]))==[7,8,8]
    sets={'base':base,'ac':prev['r30AC'],'abc':prev['r30ABC'],'wide':prev['r30AC']+a+c,
          'full':prev['r30ABC']+a+b+c,'shape':prev['r30AC']+a,'ring':prev['r30AC']+c}
    for k,v in sets.items():
        assert len(v)==len(set(v)) and not set(v)&{'k','V','bump','other','same','dual','x','y','id','tile','field'}
    return sets,a+c

def splits(f,src,mode):
    for quad in (range(4) if mode=='spatial' else [-1]):
        tr=(f.field==src)&(f.k<=18)
        te=(f.field==src)&(f.k>=20) if mode!='cc' else f.field=='cc'
        if quad>=0:
            a,b=divmod(quad,2)
            outside=~((f.y>=a*246-74)&(f.y<(a+1)*246+74)&(f.x>=b*246-74)&(f.x<(b+1)*246+74))
            tr&=outside;te&=((f.y//246)*2+f.x//246==quad)
        assert not (tr&te).any()
        if mode!='cc':assert f.k[tr].max()+1<f.k[te].min()
        yield quad,tr,te

def assemble(f,src,mode):
    sets,ext=rules(f,mode!='cc')
    rows=[]
    for fold,tr,te in splits(f,src,mode):
        d=f.loc[te,KEY+['other','dual','bump']].copy()
        d['fold']=fold
        for name,cols in sets.items():d[name]=model(f,tr,te,cols)
        fake=f.copy()
        groups=[ix.to_numpy() for mask in (tr,te) for ix in f.loc[mask].groupby(['k','id']).groups.values()]
        for i in range(10 if src=='tr' and mode=='direct' else 1):
            rng=np.random.default_rng(3300+i)
            idx=np.arange(len(f))
            for ix in groups:idx[ix]=rng.permutation(ix)
            assert tr.iloc[idx[tr]].all() and te.iloc[idx[te]].all()
            fake.loc[:,ext]=f[ext].to_numpy()[idx]
            d[f'fake{i}']=model(fake,tr,te,sets['wide'])
        print(src,mode,fold,len(d),flush=True)
        rows.append(d)
    u=pd.concat(rows).sort_values(KEY).reset_index(drop=True)
    ref=pd.read_csv(R/f'{src}_{mode}.csv.gz')
    assert u[KEY].equals(ref[KEY])
    np.testing.assert_allclose(u[['other','dual','fold']],ref[['other','dual','fold']])
    np.testing.assert_allclose(u[['base','ac','abc']],ref[['r30','r30AC','r30ABC']])
    tag='tree'
    u.to_csv(D/f'{src}_{mode}_{tag}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(((u.iloc[:,8:].filter(regex='^(base|ac|abc|wide|full|shape|ring|fake0)$').sub(u.other,axis=0)**2).mean()**.5).round(4).to_dict(),flush=True)

if __name__=='__main__':
    f=dataset()
    for mode in ['direct','cc','spatial']:assemble(f,sys.argv[1],mode)
