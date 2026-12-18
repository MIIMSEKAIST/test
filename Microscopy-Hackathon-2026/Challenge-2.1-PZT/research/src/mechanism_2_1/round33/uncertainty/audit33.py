"""Paired sensitivity analyses on the existing R32 regression predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D.parents[1]/'round32/regress'
models=['r30ABC','r30BC','r30AC','r30AB','r30']
contrasts=['A','B','C','ABC']
def groups(q):
    scale=15.625 if q.field.iat[0]=='cc' else 19.53125
    x=(q.x.to_numpy()*scale//1000).astype(int)
    y=(q.y.to_numpy()*scale//1000).astype(int)
    np.testing.assert_array_equal(q.tile,x+y*100)
    half=124 if q.field.iat[0]=='cc' else 246
    return dict(tile=x+y*100,region=(x//2)+100*(y//2),quad=(q.x.to_numpy()>=half).astype(int)+2*(q.y.to_numpy()>=half))
def subsets(q,codes):
    k=q.k.to_numpy()
    yield 'all',-1,-1,np.ones(len(q),bool)
    for a,z in codes.items():
        for t in np.unique(z):yield a,-1,t,z!=t
    for length in (3,6):
        for start in range(k.min(),k.max()+2-length):
            window=(k>=start)&(k<start+length)
            yield 'time'+str(length),start,-1,~window
            yield 'only'+str(length),start,-1,window
            if length==6:
                for t in np.unique(codes['region']):
                    yield 'joint',start,t,(~window)&(codes['region']!=t)
def report(p,kind,rms,selected,hit,strict,n,extra):
    for j,m in enumerate(contrasts,1):
        yield dict(**p,which=m,kind=kind,n=n,chosen=selected,full=rms[0],removed=rms[j],
                gain=rms[j]-rms[0],relative_pct=100*(rms[j]-rms[0])/rms[j],hits=hit[0],more=hit[0]-hit[j],
                strict=strict[0],strict_delta=strict[0]-strict[j],**extra)
def sensitivity(q,p,codes):
    train=q[models].to_numpy()
    other=q.other.to_numpy()
    dual=q.dual.to_numpy()
    indices=np.arange(len(q))
    err=(train-other[:,None])**2
    ordered=[]
    for _,ix in q.groupby('k').indices.items():
        ordered.append(ix[np.argsort(-train[ix],axis=0,kind='stable')])
    late=q.k.to_numpy()
    rank=np.vstack(ordered)
    assert np.all(late[rank]==late[:,None])
    k=late-late.min()
    for tag,start,tile,use in subsets(q,codes):
        n=use.sum()
        if not n:continue
        count=np.bincount(k[use],minlength=k.max()+1)
        take=np.rint(count*.1).astype(int)
        prefix=count.cumsum()-count
        if tag.startswith(('time','only')) or tag=='all':
            top=np.vstack([a[:t] for a,t in zip(ordered,take)])
        else:
            # Re-rank every remaining observation within its frame after dropping a region.
            keep=use[rank]
            chosen=keep&(np.cumsum(keep,axis=0)<=(prefix+take)[k,None])
            top=rank.T[chosen.T].reshape(len(models),-1).T
        assert len(top)==take.sum()
        h=(other[top]>=20).sum(0)
        s=(dual[top]>=20).sum(0)
        rms=np.sqrt(err[use].mean(0))
        yield from report(p,tag,rms,len(top),h,s,n,dict(first=start,tile=tile))
def weighted(q,p,codes,rng):
    err=(q[models].to_numpy()-q.other.to_numpy()[:,None])**2
    for tag,a in dict(time=q.k.to_numpy(),**codes).items():
        ids=np.unique(a)
        mass=np.array([(a==i).sum() for i in ids],float)
        sse=np.stack([err[a==i].sum(0) for i in ids])
        equal=np.sqrt((sse/mass[:,None]).mean(0))
        per=np.sqrt(sse/mass[:,None])
        for j,m in enumerate(contrasts,1):
            delta=per[:,j]-per[:,0]
            yield 'weight',dict(**p,kind=tag,which=m,groups=len(ids),effective=mass.sum()**2/(mass@mass),
                min_group=mass.min(),max_group=mass.max(),equal_gain=equal[j]-equal[0],
                wins=(delta>0).sum(),loss=(delta<0).sum(),best=delta.max(),worst=delta.min())
        if tag=='quad':continue
        for length in ([3,6] if tag=='time' else [1]):
            b=5000;n=len(ids)
            if tag=='time':assert (np.diff(ids)==1).all()
            start=rng.integers(0,n-length+1,size=(b,(n+length-1)//length))
            idx=(start[:,:,None]+np.arange(length)[None,None,:]).reshape(b,-1)[:,:n]
            rms=np.sqrt(sse[idx].sum(1)/mass[idx].sum(1)[:,None])
            for j,m in enumerate(contrasts,1):
                x=rms[:,j]-rms[:,0]
                lo,mid,hi=np.quantile(x,[.025,.5,.975])
                yield 'resample',dict(**p,kind=tag+str(length) if tag=='time' else tag,which=m,draws=b,
                           group_count=n,lo=lo,median=mid,hi=hi)
def exchanges(q,p):
    cut=(q.groupby('k').k.transform('size')*.1).round()
    top=q.groupby('k')[models].rank(ascending=False,method='first').le(cut,axis=0)
    for name,model in zip(contrasts,models[1:]):
        new=top.r30ABC & ~top[model]
        lost=~top.r30ABC & top[model]
        assert new.sum()==lost.sum()
        yield dict(**p,which=name,replaced=new.sum(),found=(new&(q.other>=20)).sum(),
            missed=(lost&(q.other>=20)).sum(),strict_found=(new&(q.dual>=20)).sum(),
            strict_missed=(lost&(q.dual>=20)).sum())
def main():
    rows=[];changes=[];out={'weight':[],'resample':[]}
    rng=np.random.default_rng(33001)
    for src in ['tr','rt']:
        for mode in ['direct','spatial','cc']:
            q=pd.read_csv(R/f'{src}_{mode}.csv.gz')
            p=dict(src=src,mode=mode)
            assert not q.duplicated(['k','id','index']).any()
            codes=groups(q)
            if mode=='spatial':np.testing.assert_array_equal(codes['quad'],q.fold)
            rows.extend(sensitivity(q,p,codes))
            changes.extend(exchanges(q,p))
            for tag,d in weighted(q,p,codes,rng):out[tag].append(d)
            print(src,mode,len(rows),flush=True)
    z=pd.DataFrame(rows)
    z.to_csv(D/'subsets.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    full=z[z.kind=='all'].copy()
    full.to_csv(D/'full.csv',index=False)
    pd.DataFrame(changes).to_csv(D/'changes.csv',index=False)
    for tag,v in out.items():pd.DataFrame(v).to_csv(D/f'{tag}.csv',index=False)
    s=z.groupby(['src','mode','which','kind'],sort=False).agg(runs=('n','size'),min_n=('n','min'),min_chosen=('chosen','min'),
        max_chosen=('chosen','max'),min_gain=('gain','min'),max_gain=('gain','max'),positive=('gain',lambda v:(v>0).sum()),
        min_hits=('more','min'),max_hits=('more','max'),min_strict=('strict_delta','min'),max_strict=('strict_delta','max'))
    s.to_csv(D/'ranges.csv')
    print(full[['src','mode','which','gain','relative_pct','more','strict_delta']].round(4).to_string(index=False))
if __name__=='__main__':main()
