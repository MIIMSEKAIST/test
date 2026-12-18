"""Measure further same-wall motion on R31 samples with richer adjustment and check out-of-time prediction."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'regress'))
from fit32 import setup,inputs,KEY,model,options,np,pd

def features(f):
    out=np.full((len(f),2,4),np.nan)
    for ix in f.groupby(['field','k','id']).indices.values():
        g=f.iloc[ix];n=int(g.narc.iat[0])
        v=np.full((n,2),np.nan)
        loc=g['index'].to_numpy(int)
        v[loc]=g[['recent','prior']].to_numpy()
        v[~np.isfinite(v).all(1)]=np.nan
        for j,lo in enumerate((1,4)):
            step=np.arange(lo,lo+3)
            ids=loc[:,None]+np.r_[-step,step]
            w=v[ids%n]
            if not g.closed.iat[0]: w[(ids<0)|(ids>=n)]=np.nan
            else: assert n>12
            known=np.isfinite(w[:,:,0]);cnt=known.sum(1)
            ok=(cnt>=3)&known[:,:3].any(1)&known[:,3:].any(1)
            avg=np.nansum(w,axis=1)/np.maximum(1,cnt)[:,None]
            out[ix,j]=np.column_stack([np.where(ok,avg.mean(1),np.nan),np.where(ok,avg[:,0]-avg[:,1],np.nan),cnt,ok])
    for j,p in enumerate(('near','mid')):
        for i,k in enumerate(['mean','trend','num','ok']):f[p+k]=out[:,j,i]
    return f
def check(f):
    rows=[]
    for src,d in f.groupby('field'):
        paired=src!='cc'
        d=d[d.earlier & (d.nearok==1) & (d.midok==1)].copy()
        if paired:d=d[d.k>=20]
        d['old_mean']=d.old_mean.fillna(0.)
        prior=['recent','prior','bend','broad','chord','back','ahead','amp_back','amp_at','amp_ahead','nearnum','nearmean','neartrend',
               'midnum','midtrend','old_count','old_mean']
        if paired:prior+=['recent2','prior2','agree']
        prior+=options(paired)['shape'][len(options(paired)['base']):]
        abc=inputs(f,paired)[1]
        for label,cov in [('prior',prior),('plusABC',prior+abc)]:
            for subset,h in [('all',d)]+([('outside',d[~d.bump])] if paired else []):
                cols=['midmean','other','dual']+cov
                g=h.dropna(subset=cols)
                group=g.groupby(['k','id','tile',g.recent//10,g.recent2//10])
                used=group.k.transform('size')>=2
                z=(g[cols]-group[cols].transform('mean'))[used].values
                loc=g.loc[used]
                def effect(arr):
                    c=arr[:,3:];v=arr[:,:3]-c@np.linalg.lstsq(c,arr[:,:3],rcond=None)[0]
                    beta=10*(v[:,0]@v[:,1:])/(v[:,0]@v[:,0])
                    return beta[0],beta[1],np.corrcoef(v.T)[0,1]
                b,s,cor=effect(z)
                leave=[effect(z[loc.tile!=j])[0] for j in loc.tile.unique()]
                rows.append(dict(scan=src,subset=subset,adjust=label,n=len(z),frames=loc.k.nunique(),tiles=len(leave),beta10=b,dual10=s,corr=cor,
                    omit_min=min(leave),omit_max=max(leave),q25=loc.midmean.quantile(.25),q75=loc.midmean.quantile(.75)))
    t=pd.DataFrame(rows)
    t.to_csv(D/'transfer_effect.csv',index=False)
    print(t.round(4).to_string(index=False))
def forecast(f):
    rows=[]
    for mode in ['direct','cc','spatial']:
        paired=mode!='cc'
        models,_=inputs(f,paired)
        for src in ['tr','rt']:
            ref=pd.read_csv(D/f'regress/{src}_{mode}.csv.gz')
            hold=[]
            for quad in (range(4) if mode=='spatial' else [-1]):
                tr=(f.field==src)&(f.k<=18)
                te=(f.field==src)&(f.k>=20) if paired else f.field=='cc'
                if quad>=0:
                    a,b=divmod(quad,2)
                    tr&=~((f.y>=a*246-74)&(f.y<(a+1)*246+74)&(f.x>=b*246-74)&(f.x<(b+1)*246+74))
                    te&=((f.y//246)*2+f.x//246==quad)
                assert not (tr&te).any()
                if paired:assert f.k[tr].max()+1 < f.k[te].min()
                q=f.loc[te,KEY+['other','dual']].copy()
                for name in ('r30','r30ABC'):
                    q[name+'plus']=model(f,tr,te,models[name]+['midnum','midmean'])
                hold.append(q)
            g=pd.concat(hold).sort_values(KEY).reset_index(drop=True)
            assert np.array_equal(g[KEY],ref[KEY]) and np.allclose(g.other,ref.other)
            for name in ('r30','r30ABC'):
                g[name]=ref[name]
                err=g[[name,name+'plus']].sub(g.other,axis=0)**2
                u,v=np.sqrt(err.mean())
                frame=err.groupby(g.k).mean()
                rows.append(dict(mode=mode,scan=src,model=name,n=len(g),before=u,after=v,change=v-u,win=(frame.iloc[:,0]>frame.iloc[:,1]).sum(),frames=len(frame)))
    t=pd.DataFrame(rows)
    print(t.round(4).to_string(index=False));t.to_csv(D/'transfer_model.csv',index=False)
if __name__=='__main__':
    f=features(setup())
    check(f)
    forecast(f)
