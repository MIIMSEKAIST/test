"""Recompute aligned activity, the R31 contacts and all 32 shifted comparisons."""
from pathlib import Path
import os,sys,numpy as np,pandas as pd
from lines import setup,match,keys as key
BASE=Path(__file__).resolve().parent
D=Path(os.environ['MARKER_OUT'])
WORK=Path(os.environ['MARKER_WORK'])
M=WORK/'mechanism_2_1'
sys.path.insert(0,str(BASE.parent/'research/src/mechanism_2_1/round30/width'))
from controls import extra,options
def assemble():
    f=extra(pd.read_pickle(M/'round30/width/features.pkl'))
    # for chronology use the exact same set of neighbors with available readings for both intervals
    for _,r in f.groupby(['field','k','id']).indices.items():
        q=f.iloc[r]
        ix=q['index'].values.astype(int)
        n=int(q.narc.iat[0])
        v=np.full((n,4),np.nan)
        v[ix]=q[['recent','prior','recent2','prior2']].values
        v[~np.isfinite(v).all(1)]=np.nan
        ids=ix[:,None]+np.r_[-3,-2,-1,1,2,3]
        x=v[ids%n]
        if not q.closed.iat[0]:x[(ids<0)|(ids>=n)]=np.nan
        cnt=np.isfinite(x[:,:,0]).sum(1)
        mean=np.nansum(x,axis=1)/np.where(cnt>0,cnt,np.nan)[:,None]
        std=np.sqrt(np.nansum((x-mean[:,None])**2,axis=1)/np.where(cnt>0,cnt,np.nan)[:,None])
        if 'aligned_n' not in f:
            out=np.zeros((len(f),9))
            f['aligned_n']=0
        out[r]=np.column_stack([cnt,mean,std])
    f['aligned_n']=out[:,0]
    for i,t in [(1,'avg'),(5,'sd')]:
        for code,a in [('',i),('2',i+2)]:
            x,y=out[:,a],out[:,a+1]
            f[t+'r'+code]=x
            f[t+'p'+code]=y
            f[t+'min'+code]=np.minimum(x,y)
            f[t+'max'+code]=np.maximum(x,y)
    return f
def residuals(d):
    z=d.query('earlier and aligned_n>=3').copy()
    cols=['k','id','tile']
    obs=['other','dual','activity','trend']
    cov=['recent','prior','bend','broad','amp_at','amp_ahead','amp_back','back','ahead','aligned_n','old_count','old_mean','1_count']
    if z.field.iat[0]!='cc':cov+=['recent2','prior2','agree']
    cov+=[c for c in options(False)['shape'] if c.startswith('1_') and c!='1_count']
    z['old_mean']=z.old_mean.fillna(0.)
    z=z.dropna(subset=obs+cov)
    group=z.groupby(cols+[z.recent//10,z.recent2//10])
    ok=(group.k.transform('size')>=2)
    v=(z[obs+cov]-group[obs+cov].transform('mean'))[ok]
    assert not v.isna().any().any()
    def slope(t):
        y=t[obs].values;x=t[cov].values
        r=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        return 20*np.linalg.lstsq(r[:,2:],r[:,:2],rcond=None)[0]
    s=slope(v)
    g=z.loc[ok]
    leave=np.array([slope(v[g.tile!=j])[:,0] for j in g.tile.unique()])
    steps=np.array([slope(t)[:,0] for k,t in v.groupby(g.k) if len(t)>=40])
    for j,label in enumerate(['activity','trend']):
        yield dict(n=len(g),term=label,q25=g[label].quantile(.25),q75=g[label].quantile(.75),beta=s[j,0],strict=s[j,1],
                   lo=leave[:,j].min(),hi=leave[:,j].max(),positive=(steps[:,j]>0).sum(),frames=len(steps))
def covars(name):
    cc=['trend','recent','prior','bend','broad','amp_at','amp_ahead','amp_back','back','ahead','aligned_n','old_count','old_mean','1_count']
    if name!='cc':cc+=['recent2','prior2','agree']
    return cc+[s for s in options(False)['shape'] if s.startswith('1_') and s!='1_count']
def main():
    z=assemble()
    z['activity']=(z.avgr+z.avgp)/2
    z['trend']=z.avgr-z.avgp
    shifts=[(0,0)]+[tuple(np.rint(d*np.array([np.cos(a),np.sin(a)])).astype(int)) for d in (8,16,24,32) for a in np.arange(8)*np.pi/4]
    # R32 archived the unchanged R30 forecast as r30 for each source.
    fit=pd.concat([pd.read_csv(M/f'round32/regress/{src}.csv.gz',usecols=key+['r30'])
                   for src in ['tr_direct','rt_direct','tr_cc']],ignore_index=True).rename(columns={'r30':'pred'})
    z=z[(z.field=='cc')|(z.k>=20)].merge(fit[key+['pred']],on=key,how='left',validate='one_to_one')
    assert z.pred.notna().all()
    z['err']=z.other-z.pred
    z['old_mean']=z.old_mean.fillna(0.)
    z=z.query('earlier and aligned_n>=3')
    allq=[];verification=[]
    for name,group in [('HH',z[z.field!='cc']),('CC',z[z.field=='cc'])]:
        env=setup(WORK/'runs/ch2_1/round6',name,D)
        for direction,g in group.groupby('field'):
            q=g.dropna(subset=covars(direction)+['activity','other','dual']).reset_index(drop=True)
            rr=next(residuals(q))
            flags=match(q,env)
            q=pd.concat([q,flags[['h4_near','h4_far','h4_line']]],axis=1)
            verification.append(dict(field=direction,h3_count=rr['n'],h3_beta_10nm=rr['beta']/2,prepared=len(q),near_total=q.h4_near.sum()))
            masks=[]
            for j,(dx,dy) in enumerate(shifts):
                p=match(q,env,(dx,dy))
                if j==0:assert np.array_equal(p[['h4_near','h4_far','h4_line']],q[['h4_near','h4_far','h4_line']])
                masks.append(np.where(p.h4_far,-1,p.h4_line))
            cols=key+['tile','activity','other','dual','err','bump','h4_near','h4_far','h4_line']+covars('tr')
            allq.append(pd.concat([q[cols],pd.DataFrame(np.stack(masks,axis=1),columns=[f'mark{j}' for j in range(33)])],axis=1))
    pd.DataFrame(shifts,columns=['dx','dy']).to_csv(D/'offsets.csv',index_label='shift')
    x=pd.DataFrame(verification)
    x.to_csv(D/'reproduction.csv',index=False)
    print(x.round(4).to_string(index=False))
    pd.concat(allq,ignore_index=True).to_csv(D/'prepared.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':main()
