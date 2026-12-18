from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parents[1]/'round33'
sys.path.insert(0,str(R))
from score import scores,pd,np
res=[];days=[]
for src in ('tr','rt'):
    for mode in ('direct','spatial','cc'):
        q=pd.read_csv(D/f'{src}_{mode}.csv.gz')
        x=q.iloc[:,8:].rename(columns={'none':'boost_abc'})
        rows,frames=scores(src,mode,q,x)
        res.extend(rows)
        days.extend(frames)
for out,r in [('scores',res),('frames',days)]:
    s=pd.DataFrame(r)
    s.loc[s.model=='boost_abc','model']='none'
    s.to_csv(D/f'{out}.csv',index=False)
    if out=='scores':
        for col in ['rmse','hits','strict','equal_quad']:
            print(col,s[s.subset=='all'].pivot(index='model',columns=['mode','src'],values=col).round(4).to_string())
# Post-fit checks with predictions fixed. No extra feature selection or fit.
sign=[];omit=[]
keys=['field','k','id','index']
for src in ('tr','rt','cc'):
    ref='tr_cc' if src=='cc' else f'{src}_direct'
    q=pd.read_csv(D/f'{ref}.csv.gz')
    f=q[keys].merge(pd.read_csv(R/f'{src}_profile.csv.gz'),on=keys,validate='one_to_one',how='left')
    assert f[keys].equals(q[keys]) and f.notna().all().all()
    for pre in (['primary'] if src=='cc' else ['other','primary']):
        for j,u in enumerate([-60,-20,10,30,60,90]):
            v,dr,dp=[f[f'{pre}_phase_{tag}_{j}'] for tag in ['now','move','past']]
            for t,g in enumerate([v,v-dr,v-dr-dp],1):
                sign.append(dict(src=src,profile=pre,offset=u,lag=t,n=len(g),opposite=int((g*u<0).sum()),
                    fraction=float((g*u<0).mean())))
pd.DataFrame(sign).to_csv(D/'sign.csv',index=False)
for (src,m),z in pd.read_csv(D/"frames.csv").groupby(['src','mode']):
    se=z.pivot(index='k',columns='model',values='rmse')**2
    n=z.groupby('k').n.first()
    for cand,base in [('front','back'),('front60','back60'),('recent','earlier'),('recent60','earlier60'),('amp','none')]:
        gains=[]
        for day in range(se.index.min(),se.index.max()-4):
            keep=(se.index<day)|(se.index>day+5)
            rm=np.sqrt(se.loc[keep].mul(n[keep],axis=0).sum()/n[keep].sum())
            gains.append(rm[base]-rm[cand])
        omit.append(dict(src=src,mode=m,candidate=cand,base=base,wins=int((se[cand]<se[base]).sum()),frames=len(n),min_gain=min(gains),max_gain=max(gains)))
pd.DataFrame(omit).to_csv(D/'omit6.csv',index=False)
