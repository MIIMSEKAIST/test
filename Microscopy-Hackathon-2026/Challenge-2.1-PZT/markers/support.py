"""Diagnostic checks of common activity ranges, direction and line dependence."""
from modulation import select,estimate,covars,pd,np,D,key
from setup32 import M
def line_adjust(b,src):
    c=covars(src)+['act10','inter','other']
    x=pd.concat([b[c],pd.get_dummies(b.line.where(b.line>0),dtype=float)],axis=1)
    x=x-x.groupby(b.stratum).transform('mean')
    xl=x.drop(columns=['other','inter']).values
    z=x[['inter','other']].values
    r=z-xl@np.linalg.lstsq(xl,z,rcond=None)[0]
    return (r[:,0]@r[:,1])/(r[:,0]@r[:,0])
def overlap(b):
    body=[]
    for _,s in b[b.mixed].groupby('stratum'):
        a=s[s.near==1];f=s[s.near==0]
        norms=['nx','ny']
        angle=np.arccos(np.clip(a[norms].values@f[norms].values.T,-1,1))*180/np.pi
        delta=np.abs(a.activity.to_numpy()[:,None]-f.activity.to_numpy()[None,:])
        t=a[key+['tile','line','activity','stratum']].copy()
        t['dda']=delta.min(1)
        t['min_angle']=angle.min(1)
        t['overlap']=(a.activity>=f.activity.min())&(a.activity<=f.activity.max())
        t['common']=((angle<=30)&(delta<=5)).any(1)
        t['above20']=a.activity>20
        body.append(t)
    return pd.concat(body)
def main():
    d=pd.read_csv(D/'prepared.csv.gz')
    geom=pd.read_csv(M/'round29/normal/measure.csv.gz',usecols=key+['nx','ny'])
    d=d.merge(geom,how='left',on=key,validate='one_to_one')
    fit=pd.read_csv(D/'fits.csv')
    out=[];contacts=[]
    for src,g in d.groupby('field'):
        b=select(g,'main')
        p=overlap(b);contacts.append(p)
        x=fit[(fit.field==src)&(fit['shift']>0)&fit.n_near.between(len(p)/2,2*len(p))].dropna(subset=['delta'])
        rec=dict(field=src,n=len(p),overlap=p.overlap.sum(),within5=(p.dda<=5).sum(),common=p.common.sum(),
          common_lines=p.line[p.common].nunique(),common_tiles=p.tile[p.common].nunique(),
          high=p.above20.sum(),high_common=(p.above20&p.common).sum(),high_lines=p.line[p.above20].nunique(),
          high_tiles=p.tile[p.above20].nunique(),n_shift=len(x),shift_lo=x.delta.min(),shift_hi=x.delta.max())
        if len(p)>=3:
            rec['line_adjusted']=line_adjust(b,src)
            v=estimate(select(g[g.activity.abs()<=20],'main'),dict(field=src))
            rec['restricted_delta']=v['delta'];rec['restricted_n']=v['n_near']
        out.append(rec)
    a=pd.concat(contacts)
    a.to_csv(D/'contacts.csv',index=False)
    q=pd.DataFrame(out)
    print(q.round(3).to_string(index=False));q.to_csv(D/'support.csv',index=False)
    z=a.groupby(['field','line','tile']).agg(n=('line','size'),median_activity=('activity','median'),
          max_activity=('activity','max'),above20=('above20','sum'),common=('common','sum')).reset_index()
    print(z.round(3).to_string(index=False));z.to_csv(D/'lines.csv',index=False)
if __name__=='__main__':main()
