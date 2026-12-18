"""Conditional coefficients and redundancy of the three prespecified markers."""
from read33 import D,pd,np,options,KEY
obs=['A','B','C'];ys=['other','dual']
def frame(f,src):
    z=f[(f.field==src)&f.earlier&f.nearok.eq(1)].copy()
    p='' if src=='cc' else 'dual_'
    z['A']=z[p+'A_gap']/10
    z['B']=z[p+'B_area']*100
    z['C']=z[p+'C_area']*100
    for c in 'BC':z[c+'_normed']=z[p+c+'_norm']*100
    for c,tag,scale in [('A','A_gap',.1),('B','B_area',100),('C','C_area',100)]:
        z[c+'_single']=z[tag]*scale
    w=options(src!='cc')
    return z.dropna(subset=w['full']+obs+ys)
def transform(z,src):
    w=options(src!='cc')
    cols=obs+ys+[c+'_single' for c in obs]+['B_normed','C_normed']+w['full']
    g=z.groupby(['k','id','tile',z.recent//10,z.recent2//10])
    ok=g.k.transform('size')>=2
    v=(z[cols]-g[cols].transform('mean'))[ok]
    assert v.notna().all().all()
    return z[ok],v
def calc(t,controls,terms,src,mode,details):
    x=t[terms+controls].to_numpy();y=t[ys].to_numpy()
    n=len(t)
    coef=np.linalg.lstsq(x,y,rcond=None)[0]
    for j,k in enumerate(terms):
        b=coef[j]
        out=dict(field=src,mode=mode,key=k[0],n=n,beta=b[0],strict=b[1])
        if details:
            a=np.column_stack([x[:,j],y])
            m=np.delete(x,j,axis=1)
            r=a-m@np.linalg.lstsq(m,a,rcond=None)[0]
            np.testing.assert_allclose(r[:,0]@r[:,1:]/(r[:,0]@r[:,0]),b,atol=1.e-6)
            u=r[:,0].std()
            partial=np.corrcoef(r.T)[0,1]
            out.update(sd=a[:,0].std(),left_sd=u,left_share=(u/a[:,0].std())**2,sd_nm=u*b[0],partial=partial,
                       partial2=partial**2,dual_partial=np.corrcoef(r.T)[0,2])
        yield out
def analyze():
    f=pd.read_pickle(D/'source.pkl')
    rec=[];checks=[];rows=[];corr=[]
    for src in ('tr','rt','cc'):
        raw=frame(f,src)
        paired=src!='cc'
        d=raw[raw.k>=20] if paired else raw
        w=options(paired)
        z,v=transform(d,src)
        rows.append(z[KEY+['x','y','tile','bump']+list(v)].copy())
        x=v[obs].to_numpy()
        for c in w['full']+obs:
            a=np.corrcoef(np.column_stack([x,v[c].to_numpy()]).T)
            for j,k in enumerate(obs):corr.append(dict(field=src,term=k,other=c,corr=a[j,-1]))
        for mode,controls in [('full',w['full']),('center',w['base']),('omit_motion',w['shape']),('omit_signal',w['adj']+['1_count'])]:
            rec.extend(calc(v,controls,obs,src,mode,True))
        for c in obs:rec.extend(calc(v,w['full'],[c],src,'one',True))
        rec.extend(calc(v,w['full'],['A','B_normed','C_normed'],src,'norm',True))
        if paired:rec.extend(calc(v,w['full'],[c+'_single' for c in obs],src,'single',True))
        subs=[('idle',d[d.recent.abs()<=10]),('active',d[d.recent.abs()>10])]
        if paired:subs+=[('omit',d[~d.bump]),('early',raw[raw.k<=18])]
        for k in ([20,26,32] if paired else [4,10,16]):
            subs.append((f'from{k}',d[d.k.between(k,k+5)]))
        for mode,a in subs:
            u,t=transform(a,src)
            if len(t)<100:continue
            rec.extend(calc(t,w['full'],obs,src,mode,True))
        for col in ['k','tile']:
            for num in z[col].unique():
                for r in calc(v[z[col]!=num],w['full'],obs,src,'leave',False):
                    checks.append(dict(**r,kind=col,excluded=num))
                if col=='k' and (z[col]==num).sum()>=80:
                    for r in calc(v[z[col]==num],w['full'],obs,src,'only',False):
                        checks.append(dict(**r,kind=col,excluded=num))
    pd.concat(rows,ignore_index=True).to_csv(D/'used.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(corr).to_csv(D/'correlations.csv',index=False)
    z=pd.DataFrame(rec)
    t=pd.DataFrame(checks)
    z.to_csv(D/'effects.csv',index=False)
    t.to_csv(D/'drops.csv',index=False)
    out=[]
    for r in z[z['mode']=='full'].to_dict('records'):
        j=t[(t.field==r['field'])&(t.key==r['key'])]
        for col in ['k','tile']:
            a=j[(j.kind==col)&(j['mode']=='leave')]
            r[col+'_lo']=a.beta.min();r[col+'_hi']=a.beta.max()
        q=j[j['mode']=='only']
        r['positive']=(q.beta>0).sum();r['frames']=len(q)
        out.append(r)
    summary=pd.DataFrame(out)
    summary.to_csv(D/'summary.csv',index=False)
    print(summary.round(4).to_string(index=False))
    print(z.pivot(index=['field','mode'],columns='key',values='beta').round(4).to_string())
if __name__=='__main__':analyze()
