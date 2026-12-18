"""Matched fixed-effects interaction of R31 activity with approach to a marker."""
from setup32 import covars,pd,np,D,key

def select(g,mode,ix=0):
    m=g[f'mark{ix}'].to_numpy()
    b=g[m!=0].copy()
    b['line']=m[m!=0];b['near']=(b.line>0).astype(int)
    if mode=='omit':b=b[~b.bump].copy()
    if mode=='mid':b=b[b[['recent','prior','activity','trend']].abs().max(axis=1)<=20].copy()
    cols=['k','id','tile']
    if mode!='loose':cols+= [b.recent//10,b.recent2//10]
    b['stratum']=b.groupby(cols).ngroup()
    a=b.groupby('stratum').near
    # Keep the far-only cells for common slopes. The marker term sees only cells with both.
    used=(a.transform('size')>=2)&(a.transform('min')==0)
    b['mixed']=a.transform('max')>0
    if mode=='mixed':used&=b.mixed
    z=b.loc[used].copy()
    z['act10']=z.activity/10
    z['inter']=z.act10*z.near
    return z

def estimate(b,info):
    near=b[b.near==1];far=b[b.mixed&(b.near==0)]
    r=dict(**info,n=len(b),mixed_n=b.mixed.sum(),matched=near.stratum.nunique(),
           n_near=len(near),n_far=len(far),lines=near.line.nunique(),tiles=near.tile.nunique(),frames=near.k.nunique())
    for which,a in (('n',near),('f',far)):
        for p in (0,.25,.5,.75,1):
            r[which+'_a'+str(int(100*p))]=a.activity.quantile(p)
    r['far_beta']=r['near_beta']=r['delta']=r['dual_delta']=r['err_delta']=np.nan
    if len(near)<3:return r
    controls=covars(info['field'])
    names=controls+['act10','near','inter']
    dep=['other','dual','err']
    z=b[names+dep]-b.groupby('stratum')[names+dep].transform('mean')
    x=z[names].to_numpy();y=z[dep].to_numpy()
    eff=len(b)-b.stratum.nunique()
    coef,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    r['df']=eff-rank
    nul=x[:,:-1]
    exposure=x[:,-1]-nul@np.linalg.lstsq(nul,x[:,-1],rcond=None)[0]
    if eff<=rank or np.linalg.norm(exposure)<1e-5:return r
    if np.linalg.matrix_rank(nul[:,:-1])+2!=rank:return r
    r['far_beta']=coef[-3,0]
    r['near_beta']=coef[-3,0]+coef[-1,0]
    r['delta'],r['dual_delta'],r['err_delta']=coef[-1]
    np.testing.assert_allclose(exposure@y/(exposure@exposure),coef[-1],rtol=1e-6,atol=1e-6)
    weight=exposure**2/np.sum(exposure**2)
    r['max_tile_share']=pd.Series(weight).groupby(b.tile.to_numpy()).sum().max()
    r['max_frame_share']=pd.Series(weight).groupby(b.k.to_numpy()).sum().max()
    r['max_stratum_share']=pd.Series(weight).groupby(b.stratum.to_numpy()).sum().max()
    r['dominant_line']=int(near.line.value_counts().index[0])
    r['largest_n_line']=int(near.line.value_counts().iloc[0])
    return r

def main():
    d=pd.read_csv(D/'prepared.csv.gz')
    rows=[];influence=[];keep=[]
    for name,g in d.groupby('field'):
        for mode in ['main','mixed','loose','mid']+(['omit'] if name!='cc' else []):
            for ix in (range(33) if mode=='main' else [0]):
                b=select(g,mode,ix)
                info=dict(field=name,mode=mode,shift=ix)
                rows.append(estimate(b,info))
                if ix or mode!='main':continue
                sub=b[b.mixed]
                keep.append(sub[key+['stratum','tile','line','activity','trend','other','dual','err']])
                for label,col in [('line','h4_line'),('tile','tile'),('frame','k')]:
                    v=b[b.near==1][col].unique()
                    for number in v:
                        drop=select(g[g[col]!=number],mode)
                        influence.append(estimate(drop,dict(**info,excluded=label,j=int(number))))
    h=pd.DataFrame(rows)
    inf=pd.DataFrame(influence)
    inf.to_csv(D/'influence.csv',index=False)
    pd.concat(keep).to_csv(D/'matched.csv',index=False)
    h.to_csv(D/'fits.csv',index=False)
    records=[]
    for name,t in h.groupby('field'):
        real=t[(t['mode']=='main')&(t['shift']==0)].iloc[0]
        sh=t[t['shift']>0].dropna(subset=['delta'])
        r=real.to_dict()
        r.update(n_sham=len(sh),min_sham=sh.delta.min(),med_sham=sh.delta.median(),max_sham=sh.delta.max(),below_real=(sh.delta<=real.delta).sum())
        for group in ['line','frame','tile']:
            a=inf[(inf.field==name)&(inf.excluded==group)].delta
            r.update({group+'_n':a.count(),group+'_lo':a.min(),group+'_hi':a.max()})
        records.append(r)
    z=pd.DataFrame(records)
    z.to_csv(D/'summary.csv',index=False)
    print(z[['field','n_near','n_far','lines','tiles','far_beta','near_beta','delta','n_sham','min_sham','max_sham','line_lo','line_hi','tile_lo','tile_hi']].round(4).to_string(index=False))
    print(h[h['shift']==0][['field','mode','n_near','lines','tiles','n_a0','n_a25','n_a50','n_a75','n_a100','far_beta','near_beta','delta','dual_delta','err_delta','max_tile_share']].round(3).to_string(index=False))
if __name__=='__main__':main()
