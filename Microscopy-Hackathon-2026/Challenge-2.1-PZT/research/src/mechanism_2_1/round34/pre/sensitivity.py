"""Post hoc balance diagnostic with no tuning. Intercept at zero within-pair difference."""
from pair import D,np,pd,read,nd,wall
def sensitivity(src):
    hh=src!='cc'
    raw,nm=read('HH' if hh else 'CC')
    d=pd.read_csv(D/f'{src}_pairs.csv.gz').query('kind=="full"').copy().reset_index(drop=True)
    d['pre']=d['ea-1']-d['ea-2']-d['ca-1']+d['ca-2']
    x={}
    for key in (['trace','p'] if hh else ['p']):
        a=raw[key].real
        s=nd.gaussian_filter(a,(0,20/nm,20/nm))
        for k,g in d.groupby('k'):
            for p,sign in [('e',1),('c',-1)]:
                i,j=g[p+'y'].values,g[p+'x'].values
                vals={f'{key}_d{dt}':wall(s[k-dt],np.c_[i,j],nm) for dt in [1,2,3]}
                vals.update({key+'_pc':s[k-1,i,j],key+'_raw':a[k-1,i,j]})
                for col,v in vals.items():x.setdefault(col,np.zeros(len(d)))[g.index]+=sign*v
    for dt in [1,2,3]:
        np.testing.assert_allclose(np.mean([v for c,v in x.items() if c.endswith('d'+str(dt))],axis=0),
             d['ewall'+str(dt-1)]-d['cwall'+str(dt-1)],atol=1.e-6)
    x=pd.DataFrame(x)
    geom=list(x);x['baseline']=d['ea-2']-d['ca-2']
    rows=[]
    for label,t in ([('early',d[d.k<20]),('late',d[d.k>=20])] if hh else [('cc',d)]):
        far=t[['ed','ed2','cd','cd2']].min(axis=1)>=40
        close=t[['ed','ed2','cd','cd2']].max(axis=1)<40
        outside=~t.ebump&~t.cbump
        for subset,mask in [('all',t.k>0),('outside',outside),('far',far),('farout',far&outside),('near',close)]:
            z=t[mask]
            if len(z)<50:continue
            for model,cols in [('geom',geom),('plus',list(x))]:
                m=np.c_[np.ones(len(z)),x.loc[z.index,cols].values]
                w=np.linalg.pinv(m)[0]
                np.testing.assert_allclose(w@m,np.r_[1,np.zeros(m.shape[1]-1)],atol=1.e-5)
                y=z.pre.values
                u=[np.linalg.lstsq(m[z.k!=k],y[z.k!=k],rcond=None)[0][0] for k in z.k.unique()]
                rows.append(dict(src=src,epoch=label,subset=subset,adjust=model,n=len(z),pre=y.mean(),adjusted=w@y,
                     neg_weight=(w<0).mean(),minK=min(u),maxK=max(u)))
    p=pd.DataFrame(rows)
    p.to_csv(D/f'{src}_residual.csv',index=False)
    print(p.round(4).to_string(index=False))
if __name__=='__main__':
    for src in ['tr','rt','cc']:sensitivity(src)
