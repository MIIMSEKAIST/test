from mobility import D,np,pd,variants,model

def extra(f):
    cols=['recent','prior','recent2','prior2','bend','back','ahead','amp_at','amp_back','amp_ahead']
    z=f[cols].to_numpy()
    data={}
    for lo in [1,2,4,8]:
        keys=[f'{lo}_{p}{c}' for p in ['along_','scatter_'] for c in cols]+[f'{lo}_count',f'{lo}_ok']
        result=np.full((len(f),len(keys)),np.nan)
        for _,ix in f.groupby(['field','k','id']).indices.items():
            origin=f['index'].to_numpy()[ix].astype(int)
            n=int(f.narc.iloc[ix[0]])
            tmp=np.full((n,len(cols)),np.nan)
            tmp[origin]=z[ix]
            step=np.arange(lo,lo+3)
            neighbors=origin[:,None]+np.r_[-step,step]
            v=tmp[neighbors%n]
            if not f.closed.iloc[ix[0]]:v[(neighbors<0)|(neighbors>=n)]=np.nan
            else:v[:,np.abs(np.r_[-step,step])>=n/2]=np.nan
            a=np.nansum(v,axis=1);b=np.isfinite(v).sum(1)
            avg=np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
            std=np.sqrt(np.maximum(0,np.nansum(v*v,axis=1)/np.maximum(1,b)-avg**2))
            ok=np.isfinite(v[:,:,0]).reshape(len(v),2,3).any(2).all(1)&(b[:,0]>=3)
            result[ix]=np.column_stack([avg,std,b[:,0],ok])
        data.update(dict(zip(keys,result.T)))
    rng=np.random.default_rng(20261217)
    idx=np.arange(len(f))
    for _,ix in f.groupby(['field','k','id']).indices.items():
        idx[ix]=rng.permutation(ix)
    for c in cols[:4]:
        for p in ['along_','scatter_']:
            v=data['1_'+p+c]
            np.testing.assert_allclose(v,f[p+c],equal_nan=True,atol=1e-6)
            data['sh_'+p+c]=v[idx]
    return pd.concat([f,pd.DataFrame(data)],axis=1)

def options(paired):
    a=variants(paired);base=a['base'];nei=a['adjacent'][len(base):]
    shape=[f'1_{p}_{c}' for p in ('along','scatter') for c in ['bend','back','ahead','amp_at','amp_back','amp_ahead']]+['1_count']
    return dict(base=base,adj=a['adjacent'],count=base+['1_count'],outer80=base+['2_'+v for v in nei],
        outer160=base+['4_'+v for v in nei],outer320=base+['8_'+v for v in nei],shuffle=base+['sh_'+v for v in nei],
        amount=base+[c for c in nei if c.startswith('along')],last=base+[c for c in nei if 'recent' in c],prior=base+[c for c in nei if 'prior' in c],
        shape=base+shape,full=base+shape+nei)
