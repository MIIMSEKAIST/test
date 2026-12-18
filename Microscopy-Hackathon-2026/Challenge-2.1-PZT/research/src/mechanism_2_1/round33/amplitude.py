"""Diagnostic after observing an improvement from adding amplitude histories."""
from fit import splits,setup,inputs,model,KEY,pd,np,D,sys
def run(src,mode):
    f=setup()
    v=pd.concat([pd.read_csv(D/f'{s}_profile.csv.gz') for s in ['tr','rt','cc']])
    f=f.merge(v,on=KEY,validate='one_to_one',how='left')
    paired=mode!='cc'
    base=inputs(f,paired)[0]['r30ABC']
    prefix='other_amp_' if paired else 'primary_amp_'
    cols=[[prefix+label+'_'+str(j) for j in range(6)] for label in ('now','move','past')]
    now,move,past=cols
    avg=[];shape=[];net=[]
    for k,group in enumerate(cols):
        key=f'mean{k}';avg.append(key)
        f[key]=f[group].mean(axis=1)
        for j,x in enumerate(group):
            name=f'centered{k}offset{j}';shape.append(name)
            f[name]=f[x]-f[key]
    for j,(a,b) in enumerate(zip(move,past)):
        key='net'+str(j)
        f[key]=f[a]+f[b];net.append(key)
    rules={'none':[],'amp':now+move+past,'now':now,'change':move+past,'shape':shape,'mean':avg,'net':now+net}
    times=10 if mode=='direct' else 2
    rows=[]
    for fold,tr,te in splits(f,src,mode):
        d=f.loc[te,KEY+['other','dual','bump']].copy()
        d['fold']=fold
        for key,c in rules.items():d[key]=model(f,tr,te,base+c)
        indices=[ix.to_numpy() for mask in (tr,te) for ix in f.loc[mask].groupby(['k','id']).groups.values()]
        h=f.copy()
        for j in range(times):
            g=np.random.default_rng(35001+j);p=np.arange(len(f))
            for ix in indices:p[ix]=g.permutation(ix)
            assert tr.iloc[p[tr]].all() and te.iloc[p[te]].all()
            h.loc[:,move+past]=f[move+past].to_numpy()[p]
            d[f'fake{j}']=model(h,tr,te,base+rules['amp'])
        rows.append(d)
    q=pd.concat(rows).sort_values(KEY).reset_index(drop=True)
    audit=pd.read_csv(D/f'{src}_{mode}_audit.csv.gz')
    assert q[KEY].equals(audit[KEY])
    np.testing.assert_allclose(q[['none','amp']],audit[['ref','amp']])
    q.to_csv(D/f'{src}_{mode}_amp.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(src,mode,np.sqrt((q[list(rules)].sub(q.other,axis=0)**2).mean()).round(4).to_dict())
def results():
    rows=[]
    for src in ['tr','rt']:
        for mode in ['direct','cc','spatial']:
            x=pd.read_csv(D/f'{src}_{mode}_amp.csv.gz')
            for subset,g in [('all',x)]+([('outside',x[~x.bump])] if mode!='cc' else []):
                se=g.iloc[:,8:].sub(g.other,axis=0).pow(2)
                score=se.mean()**.5
                eq=se.groupby(g.fold).mean().mean()**.5
                wins=se.groupby(g.k).mean()
                for k in se:
                    rows.append(dict(src=src,mode=mode,subset=subset,name=k,rmse=score[k],equal=eq[k],n=len(g),
                        vs_base=score['none']-score[k],vs_now=score['now']-score[k],wins_now=(wins[k]<wins['now']).sum(),frames=len(wins)))
    a=pd.DataFrame(rows);a.to_csv(D/'amplitude.csv',index=False)
    print(a[(a.subset=='all')&~a.name.str.startswith('fake')].pivot(index='name',columns=['src','mode'],values='rmse').round(4).to_string())
    print(a[(a.subset=='all')&a.name.str.startswith('fake')].groupby(['src','mode']).rmse.agg(['min','max']).round(4))
if __name__=='__main__':
    if len(sys.argv)==3:run(*sys.argv[1:])
    else:results()
