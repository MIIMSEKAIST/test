from fit32 import D,W,M,KEY,sys,np,pd,options,setup,model

def run(src,mode):
    f=setup()
    paired=mode!='cc'
    p='dual_' if paired else ''
    A,B,C=([c for c in f if c.startswith(p+letter+'_')] for letter in 'ABC')
    ref=options(paired)['full']
    live=[p+'A_'+v for v in ['gap','asym','inner']]
    change=[p+'A_delta']
    now=[v for v in C if 'prior' not in v]
    old=[v for v in C if 'prior' in v]
    modes={'A_live':live,'A_change':change,'A_prev_change':[p+'A_prev']+change,
           'BC_live':B+C+live,'C_now':now,'C_old':old}
    if paired:
        modes['A_one']=[c[5:] for c in A]
        modes['ABC_one']=[c[5:] for c in A+B+C]
    tags=['mean_time','mean_line']
    for tag in tags:
        cols=[tag+'_'+v for v in C]
        modes[tag]=cols;modes['AB_'+tag]=A+B+cols
        for c in cols:f[c]=np.nan
    parts=[]
    for quad in (range(4) if mode=='spatial' else [-1]):
        tr=(f.field==src)&(f.k<=18)
        te=(f.field==src)&(f.k>=20) if paired else f.field=='cc'
        if quad>=0:
            a,b=divmod(quad,2)
            tr&=~((f.y>=a*246-74)&(f.y<(a+1)*246+74)&(f.x>=b*246-74)&(f.x<(b+1)*246+74))
            te&=((f.y//246)*2+f.x//246==quad)
        for tag,gk in zip(tags,[['k'],['k','id']]):
            for mask in [tr,te]:
                f.loc[mask,modes[tag]]=f[mask].groupby(gk)[C].transform('mean').to_numpy()
        out=f.loc[te,KEY+['bump','other','dual']].copy()
        for tag,c in modes.items():
            assert f.loc[tr|te,c].notna().all().all() and len(set(c))==len(c)
            out[tag]=model(f,tr,te,ref+c)
        parts.append(out)
    tab=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    d=pd.read_csv(D/f'{src}_{mode}.csv.gz')
    assert np.array_equal(d[KEY],tab[KEY])
    add=['r30','r30A','r30C','r30BC','r30ABC']
    for c in add:tab[c]=d[c]
    rows=[]
    for subset,q in [('all',tab)]+([('omit',tab[~tab.bump])] if paired else []):
        for name in list(modes)+add:
            take=q.groupby('k')[name].rank(method='first',ascending=False)<=(.1*q.groupby('k').k.transform('size')).round()
            rows.append(dict(src=src,mode=mode,subset=subset,model=name,n=len(q),hits=(take&(q.other>=20)).sum(),
                strict_hits=(take&(q.dual>=20)).sum(),rmse=np.sqrt(((q[name]-q.other)**2).mean())))
    return rows

if __name__=='__main__':
    src=sys.argv[1]
    r=pd.DataFrame(sum([run(src,m) for m in ('direct','cc','spatial')],[]))
    print(r[r.subset=='all'].pivot(index='model',columns='mode',values='rmse').round(4).to_string())
    r.to_csv(D/f'{src}_follow.csv',index=False)
