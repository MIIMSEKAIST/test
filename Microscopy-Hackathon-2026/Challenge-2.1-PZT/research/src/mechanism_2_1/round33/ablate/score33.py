"""Report all subset scores, first/last gains, 6-order averages and omission contrasts."""
from train import D,R,BASE,SETS,pd,np
from rank32 import allocation
def collect():
    scores=[];contrasts=[];frames=[];rows=[]
    for src in ('tr','rt'):
        for mode in ('direct','spatial','cc'):
            q=pd.read_csv(D/f'{src}_{mode}.csv.gz')
            cols=[b+u for b in BASE for u in SETS]
            subs=[('all',q)]
            if mode!='cc':subs.append(('omit',q[~q.bump]))
            if mode=='spatial':subs.append(('equal_quadrants',q))
            for tag,g in subs:
                info=dict(src=src,mode=mode,subset=tag)
                se=g[cols].sub(g.other,axis=0).pow(2)
                fr=se.groupby(g.k).mean().pow(.5)
                by_block=se.groupby((g.k-g.k.min())//6).mean().pow(.5)
                rmse=np.sqrt(se.groupby(g.fold).mean().mean() if tag=='equal_quadrants' else se.mean())
                n=(.1*g.groupby('k').k.transform('size')).round()
                take=g.groupby('k')[cols].rank(method='first',ascending=False).le(n,axis=0)
                hits=take.mul(g.other>=20,axis=0)
                strict=take.mul(g.dual>=20,axis=0)
                h=hits.sum();t=strict.sum()
                nsel=take.sum().iloc[0]
                assert (take.sum()==nsel).all()
                if tag=='equal_quadrants':
                    # Reweight errors only. Pixel counts and frame wins are not fold-weighted.
                    h[:]=np.nan;t[:]=np.nan;nsel=np.nan
                for base in BASE:
                    bmeta=dict(info,baseline=base)
                    ph=allocation({m:rmse[base+m] for m in SETS})
                    hphi=allocation({m:-float(h[base+m]) for m in SETS}) if tag!='equal_quadrants' else {}
                    for key in SETS:
                        name=base+key
                        scores.append(dict(bmeta,model=name,n=len(g),rmse=rmse[name],selected=nsel,hits=h[name],strict=t[name]))
                    for key in 'ABC':
                        m=base+key
                        last=base+'ABC';without=base+'ABC'.replace(key,'')
                        r=dict(bmeta,group=key,first=rmse[base]-rmse[m],last=rmse[without]-rmse[last],
                               shapley=ph[key],first_hits=h[m]-h[base],last_hits=h[last]-h[without],
                               last_strict=t[last]-t[without],mean_hits=hphi.get(key,np.nan),
                               full=rmse[last],without=rmse[without],
                               last_wins=(fr[last]<fr[without]).sum() if tag!='equal_quadrants' else np.nan,
                               last_blocks=(by_block[last]<by_block[without]).sum() if tag!='equal_quadrants' else np.nan)
                        contrasts.append(r)
                        if tag=='all':
                            for k,v in fr.iterrows():
                                frames.append(dict(bmeta,group=key,k=k,first=v[base]-v[m],last=v[without]-v[last]))
                    rows.append(dict(bmeta,**{c:ph[c] for c in 'ABC'},total=ph['gain'],order=ph['order']))
    s=pd.DataFrame(scores);d=pd.DataFrame(contrasts);rank=pd.DataFrame(rows)
    for name,x in [('scores',s),('effects',d),('rank',rank),('frames',pd.DataFrame(frames))]:
        x.to_csv(D/f'{name}.csv',index=False)
    print(d.query('group=="B" and subset=="all"').round(4).to_string(index=False))
    print(rank[rank.subset=='all'].round(4).to_string(index=False))
    old=pd.read_csv(R/'ranking.csv').query('level=="pooled" and subset in ["all","omit","equal_quadrants"]')
    v=rank.query('baseline=="r30"').merge(old[['src','mode','subset','A','B','C','order']],on=['src','mode','subset'],suffixes=['','_32'],validate='one_to_one')
    v.to_csv(D/'compare32.csv',index=False)
if __name__=='__main__':collect()
