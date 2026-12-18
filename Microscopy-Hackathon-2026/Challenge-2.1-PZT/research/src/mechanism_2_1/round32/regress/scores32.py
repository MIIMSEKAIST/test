"""Exact counts, held quadrants and block-level stability."""
from fields32 import D,M,W,pd,np
import sys
def summarize(src,mode):
    q=pd.read_csv(D/f'{src}_{mode}.csv.gz')
    methods=[v for v in q if v.startswith(('r29','r30','sham'))]
    compare=[('all',q),('active',q[q.recent>=20])]
    if mode!='cc':compare+=[('omit',q[~q.bump])]
    if mode=='spatial':compare+=[('fold'+str(j),g) for j,g in q.groupby('fold')]
    scores=[];blocks=[];rows=[];contrasts=[]
    for label,g in compare:
        head=dict(src=src,mode=mode,subset=label)
        tot=(g.other>=20).sum()
        count=(g.groupby('k').size()*.1).round()
        top=g.groupby('k')[methods].rank(ascending=False,method='first').le(g.k.map(count),axis=0)
        assert (top.sum(axis=0)==count.sum()).all()
        tp=top.mul(g.other>=20,axis=0)
        strict=top.mul(g.dual>=20,axis=0).sum()
        hits=tp.sum()
        frame_hits=tp.groupby(g.k).sum()
        err=g[methods].sub(g.other,axis=0)
        se=err.pow(2);rmse=np.sqrt(se.mean())
        abs_err=err.abs().mean()
        frame=np.sqrt(se.groupby(g.k).mean())
        b=np.sqrt(se.groupby((g.k-g.k.min())//6).mean())
        for name in methods:
            base='r29' if name.startswith('r29') else 'r30'
            scores.append(dict(head,model=name,n=len(g),chosen=int(count.sum()),events=tot,
                    rmse=rmse[name],mae=abs_err[name],baseline=base,delta=rmse[name]-rmse[base],
                    hits=hits[name],strict_hits=strict[name],P=hits[name]/count.sum(),R=hits[name]/tot,delta_hits=hits[name]-hits[base],
                    wins=(frame[name]<frame[base]).sum(),frames=len(frame),wins_blocks=(b[name]<b[base]).sum(),n_blocks=len(b)))
            if label!='all' or name.startswith('sham'):continue
            for i,tab in b.iterrows():
                blocks.append(dict(head,model=name,first=g.k.min()+i*6,rmse=tab[name],delta=tab[name]-tab[base]))
            for k,tab in frame.iterrows():
                rows.append(dict(head,model=name,k=k,rmse=tab[name],delta=tab[name]-tab[base],hits=frame_hits.loc[k,name],chosen=count.loc[k]))
        for c in ['A','B','C']:
            for base,new,tag in [('r29','r29'+c,'from_r29'),('r30','r30'+c,'from_r30'),
                                 ('r30'+'ABC'.replace(c,''),'r30ABC','last')]:
                contrasts.append(dict(head,group=c,condition=tag,base=base,new=new,rmse_old=rmse[base],rmse_new=rmse[new],
                                  gain=rmse[base]-rmse[new],more_hits=hits[new]-hits[base],wins=(frame[new]<frame[base]).sum(),frames=len(frame)))
    return scores,blocks,rows,contrasts

def main():
    tabs=[summarize(src,mode) for src in ['tr','rt'] for mode in ['direct','cc','spatial']]
    tables=[]
    for i,name in enumerate(['summary','blocks','frames','contribution']):
        tab=pd.DataFrame(sum([x[i] for x in tabs],[]))
        tables.append(tab);tab.to_csv(D/f'{name}.csv',index=False)
    p=tables[0];u=p[~p.model.str.startswith('sham')&(p.subset=='all')]
    print(u.pivot(index='model',columns=['mode','src'],values='rmse').round(4).to_string())
    print(u.pivot(index='model',columns=['mode','src'],values='hits').to_string())
    print(p.query('model=="r30ABC" and subset in ["all","omit"]').round(4).to_string(index=False))
    print(p.query('src=="tr" and mode=="direct" and subset=="all" and model.str.startswith("sham")',engine='python')[['rmse','hits']].agg(['min','median','max']))
if __name__=='__main__':main()
