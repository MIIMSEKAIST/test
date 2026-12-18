"""All predeclared and follow-up comparisons. Frozen cohorts, per-frame 10% selections."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
R=D.parent/'round32'
sys.path.insert(0,str(R))
from transfer import KEY,features

def combined(src,mode,flags):
    def file(folder,tag=''):
        return pd.read_csv(folder/f'{src}_{mode}{tag}.csv.gz')
    tree=file(D,'_tree')
    reg=file(R/'regress')
    det=file(R/'detect')
    eq=file(D/'ablate')
    line=file(D,'_line')
    for t in [reg,det,eq,line]:
        assert t[KEY].equals(tree[KEY]) and np.allclose(t[['other','dual']],tree[['other','dual']])
    out=reg[KEY+['tile','fold','bump','other','dual']].merge(flags,on=KEY,how='left',validate='one_to_one')
    assert out[KEY].equals(tree[KEY]) and out.nearok.notna().all()
    good=(out.nearok==1).to_numpy()
    cols={}
    def gate(tag,a,b):
        cols[tag+'_gate']=np.where(good,cols[a],cols[b])
    for family,t in [('boost',tree),('line',line)]:
        for k in t.columns[8:]:
            cols[family+'_'+k]=t[k].values
    for fam in ['boost']:
        gate(fam,fam+'_ac',fam+'_abc')
        gate(fam+'_expanded',fam+'_wide',fam+'_full')
    gate('line','line_pAC','line_pABC')
    gate('lineProb','line_pAC_p','line_pABC_p')
    for k in ['AC','ABC']:cols['equal_'+k]=eq['r30'+k].values
    gate('equal','equal_AC','equal_ABC')
    for tag,t in [('base','other_r30'),('abc','other_r30ABC'),('ac','other_r30AC')]:
        cols['old_'+tag+'_p']=det[t].values
    gate('oldProb','old_ac_p','old_abc_p')
    df=pd.DataFrame(cols)
    assert np.isfinite(df).all().all()
    return out,df

def scores(src,mode,q,d):
    rows=[];frames=[]
    for label,ok in [('all',q.k>0)]+([] if mode=='cc' else [('outside',~q.bump)]):
        y=q[ok];u=d[ok]
        err=u.sub(y.other,axis=0)
        se=err**2
        val=np.sqrt(se.mean())
        absval=err.abs().mean()
        by=np.sqrt(se.groupby(y.k).mean())
        eq=np.sqrt(se.groupby(y.fold).mean().mean())
        n=(.1*y.groupby('k').size()).round()
        selected=u.groupby(y.k).rank(method='first',ascending=False).le(y.k.map(n),axis=0)
        pos=y.other>=20
        yes=selected.mul(pos,axis=0).groupby(y.k).sum()
        both=selected.mul(y.dual>=20,axis=0).groupby(y.k).sum()
        assert (selected.sum()==n.sum()).all()
        for c in u:
            prob=(c.endswith('_p') and c!='line_p') or 'Prob' in c
            base='old_abc_p' if prob else 'boost_abc'
            if prob:assert u[c].between(0,1).all()
            else:assert u[c].between(0,100).all()
            z=dict(src=src,mode=mode,subset=label,model=c)
            row=dict(**z,n=len(y),events=int(pos.sum()),take=int(n.sum()),hits=yes[c].sum(),strict=both[c].sum(),
                precision=yes[c].sum()/n.sum(),recall=yes[c].sum()/pos.sum(),hit_wins=(yes[c]>yes[base]).sum(),
                hit_loss=(yes[c]<yes[base]).sum(),frames=len(n))
            if not prob:
                row.update(rmse=val[c],mae=absval[c],equal_quad=eq[c] if mode=='spatial' else np.nan,
                    gain=val[base]-val[c],wins=(by[c]<by[base]).sum())
            rows.append(row)
            if label!='all':continue
            for k in n.index:
                frames.append(dict(**z,k=k,n=(y.k==k).sum(),take=int(n[k]),hits=yes.at[k,c],
                                strict=both.at[k,c],rmse=by.at[k,c] if not prob else np.nan))
    return rows,frames

def main():
    flags=features(pd.read_pickle(D.parent/'round30/width/features.pkl'))[KEY+['nearok']]
    results=[];frames=[]
    for src in ['tr','rt']:
        for mode in ['direct','cc','spatial']:
            q,d=combined(src,mode,flags)
            if src=='tr' and mode=='direct':assert (q.nearok==0).sum()==2554
            r,t=scores(src,mode,q,d)
            results.extend(r);frames.extend(t)
    s=pd.DataFrame(results);t=pd.DataFrame(frames)
    s.to_csv(D/'summary.csv',index=False)
    t.to_csv(D/'frames.csv',index=False)
    short=s[(s.subset=='all')&~s.model.str.contains('fake')]
    for k in ['rmse','hits','strict']:
        print(short.pivot(index='model',columns=['mode','src'],values=k).round(4).to_string())
if __name__=='__main__':main()
