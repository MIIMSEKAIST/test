from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parent/'regress'
sys.path.insert(0,str(R))
import fit32 as learn
from fit32 import pd,np,KEY
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
def forecast(src):
    f=learn.setup()
    for mode in ['direct','spatial','cc']:
        paired=mode!='cc'
        models,_=learn.inputs(f,paired)
        frames=[]
        ref=pd.read_csv(R/f'{src}_{mode}.csv.gz')
        for quad in (range(4) if mode=='spatial' else [-1]):
            tr=(f.field==src)&(f.k<=18)
            te=(f.field==src)&(f.k>=20) if paired else f.field=='cc'
            if quad>=0:
                a,b=divmod(quad,2)
                tr&=~((f.y>=a*246-74)&(f.y<(a+1)*246+74)&(f.x>=b*246-74)&(f.x<(b+1)*246+74))
                te&=((f.y//246)*2+f.x//246==quad)
            assert not (tr&te).any()
            if paired:assert f.k[tr].max()+1 < f.k[te].min()
            q=f.loc[te,KEY+['other','dual','bump']].copy()
            for name in ('r30','r30ABC','r30A','r30B','r30C','r30AC'):
                cols=models[name]
                for label in (['other','dual'] if name in ('r30','r30ABC') else ['other']):
                    clf=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=7,l2_regularization=4,min_samples_leaf=40,early_stopping=False,random_state=2912)
                    clf.fit(f.loc[tr,cols],f.loc[tr,label]>=20)
                    q[label+'_'+name]=clf.predict_proba(f.loc[te,cols])[:,1]
            frames.append(q)
        q=pd.concat(frames).sort_values(KEY).reset_index(drop=True)
        assert np.array_equal(q[KEY],ref[KEY]) and np.allclose(q.other,ref.other)
        q['reg30']=ref.r30;q['reg32']=ref.r30ABC
        q.to_csv(D/f'{src}_{mode}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
def summarize():
    rows=[]
    for src in ('tr','rt'):
        for mode in ['direct','spatial','cc']:
            data=pd.read_csv(D/f'{src}_{mode}.csv.gz')
            for subset,z in [('all',data)]+([] if mode=='cc' else [('omit',data[~data.bump])]):
                for k,g in z.groupby('k'):
                    for model in g.columns[7:]:
                        a=g.sort_values(model,kind='stable',ascending=False)
                        pos=a.other.values>=20;both=a.dual.values>=20
                        r=dict(src=src,mode=mode,subset=subset,k=k,model=model,n=len(a),events=pos.sum(),both=both.sum())
                        r['ap']=average_precision_score(pos,a[model])*pos.sum() if pos.sum() else 0.
                        for pct in [5,10,20]:
                            cnt=round(len(g)*(pct/100))
                            r['n'+str(pct)]=cnt
                            r['h'+str(pct)]=pos[:cnt].sum()
                            r['s'+str(pct)]=both[:cnt].sum()
                        rows.append(r)
    a=pd.DataFrame(rows)
    key=['src','mode','subset']
    a=a.merge(a[a.model=='other_r30'][key+['k','h10']].rename(columns={'h10':'ref'}),on=key+['k'],validate='many_to_one')
    a['win']=a.h10>a.ref;a['loss']=a.h10<a.ref
    a.to_csv(D/'frames.csv',index=False)
    t=a.drop(columns='k').groupby(key+['model']).sum().reset_index()
    t['ap']/=t.events;t['P']=t.h10/t.n10;t['R']=t.h10/t.events
    t.to_csv(D/'results.csv',index=False)
    print(t.query('subset=="all" and model in ["other_r30","other_r30ABC","reg30","reg32","dual_r30ABC"]')[['src','mode','model','n10','h10','s10','ap','P','R','win','loss']].round(4).to_string(index=False))
if __name__=='__main__':
    if len(sys.argv)>1:forecast(sys.argv[1])
    else:summarize()
