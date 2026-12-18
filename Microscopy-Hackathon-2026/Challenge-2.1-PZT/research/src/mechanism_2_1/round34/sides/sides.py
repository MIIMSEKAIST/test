from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parents[1]/'round33'
sys.path.insert(0,str(R))
from fit import splits,setup,inputs,model,KEY,pd,np

def sets(f,pair):
    def names(pre,w,points):
        return [f'{pre}_amp_{t}_{j}' for t in w for j in points]
    def group(points,t=('now','move','past')):
        return names('other' if pair else 'primary',t,points)
    six=list(range(6))
    for j in six:
        a,b=group([j],['now','move'])
        c=group([j],['old'])[0]
        f[c]=f[a]-f[b]
    rules=dict(none=[],amp=group(six),front=group([3,4]),back=group([1,0]),
        front60=group([4]),back60=group([0]),both60=group([0,4]),
        now=group(six,['now']),change=group(six,['move','past']))
    for suffix,ix in [('',six),('60',[0,4])]:
        rules['recent'+suffix]=group(ix,['now','move'])
        rules['earlier'+suffix]=group(ix,['old','past'])
    if pair:
        last=names('primary',['now'],six)
        dif=names('primary',['move','past'],six)
        rules.update(primary=last+dif,prim_now=last+rules['change'],prim_change=rules['now']+dif)
    for cols in rules.values():
        assert len(set(cols))==len(cols) and f[cols].notna().all().all()
    return rules

def main(src):
    f=setup()
    v=pd.concat([pd.read_csv(R/f'{s}_profile.csv.gz') for s in ['tr','rt','cc']])
    f=f.merge(v,on=KEY,validate='one_to_one',how='left').copy()
    for mode in ['direct','cc','spatial']:
        pair=mode!='cc'
        base=inputs(f,pair)[0]['r30ABC']
        rules=sets(f,pair)
        rows=[]
        for fold,tr,te in splits(f,src,mode):
            d=f.loc[te,KEY+['other','dual','bump']].copy()
            d['fold']=fold
            for key,c in rules.items():
                assert not set(base)&set(c)
                d[key]=model(f,tr,te,base+c)
            rows.append(d)
            print(src,mode,fold,len(d),flush=True)
        q=pd.concat(rows).sort_values(KEY).reset_index(drop=True)
        ref=pd.read_csv(R/f'{src}_{mode}_amp.csv.gz')
        assert q[KEY].equals(ref[KEY])
        chk=['none','amp','now','change','dual','other','fold']
        np.testing.assert_allclose(q[chk],ref[chk])
        q.to_csv(D/f'{src}_{mode}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        print(src,mode,np.sqrt((q[list(rules)].sub(q.other,axis=0)**2).mean()).round(4).to_dict(),flush=True)
if __name__=='__main__':main(sys.argv[1])
