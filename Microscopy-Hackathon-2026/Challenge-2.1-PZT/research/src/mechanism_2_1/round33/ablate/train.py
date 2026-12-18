from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parents[1]/'round32/regress'
sys.path.insert(0,str(R))
from fit32 import np,pd,KEY,model,options,setup
SETS=['','A','B','C','AB','AC','BC','ABC']
BASE=['r29','shape','r30']
def specs(paired):
    f=options(paired)
    bases=dict(r29=f['base'],shape=f['shape'],r30=f['full'])
    assert bases['shape'][:len(bases['r29'])]==bases['r29']
    assert bases['r30'][:len(bases['shape'])]==bases['shape']
    prefix='dual_' if paired else ''
    terms={'A':['gap','asym','prev','inner'],'B':['area','front','rear','norm'],'C':['area','front','rear','norm']}
    groups={c:[prefix+c+'_'+v for v in vs] for c,vs in terms.items()}
    result={}
    for base,core in bases.items():
        for ext in SETS:
            features=core+sum([groups[c] for c in ext],[])
            assert len(set(features))==len(features)==len(core)+4*len(ext)
            assert not set(features)&{'other','same','dual','k','x','y','id','index','field','tile','bump','V'}
            result[base+ext]=features
    return result

def fit(src):
    f=setup()
    for mode in ['direct','cc','spatial']:
        paired=mode!='cc'
        variants=specs(paired)
        parts=[]
        for fold in (range(4) if mode=='spatial' else [-1]):
            tr=(f.field==src)&(f.k<=18)
            te=(f.field==src)&(f.k>=20) if paired else f.field=='cc'
            if fold>=0:
                a,b=divmod(fold,2)
                tr&=~((f.y>=a*246-74)&(f.y<(a+1)*246+74)&(f.x>=b*246-74)&(f.x<(b+1)*246+74))
                te&=((f.y//246)*2+f.x//246==fold)
            if paired:assert f.k[tr].max()+1<f.k[te].min()
            assert not (tr&te).any()
            q=f.loc[te,KEY+['other','dual','bump','tile']].copy()
            q['fold']=fold
            for tag,cols in variants.items():q[tag]=model(f,tr,te,cols)
            parts.append(q)
            print(src,mode,fold,len(q),flush=True)
        z=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
        ref=pd.read_csv(R/f'{src}_{mode}.csv.gz')
        assert np.array_equal(z[KEY],ref[KEY])
        np.testing.assert_allclose(z[['r29','r30','other','dual','fold']],ref[['r29','r30','other','dual','fold']])
        tab=np.sqrt(z[list(variants)].sub(z.other,axis=0).pow(2).mean())
        print(src,mode,tab.round(4).to_dict(),flush=True)
        z.to_csv(D/f'{src}_{mode}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':fit(sys.argv[1])
