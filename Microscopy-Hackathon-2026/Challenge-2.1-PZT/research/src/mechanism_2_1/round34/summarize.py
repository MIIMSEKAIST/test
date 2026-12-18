from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
def summarize():
    tab=[];scan=[]
    for src in ['tr','rt']:
        for mode in ['direct','spatial','cc']:
            f=pd.read_csv(D/f'{src}_{mode}.csv.gz')
            nm=15.625 if mode=='cc' else 19.53125
            border=nm*min(248 if mode=='cc' else 492,492)
            center=f.x.between(800/nm,(border-800)/nm)&f.y.between(800/nm,(border-800)/nm)
            shift=f[['recent','recent2','prior','prior2']].abs().max(axis=1)
            agree=(f.agree.abs()<=10)&((f.recent-f.recent2).abs()<=10)&((f.prior-f.prior2).abs()<=10)
            cats=[('all',f.k>0),('interior',center),('slow',shift<=20),('fast',shift>20)]
            if mode!='cc':cats.extend([('outside',~f.bump),('agree',agree)])
            for subset,mask in cats:
                y=f[mask]
                cols=list(y.loc[:,'now':])
                e=y[cols].sub(y.other,axis=0)
                rms=(e.pow(2).mean())**.5
                mae=e.abs().mean()
                block=e.pow(2).groupby(y.k).mean()
                eq=e.pow(2).groupby(y.fold).mean().mean()**.5
                counts=(.1*y.groupby('k').size()).round()
                selected=y[cols].groupby(y.k).rank(ascending=False,method='first').le(y.k.map(counts),axis=0)
                hits=selected.mul(y.other>=20,axis=0).sum()
                both=selected.mul(y.dual>=20,axis=0).sum()
                for c in cols:
                    base='phase' if c.startswith('phase_') else ('r33_now' if c=='r33_amp' else 'now')
                    tab.append(dict(src=src,mode=mode,subset=subset,model=c,n=len(y),ref=base,rmse=rms[c],mae=mae[c],
                                gain=rms[base]-rms[c],wins=sum(block[c]<block[base]),frames=len(block),
                                equal=eq[c],picks=counts.sum(),hits=hits[c],strict=both[c]))
                    if subset=='all':
                        for k,v in block[c].items():scan.append(dict(src=src,mode=mode,k=k,model=c,rmse=v**.5))
    df=pd.DataFrame(tab)
    df.to_csv(D/'summary.csv',index=False)
    pd.DataFrame(scan).to_csv(D/'frames.csv',index=False)
    print(df[df.subset=='all'].pivot(index='model',columns=['src','mode'],values='rmse').round(4))
    print(df.query('mode=="direct" and model in ["fixed","shift","resid","follow","phase_fixed"]').pivot(index=['src','subset'],columns='model',values='gain').round(4))
if __name__=='__main__':summarize()
