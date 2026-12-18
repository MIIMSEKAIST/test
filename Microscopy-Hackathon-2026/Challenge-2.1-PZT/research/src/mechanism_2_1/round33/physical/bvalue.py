"""Conditional error reduction by B from frozen, held-out R32 predictions."""
from read33 import D,R,pd,np,KEY
def main():
    f=pd.read_pickle(D/'source.pkl')
    rows=[]
    for source in ['tr','rt']:
        for setting in ('direct','spatial','cc'):
            q=pd.read_csv(R/f'regress/{source}_{setting}.csv.gz')
            d=q.merge(f[KEY+['nearok','earlier','nearnum']],on=KEY,validate='one_to_one',how='left')
            assert len(d)==len(q) and d.nearok.notna().all()
            for subset,test in [('all',d.k>=0),('good',d.nearok==1),('sparse',d.nearok==0),
                                ('idle',abs(d.recent)<=10),('active',abs(d.recent)>10)]:
                x=d[test]
                for base,plus in [('r29','r29B'),('r30','r30B'),('r30AC','r30ABC')]:
                    err=x[[base,plus]].sub(x.other,axis=0)
                    rmse=(err.pow(2).mean())**.5;mae=err.abs().mean()
                    diff=err.pow(2).groupby(x.k).mean()
                    esum=err.pow(2).groupby(x.tile).sum()
                    omit=((err.pow(2).sum()-esum).div(len(x)-x.groupby('tile').size(),axis=0))**.5
                    gain=omit[base]-omit[plus]
                    rows.append(dict(src=source,mode=setting,subset=subset,before=base,after=plus,n=len(x),
                         start=rmse[base],end=rmse[plus],gain=rmse[base]-rmse[plus],
                         mae_gain=mae[base]-mae[plus],frames=len(diff),wins=(diff[base]>diff[plus]).sum(),
                         min_gain=gain.min(),max_gain=gain.max()))
    s=pd.DataFrame(rows)
    ref=pd.read_csv(R/'regress/summary.csv').query("subset=='all'")
    for row in s.query("subset=='all'").itertuples():
        t=ref[(ref.src==row.src)&(ref['mode']==row.mode)].set_index('model')
        np.testing.assert_allclose([row.start,row.end],t.loc[[row.before,row.after],'rmse'])
    s.to_csv(D/'bvalue.csv',index=False)
    print(s.query("before=='r30AC'").round(4).to_string(index=False))
    print(s.query("mode=='direct' and before!='r30AC'").round(4).to_string(index=False))
if __name__=='__main__':main()
