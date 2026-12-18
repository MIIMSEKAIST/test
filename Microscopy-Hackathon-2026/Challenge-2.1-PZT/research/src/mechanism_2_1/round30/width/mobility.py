from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np, pandas as pd
D=Path(__file__).resolve().parent
R=D.parents[1]/'round29/normal'
shape=['bend','broad','chord','at','back','ahead','amp_back','amp_at','amp_ahead']
base=shape+['recent','prior']
pair=['recent2','agree','prior2']

def features(d,seed=630):
    f=d.copy().reset_index(drop=True)
    assert f.field.nunique()==1
    # Neighboring positions on the current contour, each index is 40 nm away.
    for col in ['recent','prior','recent2','prior2']:
        arr=np.full(len(f),np.nan)
        spread=np.full(len(f),np.nan)
        for _,idx in f.groupby(['k','id']).indices.items():
            ix=f['index'].to_numpy()[idx].astype(int)
            n=int(f.narc.iloc[idx[0]])
            tmp=np.full(n,np.nan)
            tmp[ix]=f[col].to_numpy()[idx]
            neighbors=ix[:,None]+[-3,-2,-1,1,2,3]
            v=tmp[neighbors%n]
            if not f.closed.iloc[idx[0]]:v[(neighbors<0)|(neighbors>=n)]=np.nan
            a=np.nansum(v,axis=1);b=np.isfinite(v).sum(1)
            avg=np.divide(a,b,out=np.full(len(a),np.nan),where=b>0)
            arr[idx]=avg
            spread[idx]=np.sqrt(np.maximum(0,np.nansum(v*v,axis=1)/np.maximum(1,b)-avg**2))
        f['along_'+col]=arr;f['scatter_'+col]=spread
    xy=f[['x','y']].values*(15.625 if f.field.iloc[0]=='cc' else 19.53125)
    rng=np.random.default_rng(seed)
    t=f.k.to_numpy();u=f.other.to_numpy()
    fake=u.copy()
    for k,ix in f.groupby('k').indices.items():fake[ix]=rng.permutation(u[ix])
    names=['old','new','fixed','old_late']
    # Support from same prior times, including non-moving walls.
    out={n+'_'+v:np.full(len(f),np.nan) for n in names for v in ['count','mean','fake']}
    for k,ix in f.groupby('k').indices.items():
        pool=np.flatnonzero(t<=k-2)
        if len(pool)==0:continue
        assert t[pool].max()+1<k
        edges=cKDTree(xy[ix]).sparse_distance_matrix(cKDTree(xy[pool]),160.,output_type='coo_matrix')
        dst=pool[edges.col]
        weights=np.exp(-.5*(edges.data/80)**2)
        for n,ok in [('old',t[dst]<=k-5),('new',t[dst]>k-5),('fixed',t[dst]<=8),('old_late',t[dst]>=9)]:
            w=weights[ok];ii=edges.row[ok];jj=dst[ok]
            denom=np.bincount(ii,w,minlength=len(ix))
            out[n+'_count'][ix]=denom
            for v,label in [(u,'mean'),(fake,'fake')]:
                num=np.bincount(ii,w*v[jj],minlength=len(ix))
                out[n+'_'+label][ix]=np.divide(num,denom,out=np.full(len(ix),np.nan),where=denom>0)
    return pd.concat([f,pd.DataFrame(out)],axis=1)

def variants(both=False,freeze=False):
    raw=base+(pair if both else [])
    adjacent=raw+[m+'_'+c for c in ['recent','prior']+(['recent2','prior2'] if both else []) for m in ['along','scatter']]
    a,b=('fixed','new') if freeze else ('old','new')
    support=[a+'_count',b+'_count']
    return dict(base=raw,adjacent=adjacent,support=adjacent+support,old=adjacent+support+[a+'_mean'],
        new=adjacent+support+[b+'_mean'],both=adjacent+support+[a+'_mean',b+'_mean'],
        shuffled=adjacent+support+[a+'_fake',b+'_fake'],simple=raw+support+[a+'_mean',b+'_mean'])

def model(f,tr,te,cols):
    clf=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=7,l2_regularization=4,min_samples_leaf=40,early_stopping=False,random_state=2912)
    clf.fit(f.loc[tr,cols],f.other[tr])
    return clf.predict(f.loc[te,cols]).clip(0,100)

def main():
    data=pd.read_csv(R/'measure.csv.gz').query('valid').copy()
    for c in ['prior','prior2']:data[c]=data[c].where(data.earlier)
    frames=[]
    for name,g in data.groupby('field'):
        d=features(g)
        alt=features(g.assign(other=g.other.where(g.k<21,100-g.other)))
        cols=variants(True)['both']+variants(True,True)['both']+variants(True)['shuffled']
        pd.testing.assert_frame_equal(d.loc[d.k<=22,cols],alt.loc[d.k<=22,cols])
        print('feature check',name,len(d))
        frames.append(d)
    f=pd.concat(frames,ignore_index=True)
    f.to_pickle(D/'features.pkl')

if __name__=='__main__':main()
