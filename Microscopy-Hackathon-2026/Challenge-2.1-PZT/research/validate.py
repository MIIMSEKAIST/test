"""Compare results to historical tables and independently recount R33 selections."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
TABLES=[
    'round32/detect/results',
    'round32/regress/contribution',
    'round32/regress/quadrants',
    'round32/regress/ranking',
    'round32/regress/rt_follow',
    'round32/regress/summary',
    'round32/regress/tr_follow',
    'round32/transfer_effect',
    'round32/transfer_model',
    'round33/ablate/compare32',
    'round33/ablate/effects',
    'round33/ablate/rank',
    'round33/ablate/rt_sham',
    'round33/ablate/scores',
    'round33/ablate/tr_sham',
    'round33/amplitude',
    'round33/audit',
    'round33/physical/bvalue',
    'round33/physical/correlations',
    'round33/physical/drops',
    'round33/physical/effects',
    'round33/physical/summary',
    'round33/summary',
    'round33/uncertainty/changes',
    'round33/uncertainty/full',
    'round33/uncertainty/ranges',
    'round33/uncertainty/resample',
    'round33/uncertainty/weight',
    'round34/pre/cc_residual',
    'round34/pre/profiles',
    'round34/pre/rt_residual',
    'round34/pre/summary',
    'round34/pre/support',
    'round34/pre/tr_residual',
    'round34/sides/omit6',
    'round34/sides/scores',
    'round34/sides/sign',
    'round34/summary',
]
KEY=['field','k','id','index']

def cohort(root):
    m=pd.read_csv(root/'round29/normal/measure.csv.gz')
    assert not m.duplicated(KEY).any()
    np.testing.assert_allclose(m.dual,np.minimum(m.same,m.other))
    assert m.other.between(0,100).all()
    t=m[m.valid].copy()
    t['event']=(t.other>=20).astype(int)
    t['strict']=(t.dual>=20).astype(int)
    c=t.groupby(['field','k']).agg(n=('id','size'),earlier=('earlier','sum'),
        events=('event','sum'),strict=('strict','sum'),bump=('bump','sum'),
        mean=('other','mean'),median=('other','median'),recent=('recent','mean'))
    c['screened']=m.groupby(['field','k']).size()
    return c.reset_index()

def compare(a,b,title):
    try:
        pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-7,atol=1e-6)
        # No rounding tolerance for counts and event budgets.
        for col in b:
            if pd.api.types.is_integer_dtype(b[col]):np.testing.assert_array_equal(a[col],b[col])
    except AssertionError as err:
        raise AssertionError(f'{title} differs from reference. {str(err)[:650]}') from err
    print(f'OK {title} ({len(a)} rows)')

def recount(root):
    stats=pd.read_csv(root/'round33/summary.csv')
    print('HH/CC   condition    n    RMSE(ABC -> profile)   events/picks   hits(ABC -> profile)   both')
    for src in ('tr','rt'):
        for mode in ('direct','spatial','cc'):
            file=f'{src}_{mode}'
            a=pd.read_csv(root/f'round32/regress/{file}.csv.gz')
            b=pd.read_csv(root/f'round32/detect/{file}.csv.gz')
            d=pd.read_csv(root/f'round33/{file}_line.csv.gz')
            for f in (b,d):
                assert a[KEY].equals(f[KEY])
                np.testing.assert_allclose(f[['other','dual']],a[['other','dual']])
            assert not a.duplicated(KEY).any()
            assert a.k.between(*( (4,19) if mode=='cc' else (20,37) )).all()
            if mode=='spatial':
                np.testing.assert_array_equal(a.fold,(a.y//246)*2+(a.x//246))
            models={'boost_abc':a.r30ABC,'line_pABC':d.pABC,
                    'old_abc_p':b.other_r30ABC,'line_pABC_p':d.pABC_p}
            for subset in (['all'] if mode=='cc' else ['all','outside']):
                idx=~a.bump if subset=='outside' else a.k>0
                t=a[idx]
                s=stats[(stats.src==src)&(stats['mode']==mode)&(stats.subset==subset)].set_index('model')
                y=t.other.to_numpy()
                predictions=np.column_stack([v[idx].to_numpy() for v in models.values()])
                assert np.isfinite(predictions).all()
                assert np.all((predictions[:,2:]>=0)&(predictions[:,2:]<=1))
                diff=predictions[:,:2]-y[:,None]
                rmse=np.sqrt(np.mean(diff**2,axis=0))
                np.testing.assert_allclose(rmse,s.loc[list(models)[:2],'rmse'],atol=1e-8)
                hits=np.zeros(4,int);strict=hits.copy();take=0
                for ix in t.groupby('k').indices.values():
                    n=round(len(ix)*.1)
                    choice=ix[np.argsort(-predictions[ix],axis=0,kind='stable')[:n]]
                    take+=n
                    hits+=(y[choice]>=20).sum(axis=0)
                    strict+=(t.dual.to_numpy()[choice]>=20).sum(axis=0)
                rows=s.loc[list(models)]
                for col,val in [('n',len(t)),('take',take),('events',int((y>=20).sum())),('hits',hits),('strict',strict)]:
                    np.testing.assert_array_equal(rows[col].to_numpy(),np.broadcast_to(val,(4,)))
                if subset=='all':
                    print(f'{src:2}     {mode:8} {len(t):6}    {rmse[0]:7.3f} -> {rmse[1]:7.3f}    '
                          f'{(y>=20).sum():4}/{take:<4}       {hits[2]:3} -> {hits[3]:3}             {strict[2]} -> {strict[3]}')

def main():
    if not __debug__:raise SystemExit('Run without -O')
    root,expected=map(Path,sys.argv[1:3])
    compare(cohort(root),pd.read_csv(expected/'cohort.csv'),'R29 cohort')
    for table in TABLES:
        path=table+'.csv'
        compare(pd.read_csv(root/path),pd.read_csv(expected/path),table)
    recount(root)
    print('All historical tables matched. Independent R33 recount passed.')

if __name__=='__main__':main()
