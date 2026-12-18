"""Read only. Recheck cached channels against IBWs and replay arrays without saving."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
M=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(M/'round6'))
import maps
from load_series import load_ibw
from register_series import highpass,patch_shifts,fit_affine
for key,n in [('CC',21),('HH',39)]:
    folder=maps.CACHE/('ch21' if key=='CC' else 'ch21hh')
    z=np.load(folder/f'{key}.npz')
    files=sorted((Path(sys.argv[1])/key).glob('*.ibw'))
    assert [i.name for i in files]==z['names'].tolist()
    H=z['H']
    W=np.load(folder/'warp.npy')
    scans={'Retrace':z}
    if key=='HH': scans['Trace']=np.load(folder/'HH_trace.npz')
    signals={s:{v:src[v] for v in ['A','P']} for s,src in scans.items()}
    for i,path in enumerate(files[:n]):
        ch,note=load_ibw(path)
        assert np.array_equal(ch['HeightRetrace'],H[i])
        for s,signal in signals.items():
            for col,v in [('Amplitude','A'),('Phase','P')]:
                c,=[x for x in ch if x.startswith(col+s)]
                assert np.array_equal(ch[c],signal[v][i])
        if i in (0,n-1):
            ref=highpass(H[0].astype(float))
            w=fit_affine(patch_shifts(ref,highpass(H[i].astype(float)),H.shape[-1]//4))[0]
            np.testing.assert_allclose(w,W[i],atol=1e-10)
    with patch.object(np,'savez'):
        rec=maps.arrays(key)
    with np.load(maps.OUT/f'{key}_raw.npz') as saved:
        assert set(rec)==set(saved.files)
        for k,v in rec.items():
            np.testing.assert_allclose(v,saved[k],atol=1e-6,rtol=1e-7)
    print(key,len(files),n,sorted(rec),'OK, median interval',np.median(np.diff(rec['t'])),flush=True)
