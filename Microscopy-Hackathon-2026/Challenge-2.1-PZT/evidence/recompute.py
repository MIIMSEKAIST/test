"""Rebuild the PFM wall forecast scorecard from frozen, row-level predictions."""
import argparse
import csv
import gzip
import hashlib
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
STAGES = {'r29': 'r29', 'r30': 'r30', 'r32': 'r30ABC', 'r33': 'pABC'}
PROB = {'r30': 'other_r30', 'r32': 'other_r30ABC', 'r33': 'pABC_p'}


def require(ok, where):
    if not ok:
        raise ValueError(where)


def csv_rows(path):
    with path.open(encoding='utf8', newline='') as file:
        return list(csv.DictReader(file))


class Data:
    def __init__(self, folder):
        self.folder = folder
        self.manifest = {r['name']: r for r in csv_rows(folder / 'manifest.csv')}
        self.used = set()

    def read(self, name):
        file = self.folder / (name + '.csv.gz')
        meta = self.manifest[file.name]
        require(hashlib.sha256(file.read_bytes()).hexdigest() == meta['sha256'], f'SHA-256: {file}')
        with gzip.open(file, 'rt', encoding='utf8', newline='') as f:
            reader = csv.reader(f)
            names = next(reader)
            require(len(names) == len(set(names)), f'Columns: {file}')
            values = {c: [] for c in names}
            for line in reader:
                require(len(line) == len(names), f'Width: {file}')
                for c, v in zip(names, line):
                    if c in ('k','id','index','tile','fold','pairs','event','risk','seed','hits_AC','hits_ABC'):
                        v = int(v)
                    elif c in ('ebump','cbump'):
                        require(v in ('True','False'), 'Unexpected flag')
                        v = v == 'True'
                    elif c != 'src':
                        v = float(v)
                        require(math.isfinite(v), f'Non-finite value: {file}')
                    values[c].append(v)
        require(len(values[names[0]]) == int(meta['rows']), f'Count: {file}')
        self.used.add(file.name)
        return values


def groups(keys):
    g = defaultdict(list)
    for i, key in enumerate(keys):
        g[key].append(i)
    return g


def rank10(scores, frames):
    """Stable descending order, nearest integer with half to even, separately per frame."""
    return [i for ix in frames.values()
            for i in sorted(ix, key=scores.__getitem__, reverse=True)[:round(len(ix) / 10)]]


def losses(y, pred, frames, folds):
    errors = [abs(p - obs) for p, obs in zip(pred, y)]
    se = [v*v for v in errors]

    def mse(ix):
        return fmean(se[i] for i in ix)

    return dict(rmse=math.sqrt(fmean(se)), mae=fmean(errors),
                equal_quad=math.sqrt(fmean(mse(ix) for ix in folds.values())) if len(folds) == 4 else '',
                mse={k:mse(ix) for k, ix in frames.items()})


def public(loss):
    return {k:v for k,v in loss.items() if k != 'mse'}


def wins(ref, loss):
    return sum(v < ref['mse'][k] for k,v in loss['mse'].items())


def keys(q):
    out = list(zip(q['k'], q['id'], q['index']))
    require(out == sorted(set(out)), 'Duplicate or unordered observation keys')
    return out


def joint_range(q, removed):
    """Exclude a 6-frame window and a 2 micrometre region from evaluation, without refitting."""
    region = [(t % 100)//2 + 100*(t//200) for t in q['tile']]
    cells = groups(zip(q['k'], region))
    agg = []
    for (k,r), ix in cells.items():
        ss = [math.fsum((q[c][i]-q['other'][i])**2 for i in ix) for c in (removed, 'r30ABC')]
        agg.append((k, r, len(ix), *ss))
    gains = []
    for start in range(min(q['k']), max(q['k'])-4):
        for drop in sorted(set(region)):
            left = [a for a in agg if a[1] != drop and not start <= a[0] < start+6]
            n = sum(a[2] for a in left)
            gains.append(math.sqrt(math.fsum(a[3] for a in left)/n) -
                         math.sqrt(math.fsum(a[4] for a in left)/n))
    return len(gains), min(gains), max(gains)


def cohort(data, tables, src, mode):
    name = f'{src}_{mode}'
    q = data.read(name)
    key = keys(q)
    bykey = {v:i for i,v in enumerate(key)}
    y, dual = q['other'], q['dual']
    frames, folds = groups(q['k']), groups(q['fold'])
    require(set(frames) == set(range(4,20) if mode == 'cc' else range(20,38)), 'Unexpected frames')
    require(set(folds) == (set(range(4)) if mode == 'spatial' else {-1}), 'Folds')
    require(all(0 <= d <= a <= 100 for d,a in zip(dual,y)), 'Distance labels')
    if mode == 'cc':
        require(y == dual, 'CC should have a single readout')
    for c in q.keys() - {'k','id','index','fold','tile'}:
        require(min(q[c]) >= 0 and max(q[c]) <= (1 if c in PROB.values() else 100), c)
    head = dict(src=src, mode=mode)
    n, nf = len(y), len(frames)
    cache = {}

    def score(c):
        if c not in cache:
            cache[c] = losses(y,q[c],frames,folds)
        return cache[c]

    def hits(c):
        return sum(y[i] >= 20 for i in rank10(q[c],frames))

    prior = None
    for model, c in STAGES.items():
        v = score(c)
        tables['progression'].append(dict(**head, model=model, n=n, frames=nf, **public(v),
            gain_vs_previous=prior['rmse']-v['rmse'] if prior else '',
            wins_vs_previous=wins(prior,v) if prior else ''))
        prior = v
        if mode == 'spatial':
            for fold, ix in sorted(folds.items()):
                rmse = math.sqrt(fmean((q[c][i]-y[i])**2 for i in ix))
                tables['quadrants'].append(dict(**head, model=model, fold=fold, n=len(ix), rmse=rmse))

    events = sum(v >= 20 for v in y)
    for task, models in [('classification',PROB), ('regression',STAGES)]:
        for model, c in models.items():
            top = rank10(q[c],frames)
            count = sum(y[i] >= 20 for i in top)
            strict = sum(dual[i] >= 20 for i in top)
            tables['selection'].append(dict(**head, task=task, model=model, n=n, events=events,
                take=len(top), hits=count, strict=strict, precision=count/len(top), recall=count/events))

    contrasts = [('r32', a, 'r30'+'ABC'.replace(a,''), 'r30ABC') for a in 'ABC']
    contrasts += [('equal4_shape','B','eq_shapeAC','eq_shapeABC'), ('equal4_motion','B','eq_r30AC','eq_r30ABC')]
    for series, added, low, high in contrasts:
        a,b = score(low), score(high)
        before, after = hits(low), hits(high)
        test = joint_range(q,low) if series == 'r32' else ('','','')
        tables['ablation'].append(dict(**head, series=series, added=added, n=n,
            without=a['rmse'], full=b['rmse'], gain=a['rmse']-b['rmse'],
            hits_before=before, hits_after=after, gain_hits=after-before,
            equal_gain=a['equal_quad']-b['equal_quad'] if mode == 'spatial' else '',
            joint_runs=test[0], joint_min=test[1], joint_max=test[2]))

    for c in ['r30ABC','phase','now','change','amp','pABC','front','back','recent','earlier']:
        v = score(c)
        tables['amplitude'].append(dict(**head, cohort='all', model=c, n=n, **public(v),
                                       gain_vs_now=score('now')['rmse']-v['rmse']))
    if mode == 'direct':
        values = [score('fake'+str(i))['rmse'] for i in range(10)]
        tables['shuffle'].append(dict(**head, comparison='amplitude', metric='rmse',
            runs=len(values), minimum=min(values), maximum=max(values), actual=score('amp')['rmse']))

    restricted = data.read(name + '_motion')
    ix = [bykey[v] for v in keys(restricted)]
    obs = [y[i] for i in ix]
    fold = groups(q['fold'][i] for i in ix)
    fr = groups(restricted['k'])
    for c in ['now','fixed','shift','resid','follow','both']:
        require(min(restricted[c]) >= 0 and max(restricted[c]) <= 100, c)
        score34 = losses(obs, restricted[c], fr, fold)
        if c == 'now':
            baseline = score34['rmse']
        tables['amplitude'].append(dict(**head, cohort='motion', model=c, n=len(ix),
                                       **public(score34), gain_vs_now=baseline-score34['rmse']))


def shuffle_controls(data,tables):
    q = data.read('sham')
    for src, ix in groups(q['src']).items():
        require(sorted(q['seed'][i] for i in ix) == list(range(10)), 'Seeds')
        row = next(r for r in tables['ablation'] if r['src']==src and r['mode']=='direct'
                   and r['series']=='equal4_motion')
        for metric, values in [('gain',[q['rmse_AC'][i]-q['rmse_ABC'][i] for i in ix]),
                               ('gain_hits',[q['hits_ABC'][i]-q['hits_AC'][i] for i in ix])]:
            tables['shuffle'].append(dict(src=src, mode='direct', comparison='neighbors', metric=metric,
                runs=len(values), minimum=min(values), maximum=max(values), actual=row[metric]))


def precursor(data,tables):
    p = data.read('pairs')
    c = data.read('counts')
    require(all(0 <= n <= min(e,t-e) for n,e,t in zip(c['pairs'], c['event'], c['risk'])),
            'Pair count exceeds available events or controls')
    paircounts = Counter(zip(p['src'],p['k']))
    require(paircounts == Counter(dict(zip(zip(c['src'],c['k']), c['pairs']))), 'Pair count')
    events = dict(zip(zip(c['src'],c['k']),c['event']))
    epoch = ['cc' if s=='cc' else ('late' if k>=20 else 'early') for s,k in zip(p['src'],p['k'])]
    g = groups(zip(p['src'], epoch))
    d = [tuple(v) for v in zip(*(p[c] for c in ('ed','ed2','cd','cd2')))]
    for src, period in [('tr','late'),('rt','late'),('cc','cc'),('tr','early'),('rt','early')]:
        ix = g[src,period]
        subsets = dict(all=ix, near=[i for i in ix if max(d[i])<40], far=[i for i in ix if min(d[i])>=40])
        if src != 'cc':
            subsets['outside'] = [i for i in ix if not p['ebump'][i] and not p['cbump'][i]]
        for label, kept in subsets.items():
            e = [p['ea-1'][i]-p['ea-2'][i] for i in kept]
            r = [p['ca-1'][i]-p['ca-2'][i] for i in kept]
            diff = [a-b for a,b in zip(e,r)]
            prev = [p['ea-2'][i]-p['ea-3'][i]-p['ca-2'][i]+p['ca-3'][i] for i in kept]
            frames = groups(p['k'][i] for i in kept)
            frame_mean = [fmean(diff[i] for i in ids) for ids in frames.values()]
            tables['precursor'].append(dict(src=src, epoch=period, subset=label,
                events=sum(events[src,k] for k in frames) if label=='all' else '',
                pairs=len(kept), frames=len(frames), negative_frames=sum(a<0 for a in frame_mean),
                event_pm=fmean(e), control_pm=fmean(r), delta_pm=fmean(diff),
                previous_delta_pm=fmean(prev), equal_frame_pm=fmean(frame_mean)))


def compute(folder):
    data, tables = Data(folder), defaultdict(list)
    for mode in ['direct','spatial','cc']:
        for src in ['tr','rt']:
            cohort(data,tables,src,mode)
    shuffle_controls(data,tables)
    precursor(data,tables)
    require(data.used == set(data.manifest), 'Incomplete manifest coverage')
    return tables


def compare(tables, folder, *, atol=1e-9, rtol=0):
    for name, rows in tables.items():
        saved = csv_rows(folder / (name + '.csv'))
        require(len(saved)==len(rows), name)
        for i,(a,b) in enumerate(zip(rows,saved),2):
            require(a.keys()==b.keys(), name)
            for k,v in a.items():
                ok = math.isclose(v,float(b[k]),abs_tol=atol,rel_tol=rtol) if isinstance(v,float) else str(v)==b[k]
                require(ok, f'{name} row {i}, {k}: expected {b[k]}, found {v}')


def write(tables, folder):
    folder.mkdir(exist_ok=True,parents=True)
    for name, rows in tables.items():
        with (folder / (name + '.csv')).open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            for row in rows:
                w.writerow({k:f'{v:.12f}' if isinstance(v,float) else v for k,v in row.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--data',type=Path,default=HERE/'data',help='Directory of frozen .csv.gz files')
    source.add_argument('--work',type=Path,help='CPU replay directory that contains mechanism_2_1')
    p.add_argument('--out',type=Path,help='Also write recomputed CSVs to a new directory')
    args = p.parse_args()
    if args.out and args.out.exists() and any(args.out.iterdir()):
        p.error('Use a new or empty output directory')
    if args.work:
        from pack_inputs import export
        root = args.work / 'mechanism_2_1'
        paths = [r['relative_to_mechanism_2_1'] for r in csv_rows(HERE/'data'/'sources.csv')]
        missing = [s for s in paths if not (root/s).is_file()]
        if missing:
            p.error(f'CPU replay incomplete: {len(missing)} files missing, including {root/missing[0]}')
        with tempfile.TemporaryDirectory(prefix='pfm-') as tmp:
            export(root,Path(tmp))
            tables = compute(Path(tmp))
    else:
        tables = compute(args.data)
    if args.out:
        write(tables,args.out)
        print(f'Wrote recomputed scores to {args.out}')
    if args.work:
        compare(tables,HERE/'tables',atol=1e-6,rtol=1e-7)
    else:
        compare(tables,HERE/'tables')
    print(f'OK: {sum(map(len,tables.values()))} rows in {len(tables)} tables')
    print('RMSE (nm)        R29     R30     R32     R33')
    for name,ix in groups([r['src']+' '+r['mode'] for r in tables['progression']]).items():
        print(f'{name:13}',*(f"{tables['progression'][i]['rmse']:7.3f}" for i in ix))
    for r in tables['selection']:
        if r['src']=='tr' and r['mode']=='direct' and r['model'] in ('r32','r33'):
            print(r['task'],r['model'],f"{r['hits']}/{r['take']}",f"recall={r['recall']:.2%}")


if __name__ == '__main__':
    main()
