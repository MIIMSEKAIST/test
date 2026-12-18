"""Optional re-export from frozen research files. Reads the originals without imports or fitting."""
import argparse
import csv
import gzip
import hashlib
import io
from itertools import zip_longest
from pathlib import Path

KEY = 'field k id index'.split()
ID = 'k id index'.split()
Y = 'other dual'.split()


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1048576), b''):
            sha.update(block)
    return sha.hexdigest()


def project(path, cols, rows):
    with path.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb',
                                             compresslevel=6, mtime=0) as zipped, \
            io.TextIOWrapper(zipped, encoding='utf8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(cols)
        count = 0
        for row in rows:
            writer.writerow([row[k] for k in cols])
            count += 1
        if not count:
            raise ValueError(f'Empty input for {path}')
    return count


def check_same(a, b):
    if a is None or b is None or any(a[k] != b[k] for k in KEY):
        raise ValueError('Row keys differ')
    if any(abs(float(a[k])-float(b[k])) > 1e-8 for k in Y):
        raise ValueError('Labels differ')
    if 'fold' in b and a['fold'] != b['fold']:
        raise ValueError('Fold mismatch')


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    sources, products = [], []

    def read(name):
        path = root / name
        op = gzip.open if name.endswith('.gz') else open
        with op(path, 'rt', encoding='utf8', newline='') as f:
            n = 0
            for n, row in enumerate(csv.DictReader(f), 1):
                yield row
        sources.append((name, n, digest(path)))

    def save(name, cols, rows):
        path = out / (name + '.csv.gz')
        n = project(path, cols, rows)
        products.append((path.name, n, digest(path)))

    for src in ('tr', 'rt'):
        for mode in ('direct', 'spatial', 'cc'):
            name = f'{src}_{mode}'
            files = [
                f'round32/regress/{name}.csv.gz', f'round32/detect/{name}.csv.gz',
                f'round33/{name}_line.csv.gz', f'round33/ablate/{name}.csv.gz',
                f'round33/{name}_amp.csv.gz', f'round33/{name}_audit.csv.gz',
                f'round34/sides/{name}.csv.gz']
            mapped = [
                'k id index tile fold other dual r29 r30 r30BC r30AC r30AB r30ABC'.split(),
                ['other_r30', 'other_r30ABC'], ['pABC', 'pABC_p'],
                ['shapeAC', 'shapeABC', 'r30AC', 'r30ABC'],
                ['now', 'change', 'amp'], ['phase'], ['front', 'back', 'recent', 'earlier']]
            if mode == 'direct':
                mapped[4].extend(f'fake{i}' for i in range(10))
            cols = [c if i != 3 else 'eq_' + c for i, names in enumerate(mapped) for c in names]
            labels = {}

            def rows():
                for records in zip_longest(*(read(f) for f in files)):
                    ref = records[0]
                    for row in records[1:]:
                        check_same(ref, row)
                    if ref['field'] != ('cc' if mode == 'cc' else src):
                        raise ValueError('Unexpected field')
                    for i, c, j, d in [(0,'r30ABC',4,'none'), (2,'pABC',5,'joint'), (4,'amp',6,'amp')]:
                        if abs(float(records[i][c])-float(records[j][d])) > 1e-8:
                            raise ValueError('Replicated predictions disagree')
                    labels[tuple(ref[k] for k in KEY)] = {k: ref[k] for k in KEY+Y+['fold']}
                    yield dict(zip(cols, (r[c] for r, names in zip(records, mapped) for c in names)))

            save(name, cols, rows())

            def restricted():
                for row in read(f'round34/{name}.csv.gz'):
                    check_same(labels[tuple(row[k] for k in KEY)], row)
                    yield row

            save(name + '_motion', ID + 'now fixed shift resid follow both'.split(), restricted())

    def gather(pattern, names, select=False):
        for src in names:
            for row in read(pattern.format(src=src)):
                if row['src'] != src:
                    raise ValueError('Source mismatch')
                if not select or row['kind'] == 'full':
                    yield row

    save('sham', 'src seed rmse_AC rmse_ABC hits_AC hits_ABC'.split(),
         gather('round33/ablate/{src}_sham.csv', ['tr', 'rt']))
    for tag, cols, ext in [
            ('pairs', 'src k ed ed2 cd cd2 ebump cbump ea-3 ea-2 ea-1 ca-3 ca-2 ca-1', '.gz'),
            ('counts', 'src k risk event pairs', '')]:
        save(tag, cols.split(), gather('round34/pre/{src}_' + tag + '.csv' + ext, ['tr','rt','cc'], True))

    for name, label, items in [('sources','relative_to_mechanism_2_1',sources), ('manifest','name',products)]:
        with (out / (name + '.csv')).open('w', encoding='utf8', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow([label,'rows','sha256'])
            w.writerows(sorted(items))
    print(f'{len(sources)} source files, {len(products)} projections in {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Original mechanism_2_1 directory')
    p.add_argument('--out', required=True, type=Path, help='New output directory')
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Choose a new or empty directory')
    export(a.root, a.out)
