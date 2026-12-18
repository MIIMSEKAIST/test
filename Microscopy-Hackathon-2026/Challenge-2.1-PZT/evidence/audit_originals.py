"""Optional release check against the full research tree's original score tables."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

from pack_inputs import digest
from recompute import HERE, STAGES, compare, compute, csv_rows, require


def audit(root):
    for source in csv_rows(HERE/'data'/'sources.csv'):
        path = root/source['relative_to_mechanism_2_1']
        require(digest(path)==source['sha256'], f'Original source changed: {path}')
    scores = compute(HERE/'data')
    compare(scores,HERE/'tables')
    cache = {}
    diff = defaultdict(list)

    def find(table, **filters):
        if table not in cache:
            cache[table] = csv_rows(root/(table+'.csv'))
        match = [r for r in cache[table] if all(r[k]==str(v) for k,v in filters.items())]
        if len(match)!=1:
            raise ValueError((table,filters,len(match)))
        return table,match[0]

    def check(reference, **values):
        name, row = reference
        for column, value in values.items():
            if value=='':
                continue
            err = abs(float(row[column])-value)
            require(math.isfinite(err) and err<=1e-9, f'{name} {column} {row[column]} vs {value}')
            diff[name].append(err)

    def direction(row):
        return {k:row[k] for k in ['src','mode']}

    for z in scores['progression']:
        s, m = direction(z), z['model']
        if m=='r33':
            ref = find('round33/summary', **s, subset='all', model='line_pABC')
            check(ref,gain=z['gain_vs_previous'],wins=z['wins_vs_previous'],equal_quad=z['equal_quad'])
        else:
            ref = find('round32/regress/summary', **s, subset='all', model=STAGES[m])
            if s['mode']=='spatial':
                check(find('round32/regress/quadrants',src=s['src'],model=STAGES[m]),equal_weight_rmse=z['equal_quad'])
        check(ref,n=z['n'],frames=z['frames'],rmse=z['rmse'],mae=z['mae'])

    for z in scores['quadrants']:
        if z['model']!='r33':
            ref = find('round32/regress/summary',**direction(z),subset='fold'+str(z['fold']),model=STAGES[z['model']])
            check(ref,n=z['n'],rmse=z['rmse'])

    for z in scores['selection']:
        s, m = direction(z), z['model']
        if z['task']=='regression' and m!='r33':
            ref = find('round32/regress/summary',**s,subset='all',model=STAGES[m])
            check(ref,chosen=z['take'],strict_hits=z['strict'],P=z['precision'],R=z['recall'])
        else:
            label = {'r30':'old_base_p','r32':'old_abc_p','r33':'line_pABC_p'}[m] if z['task']=='classification' else 'line_pABC'
            ref = find('round33/summary',**s,subset='all',model=label)
            check(ref,take=z['take'],strict=z['strict'],precision=z['precision'],recall=z['recall'])
        check(ref,n=z['n'],events=z['events'],hits=z['hits'])

    for z in scores['ablation']:
        s, group = direction(z), z['added']
        if z['series']=='r32':
            check(find('round32/regress/contribution',**s,subset='all',group=group,condition='last'),
                  gain=z['gain'],rmse_old=z['without'],rmse_new=z['full'],more_hits=z['gain_hits'])
            check(find('round33/uncertainty/ranges',**s,which=group,kind='joint'),
                  runs=z['joint_runs'],min_gain=z['joint_min'],max_gain=z['joint_max'])
            if s['mode']=='spatial':
                check(find('round33/uncertainty/weight',**s,which=group,kind='quad'),equal_gain=z['equal_gain'])
        else:
            b = 'r30' if z['series']=='equal4_motion' else 'shape'
            check(find('round33/ablate/effects',**s,subset='all',baseline=b,group=group),
                  last=z['gain'],without=z['without'],full=z['full'],last_hits=z['gain_hits'])
            if s['mode']=='spatial':
                check(find('round33/ablate/effects',**s,subset='equal_quadrants',baseline=b,group=group),last=z['equal_gain'])

    for z in scores['amplitude']:
        s, m = direction(z), z['model']
        if z['cohort']=='motion':
            check(find('round34/summary',**s,subset='all',model=m),n=z['n'],rmse=z['rmse'],
                  mae=z['mae'],gain=z['gain_vs_now'],equal=z['equal_quad'])
        elif m in ('phase','pABC'):
            check(find('round33/audit',**s,group='feature',case='joint' if m=='pABC' else m),n=z['n'],score=z['rmse'])
        else:
            check(find('round34/sides/scores',**s,subset='all',model='none' if m=='r30ABC' else m),
                  n=z['n'],rmse=z['rmse'],mae=z['mae'],equal_quad=z['equal_quad'])

    for z in scores['precursor']:
        s = dict(src=z['src'],epoch=z['epoch'],kind='full')
        check(find('round34/pre/summary',**s,subset=z['subset']),n=z['pairs'],frames=z['frames'],
              negative=z['negative_frames'],epre=z['event_pm'],cpre=z['control_pm'],pre=z['delta_pm'],
              byframe=z['equal_frame_pm'],**{'diff-2':z['previous_delta_pm']})
        if z['subset']=='all':
            check(find('round34/pre/support',**s),event=z['events'],pairs=z['pairs'])

    for z in scores['shuffle']:
        src = z['src']
        if z['comparison']=='amplitude':
            name = 'round33/amplitude'
            scalars = [float(find(name,src=src,mode='direct',subset='all',name='fake'+str(i))[1]['rmse']) for i in range(10)]
        else:
            name = 'round33/ablate/'+src+'_sham'
            key = 'gain' if z['metric']=='gain' else 'delta_hits'
            scalars = [float(row[key]) for row in csv_rows(root/(name+'.csv'))]
        for v,w in zip([min(scalars),max(scalars)],[z['minimum'],z['maximum']]):
            require(abs(v-w)<1.e-9, name)
            diff[name].append(abs(v-w))
    report = csv.writer(sys.stdout,lineterminator='\n')
    report.writerow(['original_table','comparisons','max_absolute_error','sha256'])
    for name, vals in sorted(diff.items()):
        report.writerow([name+'.csv',len(vals),f'{max(vals):.6g}',digest(root/(name+'.csv'))])


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Original mechanism_2_1 directory')
    audit(p.parse_args().root)
