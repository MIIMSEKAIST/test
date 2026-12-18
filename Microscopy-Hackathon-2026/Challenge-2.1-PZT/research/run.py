"""CPU reproduction from the included 60 IBW files. Only --work is writable."""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
SRC=ROOT/'src'
E=ROOT/'expected'
SCAN=['tr','rt']
FIELDS=SCAN+['cc']
MODES=['direct','spatial','cc']
MARK='.pfm-replay.json'
WORKFILES=['mechanism_2_1','prototypes','runs']
C='runs/ch2_1/'
P='prototypes/ch2_1/'
M='mechanism_2_1/'

def stages():
    """Commands in the same group may execute concurrently. Groups are ordered."""
    def step(s):return (M+s).split()
    def each(path,srcs=SCAN):return [step(path+' '+s) for s in srcs]
    def modes(p):return [step(f'{p} {s} {m}') for m in MODES for s in SCAN]
    yield 'raw',[[[P+'load_series.py',str(RAW/k),C+d+'/'+name+'.npz',scan]
                  for k,d,name,scan in [('HH','ch21hh','HH','retrace'),('HH','ch21hh','HH_trace','trace'),('CC','ch21','CC','retrace')]]]
    yield 'maps',[
        [[P+'register_series.py',C+d+'/'+k+'.npz',C+d+'/'+k+'.npz','0',C+d+'/warp.npy']
         for k,d in [('HH','ch21hh'),('CC','ch21')]],
        each('round6/maps.py',['HH','CC'])+[step('round6/mask.py')]]
    yield 'lines',[[step('round29/normal/normal.py')],[step('round30/width/mobility.py')]]
    yield 'fields',[each('round32/regress/fields32.py',FIELDS)]
    yield 'abc',[
        [step('round32/regress/fit32.py '+s+' direct cc spatial') for s in SCAN],
        each('round32/detect/test.py')+[step('round32/regress/scores32.py')],
        [step('round32/regress/rank32.py'),step('round32/detect/test.py')]]
    yield 'controls',[
        each('round32/regress/follow32.py')+[step('round32/transfer.py')],
        [step('round32/regress/verify32.py')]]
    yield 'ablate',[
        each('round33/ablate/train.py')+each('round33/ablate/sham.py'),
        [step('round33/ablate/score33.py')]]
    yield 'physical',[
        [step('round33/physical/read33.py'),step('round33/uncertainty/audit33.py')],
        [step('round33/physical/direction.py'),step('round33/physical/bvalue.py')]]
    yield 'profiles',[each('round33/geometry.py',FIELDS)+[step('round33/profile33.py build')]]
    yield 'predict',[
        each('round33/profile33.py')+each('round33/fit.py'),
        [step('round33/score.py')]]
    yield 'audit',[modes('round33/audit.py'),[step('round33/audit.py')]]
    yield 'amplitude',[modes('round33/amplitude.py'),[step('round33/amplitude.py')]]
    yield 'sides',[each('round34/sides/sides.py'),[step('round34/sides/score34.py')]]
    yield 'pre',[each('round34/pre/pair.py',FIELDS),
                 [step('round34/pre/summary.py'),step('round34/pre/sensitivity.py')]]
    yield 'motion',[each('round34/motion.py build',FIELDS),modes('round34/motion.py'),
                    [step('round34/summarize.py')]]
    yield 'verify',[[[M+'round34/checks/check.py',str(RAW)],step('round32/regress/rank32.py --check'),
                      step('round33/ablate/verify.py'),step('round33/physical/verify.py'),
                      step('round33/uncertainty/verify33.py'),step('round34/sides/verify.py'),step('round34/pre/verify.py'),step('round34/verify.py')]]

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inputs():
    signed={line.split(maxsplit=1)[1]:line.split()[0] for line in (ROOT/'raw.sha256').read_text().splitlines()}
    actual={p.relative_to(ROOT).as_posix():digest(p) for p in RAW.glob('*/*.ibw')}
    if len(actual)!=60 or signed!=actual:raise SystemExit('Missing or changed IBW files. Check raw.sha256.')
    ver={}
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if not line or line.startswith('#'):continue
        p,v=line.split('==')
        installed=importlib.metadata.version(p)
        ver[p]=installed
        if v!=installed:print(f'Warning: {p} {installed} differs from reference {v}',flush=True)
    print('Verified 60 source files, Python',sys.version.split()[0],flush=True)
    files=[ROOT/'run.py',ROOT/'raw.sha256',ROOT/'requirements.txt',*SRC.rglob('*.py')]
    return {'hashes':{str(p.relative_to(ROOT)):digest(p) for p in files},'python':sys.version.split()[0],'packages':ver}

def snapshot(work):
    return {str(p.relative_to(work)):digest(p) for folder in WORKFILES
            for p in (work/folder).rglob('*') if p.is_file() and p.suffix!='.py'}

def job(work,cmd,log):
    start=time.monotonic()
    env=os.environ.copy()
    for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        env[var]='1'
    for var in ['PYTHONPATH','PYTHONOPTIMIZE','PYTHONHOME']:env.pop(var,None)
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0')
    with log.open('w',encoding='utf-8') as out:
        print(cmd,file=out,flush=True)
        result=subprocess.run([sys.executable,'-B','-u',*cmd],cwd=work,env=env,stdout=out,stderr=subprocess.STDOUT)
        print('Seconds',round(time.monotonic()-start,3),file=out)
    if result.returncode:
        raise RuntimeError(f'Check {log}\n'+log.read_text(encoding='utf-8',errors='replace')[-1800:])

def write_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    temp.replace(path)

def main():
    steps=dict(stages())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('output'),help='new or previously used replay directory')
    parser.add_argument('--jobs',type=int,choices=[1,2],default=1,help='CPU workers')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true',help='verify a completed run, without training')
    group.add_argument('--from-stage',choices=steps,help='replace outputs from the selected stage onward')
    group.add_argument('--list',action='store_true',help='print stage order')
    args=parser.parse_args()
    if args.list:print(' '.join(steps));return
    if not __debug__ or sys.version_info<(3,11):raise SystemExit('Use Python 3.11+ without -O')
    work=args.work.resolve()
    if work==ROOT or ROOT.is_relative_to(work) or any(work.is_relative_to(p) for p in (RAW,SRC,E)):
        raise SystemExit('Choose a dedicated output folder')
    if args.check and not (work/MARK).is_file():raise SystemExit('No completed replay here')
    start=time.monotonic()
    spec=inputs()
    work.mkdir(parents=True,exist_ok=True)
    marker=work/MARK
    if marker.exists():
        state=json.loads(marker.read_text())
        if state['inputs']!=spec:raise SystemExit('Input files or Python environment changed. Choose an empty --work folder.')
    else:
        if any(work.iterdir()):raise SystemExit('Choose an empty --work folder')
        state={'inputs':spec,'finished':{}}
        write_json(marker,state)
    done=state['finished']
    if args.check:
        if list(done)!=list(steps):raise SystemExit('Incomplete replay. Resume with the same command without --check.')
        if snapshot(work)!=state.get('outputs'):raise SystemExit('Cached outputs missing or modified. Rerun from the appropriate --from-stage.')
    else:
        if args.from_stage:
            n=list(steps).index(args.from_stage)
            for name in list(steps)[n:]:done.pop(name,None)
            state.pop('outputs',None)
            write_json(marker,state)
        shutil.copytree(SRC,work,dirs_exist_ok=True)
        for folder in ['logs',C+'ch21hh',C+'ch21']:(work/folder).mkdir(parents=True,exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for name,groups in steps.items():
                if name in done:
                    print('Reusing',name,flush=True);continue
                t=time.monotonic()
                print(f'[{len(done)+1}/{len(steps)}] {name}',flush=True)
                for i,group in enumerate(groups):
                    calls=[pool.submit(job,work,cmd,work/'logs'/f'{name}_{i}_{j}.log') for j,cmd in enumerate(group)]
                    for call in calls:call.result()
                done[name]=round(time.monotonic()-t,2)
                write_json(marker,state)
                print('  elapsed',done[name],'s',flush=True)
        if 'outputs' not in state:
            state['outputs']=snapshot(work)
            write_json(marker,state)
        elif snapshot(work)!=state['outputs']:raise SystemExit('Outputs changed. Use --from-stage or a fresh --work directory.')
    job_cmd=[sys.executable,'-B',str(ROOT/'validate.py'),str(work/M),str(E)]
    subprocess.run(job_cmd,check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONUTF8':'1'})
    print('Complete.',round(time.monotonic()-start,1),'seconds.',work,flush=True)
if __name__=='__main__':main()
