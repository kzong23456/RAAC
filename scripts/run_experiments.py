"""Plan or serially execute frozen experiments on an explicitly selected device."""
from pathlib import Path
import argparse,hashlib,json,os,signal,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]

def run_bounded(command,env,seconds):
    options={'cwd':ROOT,'env':env}
    if os.name=='posix':options['start_new_session']=True
    proc=subprocess.Popen(command,**options)
    try:
        code=proc.wait(timeout=seconds)
    except (subprocess.TimeoutExpired,KeyboardInterrupt):
        if os.name=='posix':os.killpg(proc.pid,signal.SIGTERM)
        else:subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if os.name=='posix':os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=10)
        raise
    if code:raise subprocess.CalledProcessError(code,command)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset');p.add_argument('--seed',type=int);p.add_argument('--method')
    p.add_argument('--family',choices=['equal_budget','strong_baseline','external','convergence_800'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--gpu')
    p.add_argument('--cpu-threads',type=int,default=min(2,max(1,(os.cpu_count() or 1)-30)));p.add_argument('--timeout',type=float,default=21600)
    p.add_argument('--execute',action='store_true');args=p.parse_args()
    if args.device=='cuda' and (not args.gpu or ',' in args.gpu):p.error('Specify exactly one device using --gpu')
    if args.device=='cpu' and args.gpu:p.error('--gpu is incompatible with CPU mode')
    if args.cpu_threads<1 or args.cpu_threads>max(1,(os.cpu_count() or 1)-30):p.error('CPU thread count must preserve 30 available cores')
    runs=json.loads((ROOT/'data/runs.json').read_text())
    selected=[r for r in runs if all(v is None or r[k]==v for k,v in [('dataset',args.dataset),('seed',args.seed),('method',args.method),('family',args.family)])]
    if not selected:p.error('No runs match the filters')
    print(json.dumps({'runs':len(selected),'execution':args.execute,'parallel_workers':1,'device':args.device}),flush=True)
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=args.gpu if args.device=='cuda' else ''
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]=str(args.cpu_threads)
    env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg'
    for r in selected:
        dataset,seed,method=r['dataset'],r['seed'],r['method'];family=r['family']
        out=Path('results/reruns')/family/dataset/f'seed_{seed}'/method
        common=['--dataset',dataset,'--seed',str(seed),'--device',args.device,'--cpu-threads',str(args.cpu_threads),'--expected-visible-gpu',env['CUDA_VISIBLE_DEVICES']]
        prep=Path('data/processed')/dataset/f'seed_{seed}'
        inference=ROOT/r['inference_input_path']
        if method=='GraphCliff':
            train=[sys.executable,'scripts/train_graphcliff.py',*common,'--output-dir',out.as_posix()]
            pred=[sys.executable,'scripts/predict_graphcliff.py',*common,'--checkpoint-dir',out.as_posix(),'--output-dir',(out/'stress').as_posix(),'--stress-file',inference.as_posix()]
        else:
            variant='canonical' if method=='canonical_800' else method
            extra=['--variant',variant]
            if family=='external':extra+=['--config-dataset','CHEMBL233_Ki']
            train=[sys.executable,'scripts/train_acanet.py',*common,*extra,'--epochs',str(800 if family=='convergence_800' else 100),'--checkpoint-every','1','--output-dir',out.as_posix()]
            pred=[sys.executable,'scripts/predict_acanet.py',*common,*extra,'--partition','test','--checkpoint-dir',(ROOT/out).as_posix(),'--output-dir',(out/'stress').as_posix(),'--stress-file',inference.as_posix()]
        if not args.execute:
            print(json.dumps({'family':family,'dataset':dataset,'seed':seed,'method':method}));continue
        # Data are expanded without any test-label dependency in training.
        run_bounded([sys.executable,'scripts/materialize_data.py','--dataset',dataset,'--seed',str(seed)],env,120)
        folder=ROOT/out;folder.mkdir(parents=True,exist_ok=True)
        identity={'dataset':dataset,'seed':seed,'method':method,'family':family,'device':args.device,'training_command':train[1:],'prediction_command':pred[1:]}
        checked=[ROOT/'configs/upstream.json',ROOT/'configs/protocol.json',ROOT/'configs/acanet'/f'{"CHEMBL233_Ki" if family=="external" else dataset}.json'] if method!='GraphCliff' else [ROOT/'configs/upstream.json',ROOT/'configs/protocol.json']
        checked+=list((ROOT/'scripts').glob('*.py'))+list((ROOT/'data/frozen'/dataset/f'seed_{seed}').glob('*.gz'))+[inference]
        identity['input_sha256']={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(checked)}
        for field in ['training_command','prediction_command']:
            identity[field]=[str(v).replace(str(ROOT),'ROOT') for v in identity[field]]
        task=folder/'task.json'
        if task.exists() and json.loads(task.read_text())!=identity:raise RuntimeError('Run settings changed; use a fresh result folder')
        task.write_text(json.dumps(identity,indent=2))
        run_bounded(train,env,args.timeout);run_bounded(pred,env,args.timeout)

if __name__=='__main__':main()
