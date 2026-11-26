"""Single-task CPU audit: wrong-device refusal, timeout, failure and exact resume."""
from pathlib import Path
import json,os,subprocess,sys,uuid
from run_experiments import run_bounded

ROOT=Path(__file__).resolve().parents[1]

def main():
    import pandas as pd
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['PYTHONDONTWRITEBYTECODE']='1'
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[k]='2'
    folder=ROOT/'recomputed/runtime_checks'/uuid.uuid4().hex[:10];prep=folder/'inputs/seed_11';prep.mkdir(parents=True)
    source=ROOT/'data/frozen/CHEMBL262_Ki/seed_11'
    base=pd.read_csv(source/'base_train_val.csv.gz')
    labels=pd.read_csv(ROOT/'data/sources/moleculeace/CHEMBL262_Ki.csv.gz')
    val=base.loc[base.split.eq('val')].copy();flags=labels.cliff_mol
    val['cliff_mol']=val.row_index.map(flags).astype(bool)
    val=pd.concat([val.loc[val.cliff_mol].head(2),val.head(8)]).drop_duplicates('row_index')
    train=base.loc[base.split.eq('train')].head(24);small=pd.concat([train,val.drop(columns='cliff_mol')])
    small.to_csv(prep/'base_train_val.csv',index=False)
    aug=pd.read_csv(source/'aug_train_val.csv.gz');aug=aug.loc[aug.row_index.isin(small.row_index)];aug.to_csv(prep/'aug_train_val.csv',index=False)
    from resonance import forms
    stress=pd.DataFrame([{'row_index':int(row.row_index),'form_index':k,'SMILES':value,'y':float(row.y),'cliff_mol':bool(row.cliff_mol)} for row in val.itertuples(index=False) for k,value in enumerate(forms(row.SMILES,8))])
    stress.to_csv(prep/'validation_stress.csv',index=False)
    stress.drop(columns=['y','cliff_mol']).to_csv(prep/'test_stress.csv',index=False)
    records={}
    for kind in ['acanet','graphcliff']:
        common=['--dataset','CHEMBL262_Ki','--seed','11','--epochs','2','--device','cpu','--cpu-threads','2','--checkpoint-every','1','--prep-root',str(prep.parent)]
        if kind=='acanet':common+=['--variant','canonical']
        dest=folder/kind;dest.mkdir()
        def command(label,extra=()):return [sys.executable,f'scripts/train_{kind}.py',*common,'--output-dir',str(dest/label),*extra]
        wrong=env.copy();wrong['CUDA_VISIBLE_DEVICES']='0'
        with (dest/'wrong_device.log').open('w') as log:r=subprocess.run(command('wrong_device'),cwd=ROOT,env=wrong,stdout=log,stderr=subprocess.STDOUT,timeout=90)
        if r.returncode==0 or (dest/'wrong_device').exists():raise RuntimeError('Device refusal failed')
        try:
            run_bounded(command('timeout',['--sleep-before','30']),env,4)
            raise RuntimeError('Timeout was not enforced')
        except subprocess.TimeoutExpired:pass
        if (dest/'timeout/summary.json').exists():raise RuntimeError('Timed-out task reported completion')
        with (dest/'injected_failure.log').open('w') as log:r=subprocess.run(command('resume',['--fail-after-epoch','1']),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        if r.returncode==0 or not (dest/'resume/last_checkpoint.pt').exists():raise RuntimeError('Atomic failure checkpoint missing; inspect injected_failure.log')
        run_bounded(command('resume'),env,180);run_bounded(command('continuous'),env,180)
        import torch
        a=torch.load(dest/'resume/last_checkpoint.pt',map_location='cpu',weights_only=False);b=torch.load(dest/'continuous/last_checkpoint.pt',map_location='cpu',weights_only=False)
        if a['epoch']!=2 or b['epoch']!=2:raise RuntimeError('Resume did not complete the requested epoch')
        if not all(torch.equal(a['model_state_dict'][k],b['model_state_dict'][k]) for k in a['model_state_dict']):raise RuntimeError('Interrupted and continuous training states differ')
        if a['history']!=b['history']:raise RuntimeError('Interrupted and continuous histories differ')
        pc=[sys.executable,f'scripts/predict_{kind}.py','--dataset','CHEMBL262_Ki','--seed','11','--device','cpu','--cpu-threads','2','--prep-root',str(prep.parent),'--checkpoint-dir',str(dest/'resume')]
        if kind=='acanet':pc+=['--variant','canonical','--partition','test','--stress-file',str(prep/'test_stress.csv')]
        failure=['--fail-after-predictions'] if kind=='acanet' else ['--fail-after-batches','1']
        with (dest/'prediction_failure.log').open('w') as log:r=subprocess.run([*pc,'--output-dir',str(dest/'prediction_resume'),*failure],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        if not r.returncode:raise RuntimeError('Prediction failure injection did not stop')
        run_bounded([*pc,'--output-dir',str(dest/'prediction_resume')],env,180)
        run_bounded([*pc,'--output-dir',str(dest/'prediction_continuous')],env,180)
        left=pd.read_csv(dest/'prediction_resume/form_predictions.csv');right=pd.read_csv(dest/'prediction_continuous/form_predictions.csv')
        if not left.equals(right):raise RuntimeError('Resumed and continuous predictions differ')
        records[kind]={'wrong_device_refused':True,'timeout_terminated':True,'atomic_failure_checkpoint':True,'resume_equals_continuous':True,'prediction_failure_resume_equals_continuous':True,'epochs':2,'train_molecules':len(train),'validation_molecules':len(val)}
    result={'device':'cpu','threads':2,'single_task':True,'checks':records,'passed':True}
    (folder/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
