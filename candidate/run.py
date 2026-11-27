"""Run one experiment family in isolated child interpreters. Requires a prepared reader environment."""
import argparse,csv,importlib,json,os,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from common import ROOT,check,read,save,sha,runtime,precision,load_state
def endpoints():
    with (ROOT/'science/endpoints.tsv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f,delimiter='\t'))
def weights(a,row):
    from training_receipt import validate_run
    from conversion_index import archived_weights
    check(bool(a.converted) != bool(a.trained),'select one weight source')
    if a.converted:
        return archived_weights(a.converted, row)
    path,identity = validate_run(a.trained / row['run_id'], row)
    return path,identity,{}

def child(a,idx,group):
    import torch
    from kernel import seed_all,timing
    row=group[0];seed=int(row['seed']);runtime(seed);seed_all(seed);precision(torch)
    tasks=read(ROOT/'tasks.json')
    task=next(t for t in tasks if t['model']==row['model'] and t['H']==int(row['horizon']))
    ext=row['model'] in ['TimeMachine','PatchTST'];branch=ROOT/'original'/('batch_20261118' if ext else 'batch_20261105')
    sys.path.insert(0,str(branch))
    hist=importlib.import_module('controlled_extension' if ext else 'controlled_run')
    if ext:
        from adapter import build
        model,cfg,_=build(task['model'],task['H']);check(vars(cfg)==task['config'],'model configuration')
    else:model=importlib.import_module('model.'+task['model'].replace('-','_')).Model(SimpleNamespace(**task['config']))
    model=model.float().cuda().eval();check(sum(p.numel() for p in model.parameters())==task['params'],'registered parameter count')
    dest=a.out/row['run_id'];dest.mkdir(exist_ok=False)
    from runtime_identity import capture_environment
    env = capture_environment(torch)
    from model_identity import loaded_identity
    env['loaded_sources'] = loaded_identity(row['model'])
    save(dest/'environment.json',env)
    if a.job.startswith('score'):
        check(a.data and sha(a.data)==hist.EXPECTED,'data identity')
        H=task['H']
        ds=hist.Dataset_ETT_hour(str(a.data.parent),flag='test',size=[96,48,H],features='M',data_path=a.data.name,timeenc=1,freq='h')
        check(len(ds)==2881-H,'test windows')
        loader=hist.DataLoader(ds,batch_size=32,shuffle=False,drop_last=False,num_workers=0)
        outcomes={}; seen={}
        for item in group:
            path,ident,layout=weights(a,item);label=item['endpoint']
            reuse_key=(ident,read(a.trained/item['run_id']/'completion.json')[label]['best_epoch'] if a.trained and item['stage']=='C02' else None)
            if reuse_key in seen:
                origin=seen[reuse_key];outcomes[label]=dict(outcomes[origin],source_endpoint=origin)
            else:
                load_state(model,path,ident,**layout)
                res=hist.evaluate(model,loader,H,'cuda',dest/(label+'.npz'))
                check(res['windows']==2881-H and res['elements']==(2881-H)*H*7,'denominator')
                outcomes[label]=dict(res,source_endpoint=label,weight_sha256=ident,sidecar_sha256=layout.get('sidecar_sha256'));seen[reuse_key]=label
        save(dest/'completed_metrics.json',outcomes)
    else:
        path,ident,layout=weights(a,row);load_state(model,path,ident,**layout)
        binding=dict(task=task,weight_sha256=ident,sidecar_sha256=layout.get('sidecar_sha256'),environment=env,gpu_session=hardware())
        if a.job=='benchmark':
            import numpy as np
            series=timing(model,SimpleNamespace(horizon=task['H']))
            for cond in series:
                reps=cond['repetitions'];check(len(reps)==3 and all(len(g['raw_ms'])==200 and np.isfinite(g['raw_ms']).all() and min(g['raw_ms'])>0 for g in reps),'timing count')
                cond['median_of_three_medians_ms']=float(np.median([g['median_ms'] for g in reps]))
            save(dest/'results.json',series);save(dest/'identity.json',binding)
        else:
            from diagnostic import capture
            check(a.benchmark and read(a.benchmark/'session_complete.json')['job']=='benchmark','completed benchmark required')
            check(read(a.benchmark/row['run_id']/'identity.json')==binding,'benchmark/diagnostic binding')
            for B in (1,32):
                H=task['H']; tensors=[torch.zeros(shape,device='cuda') for shape in ((B,96,7),(B,96,4),(B,48+H,7),(B,48+H,4))]
                capture(model,tensors,dest/f'B{B}',task);del tensors
def hardware():
    import hashlib
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True).strip().splitlines()
    check(len(lines)==1,'single dedicated GPU required')
    return hashlib.sha256(lines[0].encode()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('job',choices=['train-history','train-c02','score-history','score-c02','benchmark','diagnose'])
    for key in ('data','converted','trained','benchmark','out'):ap.add_argument('--'+key,type=Path,required=key=='out')
    ap.add_argument('--child',type=int,help=argparse.SUPPRESS)
    ap.add_argument('--run-id', help='Select one matrix run for a reader verification')
    a=ap.parse_args()
    # Child processes receive the same preconditions as the dispatcher.
    from common import check_sources
    check_sources()
    rows=endpoints(); groups={}
    stage='C02' if a.job.endswith('c02') else 'Table12'
    for x in rows:
        if x['stage']==stage:groups.setdefault(x['run_id'],[]).append(x)
    if a.job in ('benchmark','diagnose'):
        groups={t['id']:groups[t['id']] for i,t in enumerate(read(ROOT/'tasks.json'),1) if a.job=='benchmark' or i in (3,4,7,8)}
    if a.run_id:
        check(a.job.startswith(('train','score')) and a.run_id in groups, 'invalid single-run selection')
        groups = {a.run_id: groups[a.run_id]}
    if a.child is not None:
        check(bool(a.trained) != bool(a.converted), 'choose exactly one checkpoint source')
        check(not a.job.startswith('train'), 'training uses its own interpreter')
    vals=list(groups.values())
    if a.child is not None:
        check(0<=a.child<len(vals),'process');child(a,a.child,vals[a.child]);return
    if a.job.startswith(('train','score')):check(a.data is not None and sha(a.data)==read(ROOT/'data_identity.json')['sha256'],'dataset')
    if not a.job.startswith('train'):
        check(bool(a.trained)!=bool(a.converted),'choose exactly one checkpoint source')
        for group in vals:
            for row in group: weights(a,row)
    a.out.mkdir(parents=True,exist_ok=False); machine=hardware(); children=[]
    if a.job=="benchmark":
        from telemetry import sample,monitored
        hw=sample();bound=[None,None,hw["uuid"],hw["driver_version"]]
    for i,g in enumerate(vals):
        row=g[0];sd=row['seed']; env=dict(os.environ,PYTHONHASHSEED=sd,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')
        check(hardware()==machine and not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU changed or occupied')
        if a.job.startswith('train'):
            model=row['model'].replace('-','_')
            if stage=='C02':path=ROOT/'extensions/C02'/('train_'+model+'.py');extra=[]
            else:
                ext=model in ['PatchTST','TimeMachine']
                path=ROOT/'original'/('batch_20261118/controlled_extension.py' if ext else 'batch_20261105/controlled_run.py')
                extra=['--model',model,'--horizon',row['horizon'],'--mode','train']
            cmd=[sys.executable,'-B',str(path),'--seed',sd,'--run-id',row['run_id'],'--out',str(a.out.resolve()),'--data',str(a.data.resolve()),*extra]
        else:cmd=[sys.executable,'-B',__file__,*sys.argv[1:],'--child',str(i)]
        if a.job=="benchmark":monitored(cmd,env,a.out/f"telemetry_{i+1}.jsonl",bound)
        else:subprocess.run(cmd,check=True,env=env)
        children.append(row["run_id"])
    save(a.out/'session_complete.json',dict(job=a.job,runs=children,gpu_session=machine))
if __name__=='__main__':main()
