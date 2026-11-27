"""CPU statistics from the compact scientific records. No forecasts or Torch needed."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter,defaultdict
from pathlib import Path
from trace_reader import associated

SCIENCE=Path(__file__).parent/'science'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def keyed(rows, fields, expected):
    result={tuple(r[k] for k in fields):r for r in rows}
    require(len(rows)==len(result) and set(result)==set(expected),'missing/duplicate/unexpected '+','.join(fields))
    return result


def verify(root=SCIENCE):
    def read(name):
        with (root/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f,delimiter=',' if name.endswith('.csv') else '\t'))
    def close(a,b):
        require(math.isfinite(float(a)) and abs(float(a)-float(b))<=1e-12,'reference mismatch')
    models=['iTransformer','S-Mamba','PatchTST','TimeMachine']
    stages={'Table12':(models,['96','336'],['best']), 'C02':(['PatchTST','S-Mamba'],['336'],['CAP10','CAP30'])}
    groups=[(s,m,h,e) for s,(models,hs,es) in stages.items() for m,h,e in itertools.product(models,hs,es)]
    seeds=['2023','2024','2025']
    keys=[(*g,sd) for g in groups for sd in seeds]
    fields=['stage','model','horizon','endpoint','seed']
    metrics=keyed(read('metrics.tsv'),fields,keys)
    ends=keyed(read('endpoints.tsv'),fields,keys)
    refs=keyed(read('group_summary.tsv'),['stage','model','H','endpoint'],groups)
    for g in groups:
        for stat in ('mse','mae'):
            v=[float(metrics[(*g,sd)][stat]) for sd in seeds]
            close(statistics.mean(v),refs[g]['mean_'+stat])
            close(statistics.stdev(v),refs[g]['sd_'+stat])
    for k,m in metrics.items():
        h=int(k[2])
        require(m['run_id']==ends[k]['run_id'] and int(m['windows'])==2881-h and
                int(m['elements'])==(2881-h)*h*7 and m['scale']=='training-standardized','metric identity')
    actualkeys=[k for k in keys if k[0]=='C02' and ends[k]['source_endpoint']==ends[k]['run_id']+'/'+k[3]]
    actual=keyed(read('c02_actual_scores.tsv'),fields,actualkeys)
    require(len(actual)==11 and all(v==metrics[k] for k,v in actual.items()),'actual score records')
    runs={e['run_id']:e for e in ends.values()}
    stops=keyed(read('training_stops.tsv'),['run_id'],[(r,) for r in runs])
    curves=defaultdict(list)
    epochs=read('epochs.tsv')
    require(Counter(r['stage'] for r in epochs)=={'Table12':188,'C02':121},'training record counts')
    for r in epochs:
        require(r['run_id'] in runs and all(math.isfinite(float(r[k])) for k in ('train_mse','val_mse','val_mae','lr')), 'curve')
        curves[r['run_id']].append(r)
    selection=keyed(read('selection.tsv'),['run_id','budget'],[(v['run_id'],k[3]) for k,v in ends.items() if k[0]=='C02'])
    for rid,e in runs.items():
        rows=curves[rid]; stop=stops[rid,]
        require([int(r['epoch']) for r in rows]==list(range(1,int(stop['epochs'])+1)) and rows,'epoch sequence')
        best=min(rows,key=lambda r:float(r['val_mse']))
        require(best['epoch']==stop['best_epoch'],'stop selection')
        close(best['val_mse'],stop['validation_mse'])
        if e['stage']=='C02':
            for budget in ('CAP10','CAP30'):
                n=min(len(rows),int(budget[3:]))
                b=min(rows[:n],key=lambda r:float(r['val_mse']))
                sel=selection[rid,budget]
                require(int(sel['observed_through'])==n and b['epoch']==sel['best_epoch'] and
                        sel['sha256']==ends['C02',e['model'],e['horizon'],budget,e['seed']]['weight_sha256'],'C02 endpoint')
                close(b['val_mse'],sel['validation_mse'])
    conditions=list(itertools.product(map(str,range(1,9)),['1','32']))
    repeats=[(*c,str(g)) for c in conditions for g in range(1,4)]
    times=keyed(read('timings.tsv'),['process','B','group','sample'],[(*r,str(i)) for r in repeats for i in range(1,201)])
    tref=keyed(read('timing_groups.csv'),['process','B','group'],repeats)
    table=keyed(read('table13.csv'),['process','B'],conditions)
    medians=defaultdict(list)
    for r in repeats:
        vals=sorted(float(times[(*r,str(i))]['ms']) for i in range(1,201))
        require(all(v>0 and math.isfinite(v) for v in vals),'invalid timing')
        median=statistics.median(vals)
        close(median,tref[r]['reported_median_ms'])
        close(vals[189]+0.05*(vals[190]-vals[189]),tref[r]['reported_p95_ms'])
        medians[r[:2]].append(median)
    for c in conditions:
        close(statistics.median(medians[c]),table[c]['median_of_three_medians_ms'])
        for mem in ('baseline_allocated','peak_allocated','peak_reserved'):
            close(int(table[c][mem+'_bytes'])/2**20,table[c][mem+'_MiB'])
    diag=list(itertools.product(['3','4','7','8'],['1','32']))
    summary=keyed(read('C04_EIGHT_CONDITIONS_PATH_SUMMARY.tsv'),['process','B'],diag)
    counts=Counter()
    for p,b in diag:
        folder=root/'diagnostics'/p/('B'+b)
        result=associated(json.loads((folder/'events.json').read_bytes()))
        require(result==json.loads((folder/'links.json').read_bytes()),'kernel identity')
        kernels=result['device_kernels']
        local=Counter(k['attribution'] for k in kernels)
        local['scan']=sum('selective_scan_fwd_kernel' in k['name'] and k['attribution']=='linked' for k in kernels)
        for k,ref in [('linked','linked'),('unidentified','unidentified'),('scan','linked_named_scan')]:
            require(local[k]==int(summary[p,b][ref]),'condition attribution')
        counts.update(local)
    require(counts=={'linked':434,'unidentified':218,'scan':32},'652 kernel events')
    for name,digest in json.loads((SCIENCE.parent/'science_hashes.json').read_bytes()).items():
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,'signed record '+name)
    return dict(logical_endpoints=len(ends),actual_C02_scores=len(actual),groups=len(groups),epochs=len(epochs),
                selections=len(selection),timings=len(times),technical_groups=len(tref),timing_conditions=len(table),
                diagnostic_conditions=len(diag),kernel_events=counts['linked']+counts['unidentified'],attribution=dict(counts))


if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
