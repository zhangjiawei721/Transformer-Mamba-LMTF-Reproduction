"""Recompute archived results from public-input identities, without a model."""
import argparse,csv,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from trace_reader import associated
ROOT=Path(__file__).resolve().parent
def require(ok,why):
    if not ok:raise ValueError(why)
def read(name,sep='\t'):
    with (ROOT/'science'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=sep))
def targets(path,H):
    require(hashlib.sha256(path.read_bytes()).hexdigest()=='f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066','data SHA')
    df=pd.read_csv(path)
    require(list(df)==['date','HUFL','HULL','MUFL','MULL','LUFL','LULL','OT'] and len(df)==17420,'data layout')
    values=df.iloc[:,1:].values
    scaled=StandardScaler().fit(values[:8640]).transform(values[11520:14400]).astype('<f4')
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(scaled,H,axis=0).transpose(0,2,1))
def verify(data,preds):
    from record_stats import verify as compact_verify
    compact_verify()
    result=[]; groups=defaultdict(list); expected=read('metrics.tsv')
    targets_by_h={h:targets(data,h) for h in (96,336)}
    for row,ref in zip(read('endpoints.tsv'),expected,strict=True):
        require(all(row[k]==ref[k] for k in ['model','seed','run_id','endpoint']),'endpoint identity')
        truth=targets_by_h[int(row['horizon'])]; tag=row['pred_payload_sha256']
        pred=np.load(preds/(tag+'.npy'),allow_pickle=False)
        require(hashlib.sha256(truth.tobytes()).hexdigest()==row['true_payload_sha256'],'target payload '+row['horizon'])
        require(pred.shape==truth.shape and pred.dtype.str=='<f4' and pred.flags.c_contiguous and hashlib.sha256(pred.tobytes()).hexdigest()==tag,'prediction payload')
        ss=sa=0.
        for j in range(0,len(pred),32):
            err=pred[j:j+32].astype('float64')-truth[j:j+32].astype('float64')
            ss+=float(np.square(err).sum());sa+=float(np.abs(err).sum())
        scores=[ss/pred.size,sa/pred.size]
        delta=[abs(v-float(ref[k])) for v,k in zip(scores,['mse','mae'])]
        require(max(delta)<=1e-12 and np.isfinite(scores).all(),str([row['run_id'],delta]))
        result.append([row['run_id'],row['endpoint'],*scores,*delta])
        groups[row['stage'],row['model'],row['horizon'],row['endpoint']].append(scores)
    summaries=[]
    for key,values in groups.items():
        require(len(values)==3,'seed count')
        summaries.append([*key,*np.mean(values,axis=0),*np.std(values,axis=0,ddof=1)])
    require(len(result)==36 and len(summaries)==12,'result coverage')
    series=defaultdict(list)
    for x in read('timings.tsv'):series[x['process'],x['B'],x['group']].append(float(x['ms']))
    med=defaultdict(list)
    for x in read('timing_groups.csv',','):
        v=series[x['process'],x['B'],x['group']]
        require(len(v)==200 and abs(np.median(v)-float(x['reported_median_ms']))<1e-12 and abs(np.percentile(v,95)-float(x['reported_p95_ms']))<1e-12,'technical repeat')
        med[x['process'],x['B']].append(np.median(v))
    for x in read('table13.csv',','):
        require(abs(np.median(med[x['process'],x['B']])-float(x['median_of_three_medians_ms']))<1e-12,'table13 latency')
        for k in ('baseline_allocated','peak_allocated','peak_reserved'):
            require(abs(int(x[k+'_bytes'])/2**20-float(x[k+'_MiB']))<1e-12,k)
    counts=Counter()
    for path in sorted((ROOT/'science/diagnostics').glob('*/*/events.json')):
        links=associated(json.loads(path.read_bytes()));require(links==json.loads(path.with_name('links.json').read_bytes()),'event attribution')
        for k in links['device_kernels']:
            counts[k['attribution']]+=1
            if k['attribution']=='linked' and 'selective_scan_fwd_kernel' in k['name']:counts['scan']+=1
    require(counts=={'linked':434,'unidentified':218,'scan':32},'C04 totals')
    curves=defaultdict(list)
    for x in read('epochs.tsv'):curves[x['run_id']].append(x)
    for x in read('selection.tsv'):
        v=min(curves[x['run_id']][:int(x['observed_through'])],key=lambda y:float(y['val_mse']))
        require(v['epoch']==x['best_epoch'] and float(v['val_mse'])==float(x['validation_mse']),'selection')
    return dict(endpoints=result,groups=summaries,group_columns=['stage','model','H','budget','mean_mse','mean_mae','sd_mse','sd_mae'],endpoint_columns=['run','budget','mse','mae','abs_diff_mse','abs_diff_mae'],timing_samples=sum(map(len,series.values())),timing_groups=len(series),conditions=len(med),kernels=dict(counts),target_sha256={h:hashlib.sha256(v.tobytes()).hexdigest() for h,v in targets_by_h.items()})
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('data','predictions','report'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    report=verify(a.data,a.predictions)
    with a.report.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
