import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def check(value,why):
    if not value:raise ValueError(why)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def check_sources():
    check(not sys.flags.optimize,'Disable Python optimize')
    for key in ('runtime_files.json','external_files.json'):
        for name,row in read(ROOT/key).items():
            expected=row if isinstance(row,str) else row['sha256']
            p=ROOT/name
            check(p.is_file() and sha(p)==expected,'Source identity: '+name)
def precision(torch):
    check(torch.cuda.device_count()==1 and torch.get_default_dtype()==torch.float32 and not torch.is_autocast_enabled(),'one visible FP32 GPU')
    check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'TF32')
def runtime(seed):
    check_sources()
    import torch
    # Resolve path-sensitive dependencies before the caller resets RNGs.
    from mamba_ssm.modules import mamba_simple
    from mamba_ssm.ops import selective_scan_interface
    import selective_scan_cuda
    check(torch.cuda.device_count()==1 and torch.__version__=="2.0.1+cu118" and torch.version.cuda=="11.8" and torch.backends.cudnn.version()==8700, "training/software gate")
    check(os.environ.get('PYTHONHASHSEED')==str(seed) and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','deterministic startup')
def save_state(state,path):
    from safetensors.torch import save_file
    versions=_versions(state._metadata)
    layout=json.dumps(dict(order=list(state),versions=versions),separators=(',',':'))
    save_file({k:v.detach().cpu().contiguous().clone() for k,v in state.items()},str(path),
              metadata={'inffus_state_layout_v1':layout})

def _versions(metadata):
    check(all(isinstance(k,str) and isinstance(v,dict) and set(v)=={'version'} and
              type(v['version']) is int and v['version'] in (1,2) for k,v in metadata.items()),
          'unsupported module metadata')
    return {k:v['version'] for k,v in metadata.items()}

def load_state(model,path,identity,*,sidecar=None,sidecar_sha256=None):
    from collections import OrderedDict
    from safetensors import safe_open
    from safetensors.torch import load_file
    check(path.suffix=='.safetensors' and sha(path)==identity,'checkpoint digest')
    with safe_open(str(path),framework='pt',device='cpu') as f:
        embedded=(f.metadata() or {}).get('inffus_state_layout_v1')
    if sidecar is not None:
        check(embedded is None and sha(sidecar)==sidecar_sha256,'historical sidecar binding')
        layout=read(sidecar)
        order=layout['original_order'];versions=layout['module_versions']
    else:
        check(embedded is not None and sidecar_sha256 is None,'missing authenticated layout')
        layout=json.loads(embedded);order=layout['order'];versions=layout['versions']
    data=load_file(str(path),device='cpu');expected=model.state_dict()
    check(len(order)==len(data) and set(order)==set(data)==set(expected) and
          all(data[k].shape==v.shape and data[k].dtype==v.dtype for k,v in expected.items()),'state contract')
    check(list(versions)==list(expected._metadata),'module tree')
    restored=OrderedDict((k,data[k]) for k in order)
    restored._metadata=OrderedDict((k,{'version':v}) for k,v in versions.items())
    _versions(restored._metadata)
    model.load_state_dict(restored,strict=True)
