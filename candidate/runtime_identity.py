"""Reader reference profile for the later session; collect before model work."""
import hashlib
import importlib.metadata as md
import importlib.util
import platform
import re
import subprocess
from pathlib import Path

from common import ROOT, check, precision, read, sha


def required_packages():
    pins = dict(line.split('==') for line in (ROOT/'reader-requirements.txt').read_text().splitlines() if line.strip())
    return dict(pins, **{'mamba-ssm':'1.2.0'})


def validate_environment(e):
    fixed = {'python':'3.10.21','system':'Linux','machine':'x86_64','torch':'2.0.1+cu118',
             'cuda':'11.8','cudnn':8700,'driver':'580.76.05','packages':required_packages(),
             'extensions':read(ROOT/'extension_hashes.json'), 'causal_package':False,
             'causal_module':False,'causal_cuda':False, 'causal_function':False,
             'fp32':True, 'tf32':False, 'autocast':False}
    check(all(type(e.get(k)) is type(v) and e[k] == v for k,v in fixed.items()), 'reader environment profile')
    check(bool(e['gpu']) and re.fullmatch('[0-9a-f]{64}', e['device_digest']), 'GPU identity')


def capture_environment(torch):
    from mamba_ssm.modules import mamba_simple
    from mamba_ssm.ops import selective_scan_interface
    import selective_scan_cuda
    precision(torch)
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version,name',
                                    '--format=csv,noheader'],text=True).strip().splitlines()
    check(len(rows) == 1, 'one physical GPU required')
    uuid, driver, name = [s.strip() for s in rows[0].split(',')]
    check(uuid.startswith('GPU-') and torch.cuda.get_device_name(0)==name, 'visible GPU mapping')
    try:
        md.version('causal-conv1d')
        causal_package=True
    except md.PackageNotFoundError:
        causal_package=False
    e = dict(python=platform.python_version(), system=platform.system(), machine=platform.machine(),
             torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
             driver=driver, gpu=name, device_digest=hashlib.sha256(uuid.encode()).hexdigest(),
             packages={k:md.version(k) for k in required_packages()},
             extensions=[sha(Path(m.__file__)) for m in (mamba_simple,selective_scan_interface,selective_scan_cuda)],
             causal_package=causal_package, causal_module=importlib.util.find_spec('causal_conv1d') is not None,
             causal_cuda=importlib.util.find_spec('causal_conv1d_cuda') is not None,
             causal_function=mamba_simple.causal_conv1d_fn is not None, fp32=torch.get_default_dtype()==torch.float32,
             tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
             autocast=torch.is_autocast_enabled())
    validate_environment(e)
    return e
