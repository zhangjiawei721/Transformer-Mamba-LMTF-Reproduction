"""Bind loaded Python modules to the exact reader tree before computation."""
import sys
from pathlib import Path
from common import ROOT, check, read, sha

def expected_modules(model):
    early=model in ('iTransformer','S-Mamba')
    prefix='original/'+('batch_20261105' if early else 'batch_20261118')+'/'
    modules={'data_provider.data_loader':'src/data_provider/data_loader.py',
             'utils.timefeatures':'src/utils/timefeatures.py'}
    if early:
        name=model.replace('-','_')
        layers=['Embed','Mamba_EncDec','SelfAttention_Family'] if model=='S-Mamba' else ['Embed','SelfAttention_Family','Transformer_EncDec']
        modules['model.'+name]='src/model/'+name+'.py'
        modules.update({'layers.'+n:'src/layers/'+n+'.py' for n in layers})
        modules['utils.masking']='src/utils/masking.py'
    else:
        modules['adapter']='adapter.py'
        modules['models.'+model]='vendor/'+model+'/models/'+model+'.py'
        if model=='TimeMachine':
            modules['RevIN.RevIN']='vendor/TimeMachine/RevIN/RevIN.py'
        else:
            for n in ('PatchTST_backbone','PatchTST_layers','RevIN'):
                modules['layers.'+n]='vendor/PatchTST/layers/'+n+'.py'
    return {name:prefix+rel for name,rel in modules.items()}


def expected_identity(model):
    external=read(ROOT/'external_files.json')
    local=read(ROOT/'runtime_files.json')
    return {rel:external[rel]['sha256'] if rel in external else local[rel]
            for rel in expected_modules(model).values()}


def loaded_identity(model):
    result={}
    for name,rel in expected_modules(model).items():
        source=Path(sys.modules[name].__file__).resolve()
        check(source==(ROOT/rel).resolve(),'imported wrong '+name)
        result[rel]=sha(source)
    check(result==expected_identity(model), 'loaded model source hash')
    return result
