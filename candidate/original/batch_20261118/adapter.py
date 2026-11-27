from pathlib import Path
from types import SimpleNamespace
import hashlib, importlib, json, sys
import torch

ROOT = Path(__file__).resolve().parent

class ForecastAdapter(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x, x_mark, decoder, y_mark):
        return self.backbone(x)

def build(name, horizon):
    if name not in ('PatchTST', 'TimeMachine') or horizon not in (96,336):
        raise ValueError('Unknown configuration')
    directory = ROOT / 'vendor' / name
    sys.path.insert(0, str(directory))
    data = json.loads((ROOT/'configs.json').read_text())[name][str(horizon)]
    module = importlib.import_module('models.' + name)
    if not Path(module.__file__).resolve().is_relative_to(directory):
        raise RuntimeError('Unexpected model module')
    config = SimpleNamespace(**data['model'])
    return ForecastAdapter(module.Model(config)), config, data['lr']
