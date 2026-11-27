"""Verify reader-produced training records before accepting an endpoint."""
import json
import math
import re

from common import ROOT, check, read, sha
from runtime_identity import validate_environment


def reference(row):
    configs = read(ROOT / 'science/run_configurations.json')
    matches = [c for c in configs if c['run_id'] == row['run_id']]
    check(len(matches) == 1, 'unknown or ambiguous run')
    return matches[0]


def validate_config(c, row):
    ref = reference(row)
    model, h, seed = row['model'], int(row['horizon']), int(row['seed'])
    check((ref['stage'], int(ref['H']), int(ref['seed'])) == (row['stage'], h, seed), 'matrix')
    args = c['args']
    check((args['model'], args['horizon'], args['seed'], args['run_id']) ==
          (model.replace('-', '_'), h, seed, ref['run_id']), 'model/horizon/seed/run')
    for key in ('model', 'learning_rate', 'batch_size', 'epochs_max', 'patience',
                'optimizer', 'weight_decay', 'precision'):
        check(c[key] == ref[key], 'training configuration: ' + key)
    check(c['data_sha256'] == read(ROOT/'data_identity.json')['sha256'], 'training data')
    branch = 'batch_20261118' if model in ('PatchTST', 'TimeMachine') else 'batch_20261105'
    check(c['source_manifest'] == read(ROOT/'original'/branch/'source_manifest.json'), 'model sources')
    check(c['runtime_manifest_sha256'] == sha(ROOT/'runtime_files.json'), 'runtime source')
    if row['stage'] == 'C02':
        check(c['candidate_manifest_sha256'] == c['runtime_manifest_sha256'], 'C02 manifest')
    validate_environment(c['environment'])
    check((c['torch'],c['cuda'],c['gpu']) == (c['environment']['torch'],c['environment']['cuda'],
          c['environment']['gpu']), 'config/environment mismatch')
    from model_identity import expected_identity
    check(c['loaded_sources'] == expected_identity(model), 'actual imported modules')
    return ref


def validate_run(run, row):
    ref = validate_config(read(run/'config.json'),row)
    rec = read(run/'completion.json')
    h = int(row['horizon'])
    cap = ref['epochs_max']
    logs = run/'logs/epochs.jsonl'
    check(rec['status'] == 'complete' and rec['run_id'] == row['run_id']
          and rec['test_evaluated'] is False, 'training completion')
    check(rec['config_sha256'] == sha(run/'config.json') and rec['epochs_log_sha256'] == sha(logs),
          'config or log digest')
    records = [json.loads(line) for line in logs.read_text().splitlines()]
    n = len(records)
    check(0 < n <= cap and rec['actual_epochs'] == n, 'actual epoch count')
    best, stale = math.inf, 0
    minima = []
    for epoch, record in enumerate(records, 1):
        v = record['validation']
        check(stale < 3 and record['epoch'] == epoch and record['test_evaluated'] is False,
              'epoch sequence or post-stop record')
        check(record['lr'] == ref['learning_rate'] * 0.5 ** max(0, epoch-2), 'learning rate')
        check(record['train_windows'] == 8545-h and v['windows'] == 2881-h and
              v['elements'] == (2881-h)*h*7 and v['scale'] == 'training-standardized', 'window identity')
        for x in (record['train_mse'], v['mse'], v['mae']):
            check(type(x) in (float, int) and math.isfinite(x) and x >= 0, 'invalid loss')
        improved = v['mse'] < best
        check(record['improved'] is improved, 'strict validation improvement')
        if improved:
            check(re.fullmatch('[0-9a-f]{64}', record['saved_weight_sha256']), 'saved checkpoint digest')
            best, best_epoch, stale = v['mse'], epoch, 0
        else:
            stale += 1
        minima.append((best_epoch, best))
    reason = 'patience' if stale == 3 else 'epoch_cap'
    check(rec['stop_reason'] == reason and (stale == 3 or n == cap), 'premature or invalid stop')
    labels = ('CAP10','CAP30') if cap == 30 else ('best',)
    accepted = {}
    for label in labels:
        observed = min(n, 10) if label == 'CAP10' else n
        sel = rec[label]
        path = run/'checkpoints'/(label+'.safetensors')
        check(sel['best_epoch'] == minima[observed-1][0] and sel['validation_mse'] == minima[observed-1][1]
              and sel['observed_through'] == observed, 'budget minimum: '+label)
        check(records[sel['best_epoch']-1]['saved_weight_sha256'] == sel['sha256'], 'checkpoint from selected epoch')
        check(path.stat().st_size == sel['size'] > 0 and sha(path) == sel['sha256'], 'selected weights: '+label)
        if cap == 30:
            check(read(run/(label+'.json')) == sel and sel['budget'] == label and
                  sel['file'] == path.relative_to(run).as_posix(), 'endpoint receipt')
        accepted[label] = (path, sel['sha256'])
    if cap == 30:
        same = accepted['CAP10'][1] == accepted['CAP30'][1]
        check(rec['identical_endpoint_bytes'] is same and rec['stale'] == stale
              and rec['hit_epoch_cap'] is (n == cap), 'C02 completion')
        if rec['CAP10']['best_epoch'] == rec['CAP30']['best_epoch']:
            check(same, 'same selected epoch with different weights')
    return accepted[row['endpoint']]
