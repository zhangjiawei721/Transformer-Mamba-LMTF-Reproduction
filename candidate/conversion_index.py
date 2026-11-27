"""Verify an independently pinned conversion index and raw safetensors payloads."""
import csv
import hashlib
import json
import math
import re
import struct

from common import ROOT, check, read, sha

WIDTH = {'BOOL':1,'U8':1,'I8':1,'I16':2,'F16':2,'BF16':2,'I32':4,'F32':4,'I64':8,'F64':8}


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def tensor_manifest(path):
    with path.open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        check(2 <= n <= min(path.stat().st_size-8, 8*2**20), 'tensor header length')
        header=json.loads(f.read(n),object_pairs_hook=unique)
        header.pop('__metadata__',None)
        pos=0
        rows={}
        for name, t in sorted(header.items(),key=lambda item:tuple(item[1]['data_offsets'])):
            start,end=t['data_offsets']
            shape=t['shape']
            check(isinstance(shape,list) and all(type(x) is int and x>=0 for x in shape), 'tensor shape')
            check(start==pos and end-start==WIDTH[t['dtype']]*math.prod(shape)
                  and end<=path.stat().st_size-8-n,'tensor offsets')
            data=f.read(end-start)
            rows[name]=dict(dtype=t['dtype'],shape=shape,payload_sha256=hashlib.sha256(data).hexdigest())
            pos=end
        check(rows and not f.read(1),'empty or trailing payload')
        return rows


def validate_index(index, endpoints):
    expected={}
    for row in endpoints:
        expected.setdefault(row['weight_sha256'],[]).append(row['run_id']+'/'+row['endpoint'])
    objects=index['objects']
    check(len(expected)==32 and sum(map(len,expected.values()))==36 and set(objects)==set(expected),'index coverage')
    check(index['state']=='independently_accepted' and index['review_reference'] and
          re.fullmatch('[0-9a-f]{64}',index['conversion_environment_sha256']), 'unaccepted index')
    for key,labels in expected.items():
        obj=objects[key]
        check(sorted(obj['endpoints'])==sorted(labels) and obj['original_sha256']==key, 'endpoint assignment')
        check(obj['load_semantics']=='verified' and re.fullmatch('[0-9a-f]{64}',obj['semantics_report_sha256'])
              and re.fullmatch('[0-9a-f]{64}',obj['safetensors_sha256']) and obj['tensors'], 'incomplete conversion evidence')
        check(type(obj['tensors']) is dict, 'tensor index type')
        for name,tensor in obj['tensors'].items():
            check(name and tensor['dtype'] in WIDTH and type(tensor['shape']) is list and
                  all(type(d) is int and d>=0 for d in tensor['shape']) and
                  re.fullmatch('[0-9a-f]{64}',tensor['payload_sha256']), 'invalid tensor identity')



def archived_weights(folder,row):
    anchor=read(ROOT/'conversion_anchor.json')
    check(anchor['state']=='independently_accepted' and re.fullmatch('[0-9a-f]{64}',anchor['index_sha256']),
          'original-weight replay pending independent conversion acceptance')
    path=ROOT/'C01_ACCEPTED_CONVERSION_INDEX.json'
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==anchor['index_sha256'],'untrusted conversion index')
    index=json.loads(raw,object_pairs_hook=unique)
    with (ROOT/'science/endpoints.tsv').open(encoding='utf-8-sig') as stream:
        validate_index(index,list(csv.DictReader(stream,delimiter='\t')))
    key=row['weight_sha256']
    obj=index['objects'][key]
    check(row['run_id']+'/'+row['endpoint'] in obj['endpoints'], 'replay endpoint')
    asset=folder/key/'tensors.safetensors'
    sidecar=asset.with_name('metadata.json')
    check(sha(sidecar)==obj['metadata_sha256'], 'archived sidecar identity')
    metadata=json.loads(sidecar.read_bytes(),object_pairs_hook=unique)
    check(metadata['source_sha256']==key and metadata['module_versions']==obj['module_versions'],
          'archived layout binding')
    check(sha(asset)==obj['safetensors_sha256'] and tensor_manifest(asset)==obj['tensors'],'converted weight identity')
    return asset,obj['safetensors_sha256'],dict(sidecar=sidecar,sidecar_sha256=obj['metadata_sha256'])
