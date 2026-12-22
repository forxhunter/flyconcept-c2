"""Bundle the small audit trail for a completed run without weights or raw outputs."""
import json,os,tarfile,hashlib
from pathlib import Path
root=Path(os.environ['C9E3_OUT'])
d=root/'train'
c=json.loads((d/'COMPLETE.json').read_text())
assert c['target_seconds']==172800 and c['minimum_sampled_busy_s']>=172800
assert len(c['lanes'])==8 and all(x['active']>=172800 and x['task']>=94 for x in c['lanes'])
assert len(json.loads((d/'summary.json').read_text()))>=1
paths=['train/SEAL.json','train/EVALUATED.json','jobs.jsonl','identity.json','probe/COMPLETE.json','probe/gpu.jsonl',
       'train/COMPLETE.json','train/gpu.jsonl','train/summary.json','train/rates.csv']
paths+=[f'probe/grid{i}.log' for i in range(8)]
paths+=[f'train/{i}/live.json' for i in range(8)]
name=root/'C9E3-results.tar.gz'
with tarfile.open(name.with_suffix('.part'),'w:gz') as out:
    for p in paths:out.add(root/p,arcname=p,recursive=False)
name.with_suffix('.part').replace(name)
with name.open('rb') as f:
    h=hashlib.sha256()
    for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
(root/'C9E3-results.tar.gz.sha256').write_text(h.hexdigest()+'  '+name.name+'\n')
print('Audit package',name)
