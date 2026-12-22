import os, json, time
from pathlib import Path
root = Path(os.environ['C9E3_OUT'])
if not (root/'train').exists():
    dirs = sorted(root.glob('probe*'),key=lambda p:p.stat().st_mtime)
    if not dirs:
        raise SystemExit('Waiting for probe')
    d = dirs[-1]
else:
    d = root/'train'
print(d)
if (d/'gpu.jsonl').exists():
    line = (d/'gpu.jsonl').read_text().splitlines()[-1]
    row = json.loads(line)
    print('sample age seconds',round(time.time()-row['time']))
    for k,v in row['gpu'].items():
        print(k,v)
if (d/'util.json').exists():
    print('sampled hours (minimum across GPUs)',min(json.loads((d/'util.json').read_text()))/3600)
for i in range(8):
    path = d/str(i)/'live.json'
    if path.exists():
        r = json.loads(path.read_text())
        print(i,r['arm'],r['seed'],r['step'],'/',r['budget'],round(r['active']/3600,3),'hours',
              round(r['tokens_s']),'tokens/s',round(time.time()-r['time']),'s ago')
    else:
        print(i,'waiting')
print('Training budget complete, check evaluation separately' if (d/'COMPLETE.json').exists() else 'Budget not confirmed')
if d.name=='train':
    rows=[json.loads(p.read_text()) for p in sorted(d.glob('[0-7]/live.json'))]
    if len(rows)==8 and (d/'util.json').exists():
        trained=[r['active']/3600 for r in rows]
        busy=min(json.loads((d/'util.json').read_text()))/3600
        print('Training hours',round(sum(trained),2),'/ 384 total; slowest lane',round(min(trained),2),'/ 48')
        print('Minimum-utilization equivalent hours',round(busy,2),'/ 48')
        print('Lower bound on remaining hours',round(max(0,48-min(trained),48-busy),2))
        print('Full matched rounds guaranteed by live task index',min(r['task'] for r in rows)//94)
if (d/'SEAL.json').exists():
    print('Frozen evaluations',len(list(d.glob('[0-7]/r*_*.json'))),'/',len(json.loads((d/'SEAL.json').read_text())['weights']))
print('Results packaged:',(root/'C9E3-results.tar.gz').exists())
