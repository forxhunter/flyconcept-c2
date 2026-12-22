"""Validate schedule, real metadata and simulated handoff. No formal result creation."""
import csv,json,os,subprocess,sys,tempfile,tarfile
from pathlib import Path
from unittest.mock import patch
import launch
from worker import ARMS,TARGET
root=Path(__file__).resolve().parent
os.chdir(root)
rows=list(csv.DictReader(open('matrix.csv')))
assert [r['arm'] for r in rows]==list(ARMS) and len(set(r['method_id'] for r in rows))==32
schedule=list(csv.DictReader(open('round0.csv')))
assert len(schedule)==752
for i,row in enumerate(schedule):
    lane,j=divmod(i,94)
    assert int(row['seed'])==41200+lane and row['arm']==ARMS[(j+lane)%94]
assert len({(r['seed'],r['arm']) for r in schedule})==752
assert TARGET==48*3600 and '--time=64:00:00' in Path('h200.slurm').read_text()
assert 'PASS all 94 configurations' in Path('grid_gpu.log').read_text()
assert 'Complete matched rounds 1' in Path('gpu.log').read_text()
class Job:
    def __init__(self,cmd,stdout,**kwargs):
        for a in ARMS[int(cmd[-1])::8]:print('PASS',a,file=stdout)
    def wait(self,timeout):return 0
    def poll(self):return 0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    d=p/'train'
    d.mkdir()
    q=p/'probe'
    q.mkdir()
    with patch.object(launch.subprocess,"Popen",Job), patch.object(launch.subprocess,"run",lambda cmd,stdout,check:stdout.write((root/"audit.json").read_bytes())):
        launch.preflight(q)
    c=dict(target_seconds=TARGET,minimum_sampled_busy_s=TARGET,lanes=[dict(active=TARGET,task=94)]*8)
    for f in ('train/SEAL.json','train/EVALUATED.json','jobs.jsonl','identity.json','probe/COMPLETE.json','probe/gpu.jsonl','train/gpu.jsonl','train/rates.csv'):
        (p/f).touch()
    for i in range(8):
        (d/str(i)).mkdir()
        (d/str(i)/'live.json').touch()
    (d/'summary.json').write_text('[{}]')
    (d/'COMPLETE.json').write_text(json.dumps(c))
    env=dict(os.environ,C9E3_OUT=tmp)
    subprocess.run([sys.executable,'handoff.py'],check=True,env=env,stdout=subprocess.DEVNULL)
    with tarfile.open(p/'C9E3-results.tar.gz') as archive:assert len(archive.getnames())==26
    c['minimum_sampled_busy_s']-=1
    (d/'COMPLETE.json').write_text(json.dumps(c))
    assert subprocess.run([sys.executable,'handoff.py'],env=env,stderr=subprocess.DEVNULL).returncode!=0
print('PASS 32 methods, 94 arms, 752 scheduled jobs, mock grid and 48h handoff checks')
