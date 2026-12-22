"""No training calls. Only evaluate complete rounds after verifying the full weight manifest."""
import hashlib,json,sys,subprocess,time
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from worker import ARMS,TARGET,dump,evaluate,build,BATCH
from diverse import TEST_N,evaluation

def read(p):
    return json.loads(p.read_text())

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def eligible(root):
    c=read(root/'COMPLETE.json')
    assert c['target_seconds']==TARGET and c['minimum_sampled_busy_s']>=TARGET
    assert len(c['lanes'])==8
    assert all(r['active']>=TARGET and r['task']>=len(ARMS) for r in c['lanes'])
    assert all((root/str(i)/'done.json').is_file() for i in range(8))
    return min(read(root/str(i)/'resume.meta')['task'] for i in range(8))//len(ARMS)

def seal(root):
    rounds=eligible(root)
    assert rounds>=1
    entries={}
    for r in range(rounds):
        for i in range(8):
            for a in ARMS:
                key=f'{i}/r{r}_{a}'
                base=root/key
                rec=read(base.with_suffix('.trained'))
                assert rec['seed']==41200+8*r+i and rec['arm']==a and rec['batch']==BATCH
                assert rec['step']==rec['budget']==4096*2**min(3,r)
                entries[key]=digest(base.with_suffix('.pt'))
    payload=dict(rounds=rounds,weights=entries,code=digest(Path(__file__).with_name('SHA256SUMS')))
    path=root/'SEAL.json'
    if path.exists():
        assert read(path)==payload
    else:
        assert not any(root.glob('[0-7]/r*_*.json'))
        dump(path,payload)

def evaluate_lane(root,i):
    lock=read(root/'SEAL.json')
    assert lock['rounds']==eligible(root)
    assert lock['code']==digest(Path(__file__).with_name('SHA256SUMS'))
    torch.cuda.set_device(i)
    device=torch.device(f'cuda:{i}')
    pools=evaluation(device,'test',TEST_N)
    for key,sha in lock['weights'].items():
        if not key.startswith(f'{i}/'):continue
        base=root/key
        meta=read(base.with_suffix('.trained'))
        dest=base.with_suffix('.json')
        raw=base.with_suffix('.npz')
        if dest.exists():
            prev=read(dest)
            assert prev['weight_sha']==sha and prev['trace_sha']==digest(raw)
            continue
        path=base.with_suffix('.pt')
        assert digest(path)==sha
        net=build(meta['arm'])
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        net.to(device).eval()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            rates=evaluate(net,meta['arm'].startswith('mask'),pools,device,BATCH,raw)
        dump(dest,dict(**meta,rates=rates,weight_sha=sha,trace_sha=digest(raw)))
        del net
        print('evaluated',key,flush=True)

def finish(root):
    seal(root)
    jobs=[]
    try:
        for i in range(8):
            with (root/f'eval{i}.log').open('a') as f:
                jobs.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),str(root),str(i)],
                                             stdout=f,stderr=f))
        while True:
            status=[j.poll() for j in jobs]
            if any(s not in (0,None) for s in status):raise RuntimeError(f'evaluation error {status}, see eval*.log')
            if all(s==0 for s in status):break
            time.sleep(5)
    finally:
        for j in jobs:
            if j.poll() is None:j.kill()
            j.wait()
    dump(root/'EVALUATED.json',dict(seal=digest(root/'SEAL.json')))

if __name__=='__main__':
    evaluate_lane(Path(sys.argv[1]),int(sys.argv[2]))
