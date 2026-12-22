import argparse, json, math, os, time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from data import bank, sample, T, MODES, P
from model import Writer, scores, objective, triplet_metrics

from methods import build,OTHERS
from diverse import training,evaluation,flips,NOISE,TESTS,TRAIN_N,FAMILIES
from design import ARMS,BASE,FACTOR,advance,sample_for,loss_for
TARGET = 48*3600
BATCH = 32


def atomic(path, write):
    tmp = path.with_suffix(path.suffix+'.part')
    with tmp.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def dump(path,obj):
    atomic(path,lambda f:f.write(json.dumps(obj,allow_nan=False).encode()))


@torch.no_grad()
def evaluate(net, restricted, pools, device, batch, dest):
    net.eval()
    summary, traces = {}, {}
    for mode, (x,end) in pools.items():
        for p in NOISE:
            # Identical noise for all seeds, arms and shifts; no sampling of layouts.
            g = torch.Generator(device=device).manual_seed(73004+TESTS.index(mode.split("_")[0]))
            noise = flips(x,g,p)
            xx = x ^ noise[:,None]
            key = f'{mode}_{p}'
            parts = []
            for z,e in zip(xx.split(batch),end.split(batch)):
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    parts.append(triplet_metrics(scores(net,z,restricted),z,e))
            per = {k:torch.cat([r[k] for r in parts]).cpu().numpy() for k in parts[0]}
            summary[key] = {k:float(a.mean()) for k,a in per.items() if a.dtype==np.bool_}
            for k,a in per.items():
                traces.setdefault(k,[]).append(a)
    traces={k:np.concatenate(v) for k,v in traces.items()}
    atomic(dest,lambda f:np.savez(f,**traces))
    return summary


def train(root,lane,smoke=False,probe=False,local=False):
    d = root / str(lane)
    d.mkdir(exist_ok=True,parents=True)
    device = torch.device('cpu' if smoke else f'cuda:{lane}')
    if not smoke:
        torch.cuda.set_device(lane)
    batch = 2 if smoke else (8 if local else BATCH)
    block = 1 if smoke else (4 if local else 32)
    state = d/'resume.pt'
    restore = torch.load(state,map_location='cpu',weights_only=True) if state.exists() else {}
    active = restore.get('active',0.)
    task = restore.get('task',0)
    steps_total = restore.get('steps_total',0)
    if (d/'done.json').exists():
        return
    pools = evaluation(device,'dev',1) if (smoke or local) else {}
    if smoke or local:
        pools={k:v for k,v in pools.items() if k.startswith(FAMILIES[0]+"_")}
    last_round=None
    while True:
        r,slot = divmod(task,len(ARMS))
        if r!=last_round:
            train_data=training(device,2 if smoke else 16 if local else TRAIN_N,r)
            last_round=r
        seed = 41200+8*r+lane
        arm = ARMS[(slot+lane)%len(ARMS)]
        restricted = arm.startswith('mask')
        pool = train_data[arm.split('_')[1]]
        budget = 2 if smoke else 8 if local else 512 if probe else 4096*2**min(3,r)
        torch.manual_seed(seed)
        gen = torch.Generator(device=device).manual_seed(seed+100000)
        net = build(arm,smoke).to(device)
        parameters=sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(),lr=2e-4,fused=not smoke)
        step = restore.get('step',0)
        if step:
            net.load_state_dict(restore['net'])
            opt.load_state_dict(restore['opt'])
            gen.set_state(restore['gen'])
        restore = {}
        def save():
            obj = dict(active=active,task=task,step=step,steps_total=steps_total)
            if step:
                obj.update(net=net.state_dict(),opt=opt.state_dict(),gen=gen.get_state())
            atomic(state,lambda f:torch.save(obj,f))
            dump(d/"resume.meta",dict(task=task,step=step))
        def status():
            return dict(lane=lane,seed=seed,round=r,arm=arm,step=step,task=task,
                        parameters=parameters,batch=batch,budget=budget,active=active,steps_total=steps_total,time=time.time())
        while step < budget:
            if not smoke:
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
            t = time.monotonic()
            values = []
            for j in range(block):
                advance(arm,step+j,budget,opt)
                x,ends=sample_for(arm,pool,gen,batch,step+j,budget)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not smoke):
                    loss = loss_for(arm,scores(net,x,restricted),x,ends if arm.endswith('_window') else None)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                values.append(torch.stack([loss.detach(),norm]))
            if not smoke:
                end.record()
                end.synchronize()
            secs = time.monotonic()-t if smoke else start.elapsed_time(end)/1000
            vals = torch.stack(values)
            if not torch.isfinite(vals).all().item():
                raise ValueError('nonfinite loss or gradients')
            step += block
            steps_total += block
            active += secs
            row = dict(**status(),loss=vals[:,0].mean().item(),tokens_s=block*2*batch*T/secs,
                       peak_gb=0 if smoke else torch.cuda.max_memory_allocated()/1e9)
            print(json.dumps(row),flush=True)
            dump(d/'live.json',row)
            if step%512==0 or step==budget or (root/'stop').exists():
                save()
            if (root/'stop').exists() and step<budget:
                save()
                dump(d/'done.json',row)
                return
        if probe:
            dump(d/'done.json',row)
            return
        base = d/f'r{r}_{arm}'
        opt.zero_grad(set_to_none=True)
        atomic(base.with_suffix('.pt'),lambda f:torch.save(net.state_dict(),f))
        dump(base.with_suffix('.trained'),status())
        if smoke or local:
            out=evaluate(net,restricted,pools,device,batch,base.with_suffix('.npz'))
            dump(base.with_suffix('.json'),dict(**status(),rates=out))
        task += 1
        step = 0
        save()
        del net,opt
        if ((smoke or local) and task>=len(ARMS)) or (root/'stop').exists():
            dump(d/'done.json',dict(task=task,active=active))
            return


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('lane',type=int)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    with nullcontext() if a.smoke else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        train(a.root,a.lane,a.smoke,a.probe)
