"""Exclusive single node only. No distributed collectives or network services."""
import fcntl, json, os, signal, subprocess, sys, time, shutil, statistics
from pathlib import Path
import torch
from worker import TARGET, dump, ARMS

ROOT = Path(__file__).resolve().parent
LANES = range(8)


def read(path):
    return json.loads(path.read_text())


def sample():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,utilization.gpu,memory.used,power.draw',
        '--format=csv,noheader,nounits'],text=True,timeout=15).splitlines()
    table = {}
    for line in rows:
        uid,name,u,mem,w = map(str.strip,line.split(','))
        if 'H200' not in name:
            raise RuntimeError(name)
        table[uid] = dict(util=int(u),MiB=int(mem),watts=w)
    if len(table)!=8:
        raise RuntimeError('Need one exclusive node with exactly eight visible H200 GPUs')
    return table


def supervise(out,probe):
    if (out/'COMPLETE.json').exists():
        print('Already complete',out)
        return
    out.mkdir(parents=True,exist_ok=True)
    log = out/'gpu.jsonl'
    stop = out/'stop'
    table = sample()
    ids = sorted(table)
    workers = []
    recent = {uid:[] for uid in ids}
    last = time.time()
    start = last
    stopped = None
    # Count only intervals sampled within the same allocation. Totals follow logical
    # lanes across requeues; all eight UUIDs and allocations are logged separately.
    clock = out/'util.json'
    busy = read(clock) if clock.exists() else [0.]*8
    if stop.exists() and not all((out/str(i)/'done.json').exists() for i in LANES):
        stop.unlink()
    try:
        for lane in LANES:
            cmd = [sys.executable,'-u',str(ROOT/'worker.py'),str(out),str(lane)]
            with (out/f'lane{lane}.log').open('a') as f:
                workers.append(subprocess.Popen(cmd+(['--probe'] if probe else []),stdout=f,stderr=f))
        while True:
            codes = [w.poll() for w in workers]
            if any(c not in (None,0) for c in codes):
                raise RuntimeError(f'worker failures {codes}, see {out}/lane*.log')
            live = [out/str(i)/'live.json' for i in LANES]
            done = [(out/str(i)/'done.json').exists() for i in LANES]
            if any(c==0 and not b for c,b in zip(codes,done)):
                raise RuntimeError("unexpected worker exit")
            if all(c==0 for c in codes):
                if not all(done):
                    raise RuntimeError('exit without completion')
                break
            now = time.time()
            table = sample()
            if sorted(table)!=ids:
                raise RuntimeError('GPU identity changed during allocation')
            with log.open('a') as f:
                f.write(json.dumps(dict(time=now,gpu=table))+'\n')
            rows = [read(p) if p.exists() else {} for p in live]
            if not stop.exists() and any(not b and now-max(start,a.get('time',0))>600
                                         for a,b in zip(rows,done)):
                raise RuntimeError('stalled worker, inspect logs')
            if all(b or a.get('time',0)>=start for a,b in zip(rows,done)):
                if not any(done) and not stop.exists():
                    for uid in ids:
                        recent[uid].append(table[uid]['util'])
                    # Conservative lower envelope across GPUs, no interpolation across gaps.
                    if 0 < now-last <= 12:
                        delta = (now-last)*min(v['util'] for v in table.values())/100
                        busy = [b+delta for b in busy]
                        dump(clock,busy)
                if not probe and not stop.exists():
                    if all(b or (a['active']>=TARGET and a['task']>=len(ARMS)) for a,b in zip(rows,done)) and min(busy)>=TARGET:
                        stop.touch()
                        stopped = now
                    elif len(recent[ids[0]])>=60:
                        low = min(statistics.mean(v[-60:]) for v in recent.values())
                        if low < 90:
                            print('WARNING low 5-min GPU utilization',low,flush=True)
                if stopped and now-stopped>600:
                    raise RuntimeError('timeout saving last block')
            last = now
            time.sleep(2 if probe else 5)
        rows = [read(out/str(i)/'live.json') for i in LANES]
        if probe:
            if min(map(len,recent.values())) < 3:
                raise RuntimeError('insufficient simultaneous probe samples, repeat the probe')
            means = {u:statistics.mean(v) for u,v in recent.items()}
            if min(means.values()) < 90:
                raise RuntimeError(f'probe below 90% on at least one card {means}')
        else:
            if min(busy)<TARGET or any(a['active']<TARGET or a['task']<len(ARMS) for a in rows):
                raise RuntimeError('incomplete training budget')
            means = {}
        result = dict(util_probe=means,target_seconds=TARGET,minimum_sampled_busy_s=min(busy),busy_lower_estimate_s=busy,lanes=rows)
        dump(out/'COMPLETE.json',result)
        print(json.dumps(result),flush=True)
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in workers:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def preflight(trial):
    with (trial/"audit.json").open("wb") as out:
        subprocess.run([sys.executable,"audit.py"],stdout=out,check=True)
    if (trial/"audit.json").read_bytes()!=(ROOT/"audit.json").read_bytes():
        raise RuntimeError("split audit mismatch")
    jobs=[]
    try:
        for lane in LANES:
            with (trial/f"grid{lane}.log").open("w") as f:
                jobs.append(subprocess.Popen([sys.executable,"-u","check_grid.py","--cuda","--lane",str(lane)],
                                             stdout=f,stderr=f))
        for lane,job in enumerate(jobs):
            if job.wait(timeout=900):
                raise RuntimeError(f"preflight failed, inspect {trial}/grid{lane}.log")
        tested=[line.split()[1] for lane in LANES for line in
                (trial/f"grid{lane}.log").read_text().splitlines() if line.startswith("PASS ") and line.split()[1] in ARMS]
        assert sorted(tested)==sorted(ARMS)
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
                job.wait()


def main():
    os.chdir(ROOT)
    out = Path(os.environ['C9E3_OUT']).resolve()
    out.mkdir(parents=True,exist_ok=True)
    lock = (out/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=8:
        raise RuntimeError('Need 8 visible CUDA devices')
    if not all('H200' in torch.cuda.get_device_name(i) for i in LANES):
        raise RuntimeError('wrong GPU model')
    if shutil.disk_usage(out).free < 100*2**30:
        raise RuntimeError('need 100 GiB free')
    signature = dict(manifest=(ROOT/'SHA256SUMS').read_text(),torch=str(torch.__version__),
                     cuda=torch.version.cuda,python=sys.version)
    path = out/'identity.json'
    if path.exists() and read(path)!=signature:
        raise RuntimeError('resume identity mismatch')
    dump(path,signature)
    with (out/'jobs.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=time.time(),job=os.getenv('SLURM_JOB_ID'),gpus=sample()))+'\n')
    if not (out/'probe'/'COMPLETE.json').exists():
        import tempfile
        trial = Path(tempfile.mkdtemp(dir=out,prefix='probe_try_'))
        preflight(trial)
        supervise(trial,True)
        trial.rename(out/'probe')
    if sys.argv[1]=='run':
        supervise(out/'train',False)
        from freeze_eval import finish
        finish(out/'train')
        subprocess.run([sys.executable,'report.py',str(out/'train')],check=True)
        subprocess.run([sys.executable,"handoff.py"],check=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    main()
