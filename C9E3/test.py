from pathlib import Path
import tempfile
import torch
import numpy as np
from data import audit,candidates,bank,sample,layouts,triplet,render,MODES
from model import Writer,metrics,triplet_metrics
from worker import train,ARMS
from report import report


def check_counter():
    for train in (True,False):
        for spec in layouts(train,8192 if train else 256):
            for mode in (('center','shift') if train else MODES):
                x,e=triplet(spec,mode)
                ref,ends=render(spec,mode)
                assert np.array_equal(x[:,:2],ref) and e==ends
                for row,end in zip(x,e):
                    weak=bytes(map(int,spec[4]))
                    assert np.array_equal(row[1,:end-5],row[2,:end-5])
                    assert np.array_equal(row[1,end+1:],row[2,end+1:])
                    assert row[2,end-5:end+1].tobytes()==weak
                    assert row[2,64:].tobytes().count(bytes([1]*4))==1
    pool=bank(True,'shift','cpu',64)
    a,b=(torch.Generator().manual_seed(130) for _ in range(2))
    orig,e=sample(pool,a,32)
    cf,ec=sample(pool,b,32,counter=True)
    assert torch.equal(e,ec) and torch.equal(a.get_state(),b.get_state())
    assert torch.equal(orig[16:],cf[16:]) and torch.equal(orig[:,1],cf[:,1])
    diff=(cf[:16,0]!=cf[:16,1])
    assert diff.any(1).all()
    i,j=diff.nonzero(as_tuple=True)
    assert ((j>=e[i]-5)&(j<=e[i])).all()
    x,e=bank(False,'mixed','cpu',8)
    idx=torch.arange(len(x))
    z=torch.full_like(x,-1,dtype=torch.float32)
    z[idx,1,e]=1
    m=triplet_metrics(z,x,e)
    assert m['joint'].all()
    z[:,2,1900]=1
    m=triplet_metrics(z,x,e)
    assert m['timed'].all() and not m['joint'].any()
    z[idx,1,e-1]=1
    assert triplet_metrics(z,x,e)['partial'].all()
    z[:,1:,40]=1
    assert triplet_metrics(z,x,e)['before_diff'].all()
    print('PASS all counterfactual layouts, paired noise and timing metrics')


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    audit()
    check_counter()
    x = torch.randint(2,(15,1024),dtype=torch.uint8)
    y = candidates(x)
    code = torch.tensor([0,1,1,1,1,0])
    for a,b in zip(x,y):
        h = torch.where((a.unfold(0,6,1)!=code).sum(1)<=1)[0].tolist()
        assert torch.where(b)[0].tolist() == [j+5 for j in h if any(48<=j-k<=144 for k in h)]
    net = Writer(64,1).eval()
    alt = x.clone()
    alt[:,200:] ^= 1
    with torch.no_grad():
        assert torch.equal(net(x)[:,:200],net(alt)[:,:200])
    pair,end = bank(False,'mixed','cpu',8)
    pair=pair[:,:2]
    assert candidates(pair).gather(-1,end[:,None,None].expand(-1,2,1)).all()
    z = torch.full_like(pair,-1,dtype=torch.float32)
    z[:,1].scatter_(1,end[:,None],1)
    assert metrics(z,pair,end)['timed'].all()
    z[:,1,42] = 1
    assert metrics(z,pair,end)['early'].all() and not metrics(z,pair,end)['timed'].any()
    z[:,0,42] = 1
    assert not metrics(z,pair,end)['paired'].any()
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as t, patch("worker.os.fsync"):
        root = Path(t)
        full = root/'full'
        (root/'stop').touch()
        train(root,0,smoke=True)
        (root/'stop').unlink()
        (root/'0/done.json').unlink()
        train(root,0,smoke=True)
        train(full,0,smoke=True)
        for arm in ARMS:
            name = f'0/r0_{arm}.pt'
            a,b = (torch.load(r/name,weights_only=True) for r in (root,full))
            assert all(torch.equal(a[k],b[k]) for k in a)
        report(root,1)
    print('PASS CPU causality, mask, timing, matched resume and report')


if __name__=='__main__':
    main()
