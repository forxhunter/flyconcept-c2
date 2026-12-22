"""Negative tests for role leakage, family exclusion, training-only labels and final seal."""
import tempfile,json
from pathlib import Path
from unittest.mock import patch
import torch
import freeze_eval as fe
from diverse import *
from design import *

def rejects(fn):
    try:fn()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('guard failed')

for f in HELD:
    for s in ('train','dev'):rejects(lambda:spec(f,s,0))
assert set(FAMILIES).isdisjoint(HELD)
pools=training('cpu',4,0)
def draw(a):
    return sample_for(a,pools['shift'],torch.Generator().manual_seed(5678),32,1,8)
x,e=draw('free_shift_counter')
z=torch.randn(32,2,T,requires_grad=True)
for a in ARMS:
    if not a.endswith('window'):rejects(lambda:loss_for(a,z,x,e))
    else:rejects(lambda:loss_for(a,z,x))
    if a in EXTRA and not a.endswith(('curriculum','burst')):
        y,t=draw(a)
        assert torch.equal(x,y) and torch.equal(t,e)
a,t=draw('free_shift_original')
assert torch.equal(a[:,1],x[:,1]) and torch.equal(a[16:],x[16:]) and torch.equal(t,e)
for f in TESTS:
    if f in HELD:continue
    for m in MODES:
        trip,e=make(f,'dev',m,4)
        for three,end in zip(trip,e):
            assert (three[1,:end-5]==three[2,:end-5]).all()
print('PASS family holdout, oracle rejection, identical training inputs for loss controls, shared prefix')
with tempfile.TemporaryDirectory() as tmp, patch.object(fe,'ARMS',('free_shift_counter',)),patch.object(fe,'digest',wraps=fe.digest) as h:
    p=Path(tmp)
    rejects(lambda:fe.seal(p))
    for i in range(8):
        d=p/str(i)
        d.mkdir()
        (d/'resume.meta').write_text('{"task":1}')
        (d/'done.json').touch()
        (d/'r0_free_shift_counter.pt').write_bytes(b'fixture')
        (d/'r0_free_shift_counter.trained').write_text(json.dumps(dict(seed=41200+i,arm='free_shift_counter',batch=32,step=4096,budget=4096)))
    c=dict(target_seconds=172800,minimum_sampled_busy_s=172799,lanes=[dict(task=1,active=172800)]*8)
    (p/'COMPLETE.json').write_text(json.dumps(c))
    rejects(lambda:fe.seal(p))
    c['minimum_sampled_busy_s']=172800
    (p/'COMPLETE.json').write_text(json.dumps(c))
    with patch.object(fe,'__file__',str(p/'freeze_eval.py')):
        (p/'SHA256SUMS').write_text('fixture')
        fe.seal(p)
        fe.seal(p)
        (d/'r0_free_shift_counter.pt').write_bytes(b'changed')
        rejects(lambda:fe.seal(p))
print('PASS absent and premature evaluation blocked, frozen checkpoint mutation rejected')
