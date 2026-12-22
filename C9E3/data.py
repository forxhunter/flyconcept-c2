"""Paired diagnostic for the first change of slow state. No C9D test data."""
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

T = 2048
TRAIN = ('1000', '10010', '100000', '10010000')
TEST = ('100010', '1000010', '10000100')
MODES = ('center', 'early', 'late', 'mixed')
P = (0., .05, .15)


def layouts(train, size=256):
    rng = np.random.default_rng(35171 if train else 71412)
    result = []
    for i in range(size):
        if train:
            q, w = [(56,'1000'),(65,'10010'),(68,'1000'),(69,'100000'),
                    (72,'10010000'),(58,'100000')][i % 6]
        else:
            q, w = [(60, TEST[0]),(63, TEST[1]),(66, TEST[0]),(70, TEST[2])][i % 4]
        k = int(rng.choice([6,8]))
        weak = str(rng.choice(['001100','011000','010110','011010'] if train
                              else ['001110','010011']))
        phase = int(rng.integers(len(w)))
        # Each pair of sections has the same underlying phase.
        assert (12*q) % len(w) == 0
        bg = np.fromiter(map(int, w), dtype=np.uint8)[(np.arange(T)+phase)%len(w)]
        offset = 96 + int(rng.integers(64))
        delta = int(rng.choice([*range(-12,0),*range(1,13)])) if train else int(rng.integers(16,23))
        yield bg, offset, q, k, weak, delta


def render(spec, mode):
    bg, offset, q, k, weak, delta = spec
    shifts = dict(center=[0]*6, shift=[delta]*6, early=[-delta]*6,
                  late=[delta]*6, mixed=[delta,-delta]*3)[mode]
    rows, ends = [], []
    for section in (0,1):
        strong = offset+(12*section+k)*q
        ends.append(strong+2*q+5)
        for dense in (section, 1-section):  # keep, change
            x = bg.copy()
            x[:2] = 1
            for i in range(24):
                start = offset+i*q
                if i%2:
                    if i//12 != dense:
                        continue
                    start += shifts[(i%12)//2]
                code = '011110' if start in (strong, strong+2*q) else weak
                x[start:start+6] = list(map(int, code))
            rows.append(x)
    return np.stack(rows).reshape(2,2,T), ends


def audit():
    for train in (True,False):
        for spec in layouts(train):
            ref = None
            for mode in (('center','shift') if train else MODES):
                x, end = render(spec, mode)
                assert np.array_equal(x[:,0].sum(0), x[:,1].sum(0))
                assert ref is None or end == ref
                ref = end
                for a,b in x:
                    assert not np.array_equal(a,b)
                    assert np.array_equal(a[:24], b[:24]) and np.array_equal(a[-24:], b[-24:])
                    def hist(z):
                        s = z.tobytes()
                        return Counter(s[i:i+24] for i in range(T-23))
                    assert hist(a) == hist(b)
                    for z in (a,b):
                        s = z.tobytes()
                        assert s[64:].count(bytes([1]*4)) == 2
    print('PASS paired margins, matched ends and 24-bit histograms')


def triplet(spec, mode):
    base, ends = render(spec,mode)
    cancel = base[:,1].copy()
    weak = np.array(list(spec[4]),dtype=np.uint8)
    for j,e in enumerate(ends):
        assert cancel[j,e-5:e+1].tobytes()==bytes([0,1,1,1,1,0])
        cancel[j,e-5:e+1] = weak
        delta = np.flatnonzero(cancel[j] != base[j,1])
        assert len(delta) and delta[0]>=e-5 and delta[-1]<=e
    return np.concatenate((base,cancel[:,None]),axis=1),ends


def bank(train, mode, device, size=256):
    x, end = zip(*(triplet(s, mode) for s in layouts(train, size)))
    return (torch.as_tensor(np.stack(x).reshape(-1,3,T),device=device),
            torch.as_tensor(np.array(end).reshape(-1),device=device))


def sample(pool, gen, batch, p=None, counter=False):
    x, ends = pool
    d = x.device
    i = torch.randint(len(x),(batch,),generator=gen,device=d)
    if p is None:
        p = torch.randint(4,(batch,1),generator=gen,device=d).clamp(max=2)*.05
    noise = torch.rand((batch,T),generator=gen,device=d) < p
    pairs = x[i,:2]
    if counter:
        assert batch%2==0
        pairs[:batch//2,0] = x[i[:batch//2],2]
    return pairs ^ noise[:,None,:], ends[i]


def candidates(x):
    # x ends at t, as does each window. A first hit at t-d must be complete.
    bits = F.pad(x,(5,0)).unfold(-1,6,1)
    h = ((bits[...,0]+bits[...,5]+4-bits[...,1:5].sum(-1)) <= 1)
    h[..., :5] = False
    prefix = F.pad(h.int().cumsum(-1,dtype=torch.int32),(145,0))
    return h & (prefix[...,97:-48] > prefix[...,:-145])


if __name__ == '__main__':
    audit()
