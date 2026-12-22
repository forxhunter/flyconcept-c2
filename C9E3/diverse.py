"""Split on latent timing before rendering. Neither family nor boundaries enter the model."""
from functools import lru_cache
import numpy as np
import torch
from data import T,MODES
from backgrounds import FAMILIES as BACKGROUNDS,synth,flips,NOISE

BLOCKS=('interrupt','recency','cadence','identity','order','novelty')
TESTS=tuple(b+str(j) for b in BLOCKS for j in range(1,6))
HELD=TESTS[4::5]
FAMILIES=tuple(f for f in TESTS if f not in HELD)
TRAIN_N,DEV_N,TEST_N=512,32,64
CODES=np.array([list(s) for s in ('001100','011000','010110','011010','001110','010011','011100','001011')],dtype=np.uint8)
STRONG=np.array([0,1,1,1,1,0],dtype=np.uint8)
SPLIT={'train':938142,'dev':331499,'test':650713}

def assignment(stride,gap):
    bucket=(stride+7*gap)%10
    return 'dev' if bucket==8 else 'test' if bucket==9 else 'train'

GRIDS={s:tuple((w,g) for w in range(54,65) for g in range(110,145)
               if assignment(w,g)==s) for s in SPLIT}

def histories(group,j,r):
    """Return ordered lists of (slot, code index) for change and keep."""
    a,b,c,d=map(int,r.choice(len(CODES),4,replace=False))
    if group==0:
        # Sparse, no history veto. Only an intervening event invalidates the pair.
        loc=[[0,1],[7,8],[0,4,8],[0,1,7,8],[1,3,5,7]][j]
        u=list(zip(loc,r.integers(8,size=len(loc))))
        return u,u.copy()
    if group==1:
        # Keep has more evidence in the last four bins.
        loc=[[0,1,2,3,4],[0,1,2,3,8],[0,1,3,4,6],[0,2,3,4,7],[1,2,3,4,5]][j]
        codes=r.integers(8,size=5)
        return list(zip(loc,codes)),list(zip([8-v for v in loc[::-1]],codes))
    if group==2:
        # Unbroken six-pulse run vs equal-count disrupted cadence.
        start=int(r.integers(4))
        clean=list(range(start,start+6))
        disrupted=[[0,1,2,4,5,6],[0,1,4,5,6,7],[0,1,2,3,4,8],
                   [0,2,3,5,6,7],[0,2,3,5,6,8]][j]
        codes=r.integers(8,size=6)
        return list(zip(clean,codes)),list(zip(disrupted,codes))
    if group==3:
        # First key must recur at the end, with differently structured distractors.
        loc=sorted(r.choice(9,7,replace=False))
        body=[[b,b,b,b,b],[b,c,b,c,b],[b,b,c,c,d],[b,c,d,c,b],[d,c,c,d,b]][j]
        return list(zip(loc,[a]+body+[a])),list(zip(loc,[a]+body+[b]))
    if group==4:
        # Test exact replay against position-specific permutations, same histogram.
        loc=sorted(r.choice(9,8,replace=False))
        p=[a,b,c,d]
        perm=[[1,0,2,3],[0,1,3,2],[1,2,3,0],[3,2,1,0],[2,3,0,1]][j]
        return list(zip(loc,p+p)),list(zip(loc,p+[p[k] for k in perm]))
    # Nine events: terminal code must have occurred earlier, not necessarily first.
    body=[[a,b]*4,[a,a,b,b]*2,[a,b,c]*2+[a,b],[a,b,b,b,b,b,b,b],[a,b,c,c,c,b,b,a]][j]
    hit=[b,b,c,a,b][j]
    return list(enumerate(body+[hit])),list(enumerate(body+[d]))


def spec(family,split,i,round_id=0):
    assert split=='train' or round_id==0
    assert split=='test' or family in FAMILIES
    f=TESTS.index(family)
    group,j=divmod(f,5)
    r=np.random.default_rng([SPLIT[split],f,i,round_id])
    w,gap=GRIDS[split][r.integers(len(GRIDS[split]))]
    span=int(r.integers(866,929))
    offset=int(r.integers(76,151))
    first=int(r.integers(642,696))
    assert offset+span+first+gap+5+48<T
    bg=BACKGROUNDS[(i+f)%len(BACKGROUNDS)]
    source=synth(bg,split=='train',int(r.integers(2**31)),round_id)[0][2:span+2]
    seq=source[(np.arange(T)-offset)%span].copy()
    seq[:2]=1
    hist=histories(group,j,r)
    shift=int(r.integers(1,13) if split=='train' else r.integers(16,23))
    jitter=r.choice([-1,1],10)
    for branch in hist:
        positions=[p for p,_ in branch]
        if len(set(jitter[positions]))==1:
            jitter[positions[-1]]*=-1
    # Guarantee mixed shifts in both branches, even for different subsets.
    if any(len(set(jitter[[p for p,_ in branch]]))<2 for branch in hist):
        while True:
            jitter=r.choice([-1,1],10)
            if all(len(set(jitter[[p for p,_ in branch]]))==2 for branch in hist):break
    # A weak code at both reference slots in the panel without strong events.
    filler=r.integers(8,size=4)
    return seq,offset,span,first,w,gap,hist,shift,jitter,filler,group,bg


def render(s,mode):
    seq,offset,span,a,w,g,hist,shift,jitter,filler,group,_=s
    delta={'center':0,'shift':jitter*shift,'early':-shift,'late':shift,'mixed':jitter*shift}[mode]
    dt=np.broadcast_to(delta,(10,))
    x=np.tile(seq,(2,3,1))
    ends=[]
    for section in (0,1):
        end=offset+section*span+a+g+5
        ends.append(end)
        for side in (0,1):
            t=offset+side*span+a
            x[section,:2,t:t+6]=STRONG if side==section else CODES[filler[0]]
            x[section,:2,t+g:t+g+6]=STRONG if side==section else CODES[filler[1]]
            for branch in (0,1):
                # Active panel gets its true history, inactive panel gets the opposite.
                choice=(1-branch)^(side!=section)
                for slot,code in hist[choice]:
                    p=t-(9-slot)*w+int(dt[slot])
                    x[section,branch,p:p+6]=CODES[code]
                if group==0 and choice==1:
                    p=t+g//2+int(dt[9])
                    x[section,branch,p:p+6]=CODES[filler[2]]
        x[section,2]=x[section,1]
        x[section,2,end-5:end+1]=CODES[filler[3]]
    return x,ends


def make(family,split,mode,count,round_id=0):
    pairs=[render(spec(family,split,i,round_id),mode) for i in range(count)]
    return np.stack([p[0] for p in pairs]).reshape(-1,3,T),np.asarray([p[1] for p in pairs]).reshape(-1)


def training(device,count,round_id):
    result={}
    for mode in ('center','shift'):
        groups=[make(f,'train',mode,count,round_id) for f in FAMILIES]
        result[mode]=tuple(torch.as_tensor(np.concatenate(arr),device=device) for arr in zip(*groups))
    return result


def evaluation(device,split,count):
    assert split in ('dev','test')
    return {f+'_'+mode:tuple(torch.as_tensor(a,device=device) for a in make(f,split,mode,count))
            for f in (TESTS if split=='test' else FAMILIES) for mode in MODES}
