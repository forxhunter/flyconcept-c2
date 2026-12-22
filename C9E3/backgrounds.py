"""Eight balanced, procedurally distinct backgrounds. Original C9E used only for regression."""
import numpy as np
import torch
from data import T,MODES,bank

FAMILIES=('cycle','sparse','cluster','ramp','switch','chirp','reset','mosaic')
TESTS=('legacy',)+FAMILIES
SHIFTS=('early','late','mixed')
NOISE=('0.00','0.05','0.15','burst05')


def synth(family,train,index,round_id=0):
    f=FAMILIES.index(family)
    rng=np.random.default_rng([827361,int(train),f,index,round_id])
    n=int(rng.choice((10,12) if train else (8,14)))
    k=int(rng.choice(range(2,n-2,2)))
    offset=int(rng.integers(64,145))
    gaps=rng.choice([56,58,61,62,64,65] if train else [55,57,59,60,63,66],n)
    if f==0: gaps[:]=gaps[0]
    slots=np.r_[0,np.cumsum(gaps)[:-1]]
    span=int(gaps.sum())
    assert offset+2*span+24<=T
    t=np.arange(span)
    p=rng.uniform(.06,.24)
    u=rng.random(span)
    if family=='cycle':
        period=int(rng.choice((4,6,8) if train else (5,7,9)))
        raw=(t+rng.integers(period))%period==0
    elif family=='sparse':
        raw=u<rng.uniform(.025,.10)
    elif family=='cluster':
        width=int(rng.integers(12,38))
        raw=u<np.where((t+rng.integers(width))%(3*width)<width,.52,.018)
    elif family=='ramp':
        density=np.linspace(.01,rng.uniform(.32,.53),span)
        raw=u<(density if index%2 else density[::-1])
    elif family=='switch':
        a,b=sorted(rng.choice(np.arange(45,span-45),2,replace=False))
        raw=u<np.where(((t>=a)&(t<b))^(index%2==1),.43,.035)
    elif family=='chirp':
        freq=np.linspace(1/rng.uniform(13,21),1/rng.uniform(3,5),span)
        phase=np.cumsum(freq if index%2 else freq[::-1])+rng.random()
        raw=np.diff(np.floor(phase),prepend=0)>0
    elif family=='reset':
        phase=rng.integers(0,7,size=n)
        raw=((t+np.repeat(phase,gaps))%7==0) ^ (u<p/5)
    else:
        width=int(rng.integers(10,51))
        raw=u<np.repeat(rng.choice([.01,.08,.21,.47],span//width+1),width)[:span]
    # Background never contains adjacent ones. Repeat the same background in both sections.
    bg=(raw&~np.roll(raw,1)).astype(np.uint8)
    seq=bg[(np.arange(T)-offset)%span]
    seq[:2]=1
    weak=rng.choice(['001100','011000','010110','011010'] if train else ['001110','010011'],n)
    pulses=np.array([list(s) for s in weak],dtype=np.uint8)
    magnitude=rng.integers(1,13,n) if train else rng.integers(16,23,n)
    shifts=magnitude*rng.choice([-1,1],n)
    enabled=rng.random(n)>=rng.choice([0.,.15,.3])
    enabled[k+1]=True
    enabled[k-1]=True  # both signs must occur in every mixed layout
    return seq,slots,offset,span,k,pulses,enabled,magnitude,shifts


def render_new(spec,mode):
    seq,slots,offset,span,k,weak,enabled,mag,shifts=spec
    n=len(slots)
    delta={'center':np.zeros(n,dtype=int),'shift':shifts,'early':-mag,
           'late':mag,'mixed':np.where(np.arange(n)%4==1,mag,-mag)}[mode]
    starts=slots+offset+delta*(np.arange(n)%2)
    strong=np.array([0,1,1,1,1,0],dtype=np.uint8)
    x=np.tile(seq,(2,3,1))
    ends=[]
    for section in (0,1):
        e=int(starts[k+2]+section*span+5)
        ends.append(e)
        for side in (0,1):
            for i,t in enumerate(starts+side*span):
                if i%2:
                    if enabled[i]:
                        x[section,int(side!=section),t:t+6]=weak[i]
                else:
                    code=strong if side==section and i in (k,k+2) else weak[i]
                    x[section,:2,t:t+6]=code
        x[section,2]=x[section,1]
        x[section,2,e-5:e+1]=weak[k+2]
    return x,ends


def make(family,train,mode,count,round_id=0):
    xs=np.empty((count,2,3,T),dtype=np.uint8)
    ends=np.empty((count,2),dtype=np.int64)
    for i in range(count):
        xs[i],ends[i]=render_new(synth(family,train,i,round_id),mode)
    return xs.reshape(-1,3,T),ends.reshape(-1)


def training(device,count,round_id):
    result={}
    for mode in ('center','shift'):
        groups=[make(f,True,mode,count,round_id) for f in FAMILIES]
        result[mode]=tuple(torch.as_tensor(np.concatenate(arr),device=device) for arr in zip(*groups))
    return result


def testing(device,count,legacy):
    pools={}
    for f in TESTS:
        for mode in MODES:
            pools[f+'_'+mode]=bank(False,mode,device,legacy) if f=='legacy' else tuple(
                torch.as_tensor(a,device=device) for a in make(f,False,mode,count))
    return pools


def flips(x,gen,condition):
    if condition=='burst05':
        # Eight-bit blocks, random phase, marginal flip probability 5%.
        bits=torch.rand((len(x),T//8+1),generator=gen,device=x.device)<.05
        shift=torch.randint(8,(len(x),1),generator=gen,device=x.device)
        return bits.gather(1,(torch.arange(T,device=x.device)[None]+shift)//8)
    return torch.rand((len(x),T),generator=gen,device=x.device)<float(condition)
