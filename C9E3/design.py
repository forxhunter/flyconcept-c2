"""Factor layout and training intervention permissions."""
import math
from torch.nn import functional as F
import torch
from methods import OTHERS
from model import objective

BASE=('free_shift','mask_shift','free_center','mask_center')
FACTOR=tuple(a+'_'+s for a in BASE for s in ('original','counter'))
SCREEN=FACTOR+tuple(k+'_shift_'+s for k in OTHERS for s in ('original','counter'))
ANCHORS=('free','tcn','gru')
INTERVENTIONS=('rank','top4','protect','prefix','window','curriculum','burst','cosine')
EXTRA=tuple(k+'_shift_'+s for k in ANCHORS for s in INTERVENTIONS)
ARMS=SCREEN+EXTRA
assert len(ARMS)==len(set(ARMS))==94
LR=.0002


def sample_for(arm,pool,gen,batch,step,budget):
    # All arms consume the same number of random draws, even curriculum and burst.
    x,ends=pool
    i=torch.randint(len(x),(batch,),generator=gen,device=x.device)
    p=torch.randint(4,(batch,1),generator=gen,device=x.device).clamp(max=2)*.05
    u=torch.rand((batch,x.size(-1)),generator=gen,device=x.device)
    variant=arm.split('_')[-1]
    if variant=='curriculum':
        p=(0.,.05,.10,.10)[min(step*4//budget,3)]
    if variant=='burst':
        u[::2]=u[::2,::8].clone().repeat_interleave(8,dim=-1)
    pairs=x[i,:2]
    if variant!='original':
        pairs[:batch//2,0]=x[i[:batch//2],2]
    return pairs^(u<p)[:,None,:],ends[i]


def loss_for(arm,z,x,end=None):
    variant=arm.split('_')[-1]
    assert (end is not None)==(variant=='window')
    if variant in ('original','counter','curriculum','burst','cosine'):
        return objective(z)
    keep,hit=z.amax(-1).unbind(1)
    if variant=='rank':
        return objective(z)+.5*F.softplus(1+keep-hit).mean()
    if variant=='protect':
        return (4*F.softplus(keep).mean()+2*F.softplus(-hit).mean())/3
    if variant=='top4':
        a,b=z.topk(4,dim=-1).values.mean(-1).unbind(1)
        return F.softplus(a).mean()+F.softplus(-b).mean()
    t=torch.arange(z.size(-1),device=z.device)
    if variant=='prefix':
        # Paired training input only. First half are cancellations sharing one prefix.
        n=len(z)//2
        diff=(x[:n,0]!=x[:n,1]).int().argmax(-1)
        premature=z[:n,1].masked_fill(t>=diff[:,None],-torch.inf).amax(-1)
        return objective(z)+.5*F.softplus(premature).mean()
    assert variant=='window'
    # Separate privileged control. Neither end nor a derived mask enters the network.
    delay=t-end[:,None]
    premature=z[:,1].masked_fill(delay>=0,-torch.inf).amax(-1)
    timely=z[:,1].masked_fill((delay<0)|(delay>=48),-torch.inf).amax(-1)
    return F.softplus(keep).mean()+F.softplus(-timely).mean()+.5*F.softplus(premature).mean()


def advance(arm,step,budget,opt):
    if arm.endswith('_cosine'):
        for group in opt.param_groups:
            group['lr']=LR*(.55+.45*math.cos(math.pi*step/max(budget-1,1)))
