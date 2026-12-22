from data import T, candidates
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,3*width,bias=False))
        self.out = nn.Linear(width,width,bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),
                                nn.GELU(approximate='tanh'),nn.Linear(4*width,width))

    def forward(self, x, c, s):
        b,t,w = x.shape
        q,k,v = self.qkv(x).view(b,t,3,w//64,64).permute(2,0,3,1,4).unbind()
        def rotate(z):
            a,b = z.chunk(2,-1)
            return torch.cat((a*c-b*s,b*c+a*s),-1)
        y = F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        x = x + self.out(y.transpose(1,2).reshape_as(x))
        return x + self.ff(x)


class Writer(nn.Module):
    def __init__(self, width=512, depth=8):
        super().__init__()
        self.enc = nn.Linear(16,width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        angles = torch.outer(torch.arange(T), 10000.**(-torch.arange(32)/32))
        self.register_buffer('c',angles.cos(),persistent=False)
        self.register_buffer('s',angles.sin(),persistent=False)

    def forward(self,x):
        h = self.enc(F.pad(x.float()*2-1,(15,0)).unfold(-1,16,1))
        c,s = self.c[:x.size(-1)].to(h.dtype),self.s[:x.size(-1)].to(h.dtype)
        for layer in self.blocks:
            h = layer(h,c,s)
        return self.head(h).squeeze(-1).float().view_as(x)


def scores(net,x,restricted):
    z = net(x.flatten(0,1)).view_as(x)
    return z.masked_fill(~candidates(x),-30.) if restricted else z


def objective(z):
    m = z.amax(-1)
    return F.softplus(m[:,0]).mean()+F.softplus(-m[:,1]).mean()


def metrics(z,x,end):
    fired = z > 0
    wrong,hit = fired.any(-1).unbind(1)
    quick = x[:,0,:2].bool().all(1)
    first = fired[:,1].int().argmax(-1)
    timely = hit & (first>=end) & (first<end+48)
    possible = candidates(x[:,1]).any(-1)
    return dict(eligible=quick & possible,quick=quick,wrong=wrong,miss=~hit,
                early=hit & (first<end),late=hit & (first>=end+48),
                paired=quick & ~wrong & hit, timed=quick & ~wrong & timely,
                first=torch.where(hit,first,-1),end=end)


def triplet_metrics(z, x, end):
    # Evaluate both pairs from a single forward pass, sharing the positive branch.
    original = metrics(z[:,:2], x[:,:2], end)
    first = original['first']
    fired = z>0
    cancel_wrong = fired[:,2].any(-1)
    diff = (x[:,1]!=x[:,2]).int().argmax(-1)
    before = (first>=0) & (first<diff)
    partial = (first>=diff) & (first<end)
    valid = (first>=end) & (first<end+48)
    cf = original['quick'] & ~cancel_wrong & valid
    peak = z[:,1].argmax(-1)
    return dict(**original, cancel_wrong=cancel_wrong, before_diff=before,
                partial=partial, cf_timed=cf, joint=cf & ~original['wrong'],
                peak_in_window=(peak>=end)&(peak<end+48),
                keep_first=torch.where(original['wrong'],fired[:,0].int().argmax(-1),-1),
                cancel_first=torch.where(cancel_wrong,fired[:,2].int().argmax(-1),-1),
                diff=diff, peak=peak)
