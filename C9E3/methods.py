"""All auxiliary methods use free proposals, shifted data and matched counterfactuals."""
import torch
from torch import nn
import torch.nn.functional as F
from model import Writer

from additional import MORE,Encoder
OTHERS=('local','lags','prefix','windows','tcn','gru','lstm')+MORE


class Alternative(nn.Module):
    def __init__(self,kind,small=False):
        super().__init__()
        self.kind=kind
        width=32 if small else 256
        self.lags=(0,48,56,64,72,96,112,128,144,192,256)
        self.windows=(8,32,64,128,256,512,1024)
        self.encoder=nn.Linear(16,width)
        mult=1
        if kind=='lags':
            self.encoder=nn.Linear(16*len(self.lags),width)
        if kind in ('gru','lstm'):
            self.core=(nn.GRU if kind=='gru' else nn.LSTM)(width,width,num_layers=2,batch_first=True)
        elif kind=='tcn':
            self.layers=nn.ModuleList(nn.Conv1d(width,width,3,dilation=2**i) for i in range(10))
            self.norms=nn.ModuleList(nn.LayerNorm(width) for _ in self.layers)
        elif kind=='prefix':
            mult=2
        elif kind=='windows':
            mult=1+len(self.windows)
        self.head=nn.Sequential(nn.LayerNorm(width*mult),nn.Linear(width*mult,width*2),
                                nn.GELU(),nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,1))

    def forward(self,x):
        seq=F.pad(x.float()*2-1,(15,0)).unfold(-1,16,1)
        if self.kind=='lags':
            seq=torch.cat([F.pad(seq,(0,0,t,0))[:,:x.shape[1]] for t in self.lags],-1)
        h=F.gelu(self.encoder(seq))
        if self.kind in ('gru','lstm'):
            with torch.autocast('cuda',enabled=False):
                h=self.core(h.float())[0]
        elif self.kind=='tcn':
            for layer,norm in zip(self.layers,self.norms):
                y=F.pad(norm(h).transpose(1,2),(2*layer.dilation[0],0))
                h=h+F.gelu(layer(y).transpose(1,2))
        elif self.kind in ('prefix','windows'):
            s=h.cumsum(1,dtype=torch.float32)
            t=torch.arange(1,h.shape[1]+1,device=x.device)[:,None]
            if self.kind=='prefix':
                extra=[(s/t).to(h.dtype)]
            else:
                extra=[((s-F.pad(s[:,:-k],(0,0,k,0)))/t.clamp_max(k)).to(h.dtype) for k in self.windows]
            h=torch.cat([h,*extra],-1)
        return self.head(h).squeeze(-1).float()


def build(arm,small=False):
    kind=arm.split('_')[0]
    if kind in ('free','mask'):
        return Writer(64,1) if small else Writer()
    assert kind in OTHERS
    return Encoder(kind,small) if kind in MORE else Alternative(kind,small)
