"""24 additional causal encoders. Every output at t uses at most bit t."""
import torch
from torch import nn
import torch.nn.functional as F

MORE=('linear','factor','rbf','elman','reservoir','cnn','wave','depthwise',
      'inception','haar','ema','run','transition','period','lagmatch','cusum',
      'variance','maxpool','weighted','linattn','prototype','blockgru','patch','hybrid')
assert len(MORE)==24


def delay(x,n):
    return F.pad(x,(0,0,n,0))[:,:x.size(1)]


class Encoder(nn.Module):
    def __init__(self,kind,small=False):
        super().__init__()
        self.kind=kind
        w=self.w=32 if small else 128
        self.length=128
        self.windows=(4,8,16,32,64,128,256,512)
        self.pre=nn.Linear(16,w)
        extra=w
        if kind=='linear':
            del self.pre
            self.fc=nn.Linear(self.length,1)
            return
        if kind=='factor':
            del self.pre
            self.fc=nn.Linear(self.length,1)
            self.v=nn.Parameter(torch.randn(self.length,16)*.01)
            return
        if kind=='rbf':
            del self.pre
            self.centers=nn.Parameter(torch.randn(w,32)*.3)
            self.fc=nn.Linear(w,1)
            return
        if kind in ('elman','reservoir'):
            self.core=nn.RNN(w,w,batch_first=True)
            if kind=='reservoir':
                self.core.requires_grad_(False)
                self.pre.requires_grad_(False)
        elif kind in ('cnn','wave','depthwise','inception'):
            ds={'cnn':[1]*6,'wave':[1,2,4,8,16,32,64,128],
                'depthwise':[1,3,9,27,81],'inception':[1,8,32,64]}[kind]
            self.conv=nn.ModuleList()
            for d in ds:
                self.conv.append(nn.Conv1d(w,2*w if kind=='wave' else w,5,
                    dilation=d,groups=w if kind=='depthwise' else 1))
            if kind=='depthwise':
                self.mix=nn.ModuleList(nn.Linear(w,w) for _ in ds)
            if kind=='inception':extra=w*len(ds)
        elif kind in ('haar','ema','run','transition','period','lagmatch','cusum'):
            extra={'haar':8,'ema':8,'run':4,'transition':4,'period':15,
                   'lagmatch':97,'cusum':4}[kind]
            if kind=='ema':
                t=torch.arange(256).flip(0).float()
                a=torch.exp(-t[None]/torch.tensor(self.windows)[:,None])
                self.register_buffer('kernel',(a/a.sum(1,keepdim=True))[:,None,:])
        elif kind=='weighted':
            self.gate=nn.Linear(w,1)
        elif kind=='linattn':
            self.qkv=nn.Linear(w,3*w)
        elif kind=='prototype':
            self.assign=nn.Linear(w,16)
            extra=16
        elif kind in ('blockgru','patch'):
            self.token=nn.Linear(16,w)
            if kind=='patch':
                self.block=nn.MultiheadAttention(w,4,batch_first=True)
                self.register_buffer('mask',torch.ones(128,128,dtype=torch.bool).triu(1))
                self.position=nn.Parameter(torch.randn(1,128,w)*.02)
            else:self.block=nn.GRU(w,w,batch_first=True)
        elif kind=='hybrid':
            self.local=nn.Conv1d(w,w,7)
            self.core=nn.GRU(w,w,batch_first=True)
        else:assert kind in ('variance','maxpool')
        self.head=nn.Sequential(nn.Linear(w+extra,2*w),nn.GELU(),nn.Linear(2*w,1))

    def forward(self,x):
        k=self.kind
        bits=x.float()*2-1
        if k in ('linear','factor','rbf'):
            n=32 if k=='rbf' else self.length
            u=F.pad(bits,(n-1,0)).unfold(1,n,1)
            if k=='rbf':
                d=(u.square().sum(-1,keepdim=True)+self.centers.square().sum(-1)-2*F.linear(u,self.centers))
                return self.fc(torch.exp(-d/32)).squeeze(-1).float()
            y=self.fc(u).squeeze(-1).float()
            if k=='factor':
                y=y+.5*((u@self.v).float().square()-u.square()@self.v.square()).sum(-1)
            return y
        h=F.gelu(self.pre(F.pad(bits,(15,0)).unfold(1,16,1)))
        b=bits[:,:,None]
        t=torch.arange(1,x.size(1)+1,device=x.device)[None,:,None]
        if k in ('elman','reservoir','hybrid'):
            u=F.gelu(self.local(F.pad(h.transpose(1,2),(6,0))).transpose(1,2)) if k=='hybrid' else h
            with torch.autocast('cuda',enabled=False):
                y=self.core(u.float())[0]
        elif k in ('cnn','wave','depthwise','inception'):
            u=h
            outputs=[]
            for i,layer in enumerate(self.conv):
                v=layer(F.pad(u.transpose(1,2),(4*layer.dilation[0],0))).transpose(1,2)
                if k=='wave':
                    a,g=v.chunk(2,-1)
                    v=a.tanh()*g.sigmoid()
                else:v=F.gelu(v)
                if k=='depthwise':v=self.mix[i](v)
                if k=='inception':outputs.append(v)
                else:u=u+v
            y=torch.cat(outputs,-1) if k=='inception' else u
        elif k=='haar':
            s=b.cumsum(1)
            y=torch.cat([(s-2*delay(s,n)+delay(s,n*2))/n for n in self.windows],-1)
        elif k=='ema':
            y=F.conv1d(F.pad(bits[:,None],(255,0)),self.kernel).transpose(1,2)
        elif k=='run':
            a=t-t.masked_fill(b>0,0).cummax(1).values
            c=t-t.masked_fill(b<0,0).cummax(1).values
            y=torch.cat((a,c,a.cummax(1).values,c.cummax(1).values),-1).float().log1p()
        elif k=='transition':
            # Smoothed two-state transition estimates and empirical frequencies.
            u=x.long()+2*F.pad(x[:,:-1].long(),(1,0))
            counts=(u[...,None]==torch.arange(4,device=x.device)).float().cumsum(1)+1
            y=counts/counts.view(*u.shape,2,2).sum(-1).repeat_interleave(2,-1)
        elif k=='period':
            lag=F.pad(bits,(16,0)).unfold(1,17,1)[:,:,:15]
            y=(lag*b).cumsum(1)/t
        elif k=='lagmatch':
            lag=F.pad(bits,(144,0)).unfold(1,145,1)[:,:,:97]
            s=(lag*b).cumsum(1)
            y=(s-delay(s,6))/6
        elif k=='cusum':
            a=b*torch.tensor([1.,-1.,1.,-1.],device=x.device)-torch.tensor([.1,.1,.5,.5],device=x.device)
            s=a.cumsum(1)
            y=(s-s.cummin(1).values.clamp_max(0)).log1p()
        elif k=='variance':
            y=h.float().square().cumsum(1)/t-(h.float().cumsum(1)/t).square()
        elif k=='maxpool':
            y=h.float().cummax(1).values
        elif k=='weighted':
            a=self.gate(h).float().sigmoid()
            y=(a*h).cumsum(1)/a.cumsum(1).clamp_min(1e-5)
        elif k=='linattn':
            q,key,v=self.qkv(h).float().chunk(3,-1)
            def split(u):return u.reshape(*x.shape,-1,4)
            q,key,v=split(q).sigmoid(),split(key).sigmoid(),split(v)
            accum=(key.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(1)
            num=(q.unsqueeze(-1)*accum).sum(-2)
            denom=(q*key.cumsum(1)).sum(-1,keepdim=True)
            y=(num/denom.clamp_min(1e-5)).flatten(2)
        elif k=='prototype':
            p=self.assign(h).float().softmax(-1)
            y=p.cumsum(1)/t
        elif k in ('patch','blockgru'):
            # Only COMPLETED previous patches are visible at each position.
            u=self.token(bits.reshape(x.size(0),-1,16))
            if k=='patch':
                u=u+self.position[:,:u.size(1)].to(u.dtype)
                u=self.block(u,u,u,need_weights=False,attn_mask=self.mask[:u.size(1),:u.size(1)],is_causal=True)[0]
            else:
                with torch.autocast('cuda',enabled=False):u=self.block(u.float())[0]
            y=delay(u,1).repeat_interleave(16,1)
        else:raise RuntimeError(k)
        return self.head(torch.cat([h,y.to(h.dtype)],-1)).squeeze(-1).float()
