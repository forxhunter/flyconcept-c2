"""Fast validation of every actual network on triplets, including causal prefix checks."""
import torch,sys,time
from torch.nn.attention import sdpa_kernel,SDPBackend
from contextlib import nullcontext
from worker import ARMS,training,evaluation,advance,sample_for,loss_for,scores,build,sample,objective,triplet_metrics
from diverse import FAMILIES,MODES,flips

def grid(gpu=False,lane=None):
    if lane is not None:
        assert gpu and 0<=lane<8
        torch.cuda.set_device(lane)
    device=torch.device('cuda' if gpu else 'cpu')
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(device) if gpu else 'CPU',torch.__version__)
    banks=training(device,16,0)
    tests=evaluation(device,'dev',2)
    for i,arm in enumerate(ARMS):
        if lane is not None and i%8!=lane:continue
        torch.manual_seed(41200)
        g=torch.Generator(device=device).manual_seed(141200)
        net=build(arm,small=not gpu).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=2e-4,fused=gpu)
        mask=arm.startswith('mask')
        batch=32 if lane is not None else 8 if gpu else 2
        if gpu:torch.cuda.reset_peak_memory_stats()
        advance(arm,1,4,opt)
        x,e=sample_for(arm,banks[arm.split('_')[1]],g,batch,1,4)
        with torch.autocast('cuda',enabled=gpu,dtype=torch.bfloat16):
            loss=loss_for(arm,scores(net,x,mask),x,e if arm.endswith('_window') else None)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        assert torch.isfinite(loss) and norm>0
        net.eval()
        with torch.no_grad(),torch.autocast('cuda',enabled=gpu,dtype=torch.bfloat16):
            xx,e=tests[FAMILIES[i%len(FAMILIES)]+'_'+MODES[i%4]]
            if lane is not None:
                xx,e=xx.repeat(8,1,1),e.repeat(8)
            xx=xx^flips(xx,g,'burst05')[:,None]
            z=scores(net,xx,mask)
            assert torch.isfinite(z).all()
            m=triplet_metrics(z,xx,e)
            prefix=torch.arange(xx.shape[-1],device=device)[None]<m['diff'][:,None]
            assert torch.equal(z[:,1][prefix],z[:,2][prefix]),arm
            changed=xx.clone()
            changed[...,1003:]^=1
            z2=scores(net,changed,mask)
            assert torch.equal(z[:,:,:1003],z2[:,:,:1003]),arm
        print('PASS',arm,sum(p.numel() for p in net.parameters()),round(loss.item(),5),
              round(torch.cuda.max_memory_allocated()/2**30,3) if gpu else '-',flush=True)
        del opt,net,loss
    print('PASS all 94 configurations' if lane is None else f'PASS lane {lane}')
if __name__=='__main__':
    gpu='--cuda' in sys.argv
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if gpu else nullcontext():
        grid(gpu,int(sys.argv[-1]) if "--lane" in sys.argv else None)
