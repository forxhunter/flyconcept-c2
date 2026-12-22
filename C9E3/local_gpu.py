"""Single GPU integration test. Separate temporary output, never touches production."""
import json,tempfile
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from worker import train,ARMS,build,evaluation,scores

def run(root):
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    print(torch.cuda.get_device_name(0),torch.__version__,flush=True)
    (root/'stop').touch()
    train(root,0,local=True)
    d=root/'0'
    ck=torch.load(d/'resume.pt',map_location='cpu',weights_only=True)
    assert ck['step']==4 and ck['task']==0
    del ck
    (root/'stop').unlink()
    (d/'done.json').unlink()
    train(root,0,local=True)
    x,e=evaluation('cuda','dev',4)['interrupt1_mixed']
    g=torch.Generator(device='cuda').manual_seed(451)
    x=x^(torch.rand((len(x),1,x.shape[-1]),generator=g,device='cuda')<.05)
    diff=(x[:,1]!=x[:,2]).int().argmax(-1)
    earlier=torch.arange(x.shape[-1],device='cuda')[None]<diff[:,None]
    for arm in ARMS:
        model=build(arm).cuda()
        model.load_state_dict(torch.load(d/f'r0_{arm}.pt',map_location='cpu',weights_only=True))
        model.eval()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            z=scores(model,x,arm.startswith('mask'))
            assert torch.equal(z[:,1][earlier],z[:,2][earlier])
        print('PASS GPU shared prefix',arm)
        del model
    print('PASS GPU resume, all 94 arms, peak GiB',torch.cuda.max_memory_allocated()/2**30)


if __name__=='__main__':
    from report import report
    with tempfile.TemporaryDirectory() as t, sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        from unittest.mock import patch
        with patch("worker.os.fsync"):
            run(Path(t))
        report(Path(t),1)
