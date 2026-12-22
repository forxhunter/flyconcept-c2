"""No model call. Inspect clean examples and split construction only."""
import hashlib,json
import numpy as np
from data import MODES,T
from diverse import *


def inspect(x,e):
    a,b,c=x.transpose(1,0,2)
    assert (a[::2]+a[1::2]==b[::2]+b[1::2]).all()
    assert (a!=b).any(1).all()
    assert (a[:,:24]==b[:,:24]).all() and (a[:,-24:]==b[:,-24:]).all()
    diff=b!=c
    i,j=np.nonzero(diff)
    assert diff.any(1).all() and ((j>=e[i]-5)&(j<=e[i])).all()
    assert (b[np.arange(len(b))[:,None],e[:,None]+np.arange(-5,1)]==STRONG).all()
    for block in np.array_split(x,max(1,len(x)//64)):
        z=np.zeros(block.shape[:2]+(T-23,),dtype=np.uint32)
        for t in range(24):
            z<<=1
            z|=block[:,:,t:t+T-23]
        assert ((z&15)==15).sum(-1).tolist()==[[2,2,1]]*len(block)
        z.sort(axis=-1)
        assert np.array_equal(z[:,0],z[:,1])


def check():
    assert len(TESTS)==30 and len(HELD)==6 and not set(HELD)&set(FAMILIES)
    for a in SPLIT:
        for b in SPLIT:
            if a!=b:assert not set(GRIDS[a])&set(GRIDS[b])
    rows=[]
    allseq=set()
    allprefix=set()
    summary={}
    for split,n in [('train',TRAIN_N),('dev',DEV_N),('test',TEST_N)]:
        families=TESTS if split=='test' else FAMILIES
        modes=('center','shift') if split=='train' else MODES
        ids=set()
        prefixes=set()
        for f in families:
            specs=[spec(f,split,i) for i in range(n)]
            assert all(assignment(s[4],s[5])==split for s in specs)
            bgs=[s[-1] for s in specs]
            assert all(bgs.count(b)==n//8 for b in BACKGROUNDS)
            for mode in modes:
                pairs=[render(s,mode) for s in specs]
                x=np.stack([a for a,_ in pairs]).reshape(-1,3,T)
                e=np.asarray([b for _,b in pairs]).reshape(-1)
                inspect(x,e)
                streams=np.packbits(x.reshape(-1,T),axis=-1)
                keys={hashlib.sha256(row).digest() for row in streams}
                assert len(keys)==len(streams) and not ids&keys,(f,split,mode,len(keys),len(ids&keys))
                ids.update(keys)
                for triple,end in zip(x,e):
                    for row in triple:
                        prefixes.add(hashlib.sha256(row[:end+1]).digest())
                rows.append(dict(split=split,family=f,mode=mode,layouts=n,
                    held=f in HELD,unique=len(keys),density=float(x[:,1].mean()),
                    grids=len(set((s[4],s[5]) for s in specs)),ends=len(set(e)),per_background=n//8))
        assert len(prefixes)==len(ids),(split,len(prefixes),len(ids))
        assert not allseq&ids and not allprefix&prefixes
        allseq.update(ids)
        allprefix.update(prefixes)
        summary[split]=dict(families=len(families),unique=len(ids),prefixes=len(prefixes),overlap=0)
    print(json.dumps(dict(summary=summary,rows=rows),indent=2))

if __name__=='__main__':check()
