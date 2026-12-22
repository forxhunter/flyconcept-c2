"""Exercise production-size *indexing* and frozen result verification with synthetic fixtures only."""
import json,tempfile,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import report as r
from freeze_eval import digest
from design import ARMS
from diverse import FAMILIES,HELD,NOISE
from data import MODES

def check():
    # Two symbolic strata and one fixture per panel, no model and no test generation.
    with tempfile.TemporaryDirectory() as tmp,patch.object(r,'FAMILIES',FAMILIES[:1]),patch.object(r,'HELD',HELD[:1]),patch.object(r,'TESTS',FAMILIES[:1]+HELD[:1]),patch.object(r,'TEST_N',1):
        d=Path(tmp)
        m=dict(eligible=True,quick=True,wrong=False,miss=False,early=False,late=False,
            paired=True,timed=True,cancel_wrong=False,before_diff=False,partial=False,
            cf_timed=True,joint=True,peak_in_window=True)
        data={f'{f}_{mode}_{p}':m for f in r.TESTS for mode in MODES for p in NOISE}
        v=dict(**m,first=500,end=500,peak=500,keep_first=-1,cancel_first=-1,diff=497)
        np.savez(d/'fixture.npz',**{k:np.full(len(data)*2,a) for k,a in v.items()})
        sha=digest(d/'fixture.npz')
        weights={}
        for lane in range(8):
            (d/str(lane)).mkdir()
            for arm in ARMS:
                name=f'{lane}/r0_{arm}'
                base=d/name
                base.with_suffix('.npz').hardlink_to(d/'fixture.npz')
                base.with_suffix('.pt').touch()
                weights[name]=digest(base.with_suffix('.pt'))
                meta=dict(arm=arm,seed=41200+lane,step=4096,budget=4096,batch=32,parameters=1,
                          rates=data,weight_sha=weights[name],trace_sha=sha)
                base.with_suffix('.json').write_text(json.dumps(meta))
        (d/'SEAL.json').write_text(json.dumps(dict(rounds=1,weights=weights)))
        (d/'EVALUATED.json').write_text(json.dumps(dict(seal=digest(d/'SEAL.json'))))
        r.report(d)
        assert json.loads((d/'summary.json').read_text())[0]['primary']['by_seed']==[0]*8
        print('PASS mock 752-checkpoint summary and paired primary contrast')
if __name__=='__main__':check()
