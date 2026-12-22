"""Simulate restarts, a fast lane, a lagging lane, a 24-hour partial run and 48-hour completion."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import launch as m
assert m.TARGET==172800
with TemporaryDirectory() as t:
    out=Path(t)
    clock=[1000.]
    m.dump(out/'util.json',[86400.]*8)
    class Fake:
        def __init__(self,cmd,**kwargs):
            self.i=int(cmd[4])
            self.d=out/cmd[4]
            self.d.mkdir(exist_ok=True)
        def poll(self):
            if (out/'stop').exists():
                assert clock[0]>=1040
                m.dump(self.d/'done.json',{})
                return 0
            active=m.TARGET if self.i!=7 or clock[0]>=1030 else m.TARGET-1
            n=93 if self.i==6 and clock[0]<1040 else 94
            m.dump(self.d/'live.json',dict(task=n,active=active,time=clock[0]))
            return None
        def terminate(self):pass
        def wait(self,timeout):pass
    def sleep(sec):
        clock[0]+=sec
        assert clock[0]<=1080
        if clock[0]==1010: raise InterruptedError
    with patch.object(m.time,'time',lambda:clock[0]),patch.object(m.time,'sleep',sleep),patch.object(
        m.subprocess,'Popen',Fake),patch.object(m,'sample',lambda:{str(i):dict(util=80 if i==3 else 100) for i in range(8)}):
        try:m.supervise(out,False)
        except InterruptedError:pass
        else:raise AssertionError
        assert not (out/'stop').exists() and not (out/'COMPLETE.json').exists()
        assert min(m.read(out/'util.json'))==86404
        m.dump(out/'util.json',[m.TARGET-12.]*8)
        m.supervise(out,False)
        assert m.read(out/'COMPLETE.json')['minimum_sampled_busy_s']>=m.TARGET
print('PASS restart, 24h rejection, slowest GPU, task 94, dual 48h requirement')
