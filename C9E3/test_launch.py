"""Fast simulated supervisor test. No real GPUs or workers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import launch as m

assert m.TARGET == 172800 and len(m.ARMS)==94
def check(util,probe):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        now = [1000.]
        table = {f'gpu{i}':dict(util=util if i==7 else 100) for i in range(8)}
        class Job:
            def __init__(self,cmd,**kwargs):
                self.d = root/cmd[4]
                self.d.mkdir()
                m.dump(self.d/'live.json',dict(time=1001,active=m.TARGET,task=94))
            def poll(self):
                if (root/'stop').exists() or (probe and now[0]>=1010):
                    m.dump(self.d/'done.json',{})
                    return 0
                return None
            def terminate(self): pass
            def wait(self,timeout): pass
        def sleep(sec):
            now[0]+=sec
            assert now[0] < 1040
        if not probe:
            m.dump(root/'util.json',[m.TARGET-5]*8)
        with patch.object(m,'sample',return_value=table),patch.object(m.time,'time',lambda:now[0]), \
             patch.object(m.time,'sleep',sleep),patch.object(m.subprocess,'Popen',Job):
            m.supervise(root,probe)
        assert (root/'COMPLETE.json').exists()

check(95,True)
check(100,False)
try:
    check(50,True)
except RuntimeError as e:
    assert 'below 90%' in str(e)
else:
    raise AssertionError('idle lane did not stop the probe')
print('PASS mocked supervisor, low-utilization rejection, completion')
