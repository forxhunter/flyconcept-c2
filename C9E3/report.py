"""Recompute timing from event indices. Summarize complete matched rounds only."""
import csv,json,sys
from pathlib import Path
import numpy as np
from worker import ARMS, BASE, FACTOR, dump
from diverse import FAMILIES,TESTS,NOISE,HELD,TEST_N
from design import ANCHORS,INTERVENTIONS,SCREEN
from data import P, MODES,T

def verify(z,key,rates,masked):
    def field(k):
        return z[k]
    e,f,k,c,h,v=map(field,('end','first','keep_first','cancel_first','diff','peak'))
    for a in (f,k,c):
        assert ((a>=-1)&(a<T)).all()
    assert ((h>=e-5)&(h<=e)).all()
    # Shared input before h forces identical first crossing until h.
    ifirst=(f>=0)&(f<h)
    assert ((f==c)|(~ifirst&((c<0)|(c>=h)))).all()
    quick=field('quick')
    timely=(f>=e)&(f<e+48)
    check=dict(wrong=k>=0,miss=f<0,early=(f>=0)&(f<e),late=f>=e+48,
               paired=quick&(k<0)&(f>=0),timed=quick&(k<0)&timely,
               before_diff=ifirst,partial=(f>=h)&(f<e),cancel_wrong=c>=0,
               cf_timed=quick&(c<0)&timely,joint=quick&(k<0)&(c<0)&timely,
               peak_in_window=(v>=e)&(v<e+48))
    assert set(rates)==set(check)|{'eligible','quick'}
    for name,a in check.items():
        assert np.array_equal(field(name),a), (key,name)
    for name,rate in rates.items():
        assert field(name).mean()==rate
    if masked:
        assert not (quick & (f>=0) & ~field('eligible')).any()
    return np.stack((e,h,quick,field('eligible')))


def effects(x):
    # Fixed order is free vs mask, shifted vs centered, counter vs original.
    out={}
    for key,sign in {
        'counter_vs_original':[1 if a.endswith('_counter') else -1 for a in FACTOR],
        'free_vs_mask':[1 if a.startswith('free') else -1 for a in FACTOR],
        'shift_vs_center':[1 if '_shift_' in a else -1 for a in FACTOR]
    }.items():
        out[key]=(x@np.array(sign)/4).tolist()
    for j,base in enumerate(BASE):
        out[base+'_counter_minus_original']=(x[:,2*j+1]-x[:,2*j]).tolist()
    return out


def report(root,n=8):
    rows,summary=[],[]
    if n==8:
        from freeze_eval import digest
        lock=json.loads((root/'SEAL.json').read_text())
    r=0
    while all((root/str(i)/f'r{r}_{a}.json').exists() for i in range(n) for a in ARMS):
        refs={}
        table={}
        specs=set()
        for i in range(n):
            for arm in ARMS:
                base=root/str(i)/f'r{r}_{arm}'
                rec=json.loads(base.with_suffix('.json').read_text())
                assert rec['seed']==41200+8*r+i and rec['arm']==arm
                assert rec['step']==rec['budget'] and base.with_suffix('.pt').is_file()
                if n==8:
                    assert lock['weights'][str(base.relative_to(root))]==rec['weight_sha']
                    assert digest(base.with_suffix('.npz'))==rec['trace_sha']
                specs.add((rec['batch'],rec['budget']))
                families=TESTS if n==8 else (FAMILIES[0],)
                with np.load(base.with_suffix('.npz')) as archive:
                    z={k:archive[k] for k in archive.files}
                pos=0
                for family in families:
                    count=(2*TEST_N) if n==8 else 2
                    for mode in MODES:
                        for p in NOISE:
                            key=f'{family}_{mode}_{p}'
                            rates=rec['rates'][key]
                            ref=verify({k:v[pos:pos+count] for k,v in z.items()},key,rates,arm.startswith('mask'))
                            assert np.array_equal(ref,refs.setdefault(key,ref))
                            assert ref.shape==(4,count)
                            rows.append(dict(round=r,steps=rec['budget'],seed=rec['seed'],parameters=rec['parameters'],
                                             arm=arm,family=family,mode=mode,noise=p,**rates))
                            pos+=count
                assert all(len(v)==pos for v in z.values())
                table[i,arm]=rec['rates']
        assert len(specs)==1
        if n==8:
            assert specs=={(32,4096*2**min(3,r))}
        strata={'trained_families':FAMILIES,'held_families':HELD} if n==8 else {'smoke':families}
        results={}
        for stratum,primary in strata.items():
            by_metric={}
            for name in ('joint','timed','cf_timed','before_diff','partial','wrong','cancel_wrong','miss','late'):
                columns={a:np.array([np.mean([table[i,a][f+'_'+m+'_0.05'][name] for f in primary for m in MODES[1:]])
                                   for i in range(n)]) for a in ARMS}
                x=np.array([columns[a] for a in SCREEN]).T
                diffs={a:(columns[a]-columns[a.split('_')[0]+'_shift_counter']).tolist() for a in ARMS[len(SCREEN):]}
                by_metric[name]=dict(mean={a:float(v.mean()) for a,v in columns.items()},paired=effects(x[:,:8]),
                     versus_transformer={a:(x[:,j]-x[:,1]).tolist() for j,a in enumerate(SCREEN) if j>=8 and j%2==1},
                     counter_effect={SCREEN[j].split('_')[0]:(x[:,j+1]-x[:,j]).tolist() for j in range(8,len(SCREEN),2)},
                     intervention_minus_counter=diffs)
            results[stratum]=by_metric
        record=dict(round=r,steps=rec['budget'],shifted_5pct=results)
        if n==8:
            paired=results['held_families']['joint']['intervention_minus_counter']['free_shift_prefix']
            delta=float(np.mean(paired))
            margin=2.3646242516*float(np.std(paired,ddof=1))/np.sqrt(8)
            record['primary']=dict(contrast='free_shift_prefix minus free_shift_counter',
                split='held_families',metric='joint',mean_difference=delta,by_seed=paired,
                seed_t_interval_95=[delta-margin,delta+margin])
        summary.append(record)
        r+=1
    if n==8:
        from freeze_eval import digest
        assert json.loads((root/'EVALUATED.json').read_text())['seal']==digest(root/'SEAL.json')
        seal=json.loads((root/'SEAL.json').read_text())
        assert seal['rounds']==r
    if not rows:
        raise RuntimeError('no complete matched round yet')
    with (root/'rates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    dump(root/'summary.json',summary)
    print('Complete matched rounds',r)

if __name__=='__main__':
    report(Path(sys.argv[1]))
