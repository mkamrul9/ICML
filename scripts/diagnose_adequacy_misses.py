"""Development stress-only decomposition of pooled residual-check misses."""
import argparse,time,subprocess
from pathlib import Path
import numpy as np
import coarse_budget_gate as gate
from coarse_stress import stress_context
from coarse_adequacy import residual_check
from poisson_2d import Sensors,local_system,make_sensors
from poisson_2d_independent import metrics,save_rows,save_json,digest,algorithm_hashes


def site_scores(regions,sensors,source,trace,sigmas):
    result=[]
    for r,s,c,sigma in zip(regions,sensors,source,sigmas,strict=True):
        predicted=r.source_field[s.y,s.x]@c+r.trace_field[s.y,s.x]@trace
        result.append(float(np.sqrt(np.mean(((predicted-s.values)/sigma)**2))))
    return result


def partition(sensors,seed,fraction):
    train,test=[],[]
    rng=np.random.default_rng(seed)
    for s in sensors:
        chosen=rng.permutation(len(s.values));n=max(1,int(len(chosen)*fraction))
        for output,ids in [(test,chosen[:n]),(train,chosen[n:])]:
            output.append(Sensors(s.y[ids],s.x[ids],s.values[ids]))
    return train,test


def run(output):
    timer=time.perf_counter();cfg=gate.read_json('configs/adequacy_miss_diagnostic.json');sc=gate.read_json(cfg['stress_config'])
    protocol,tasks,policy=[gate.read_json(sc[k]) for k in ['protocol','tasks','policy']]
    cases=[c for c in tasks['cases'] if c['split']=='development'];assert [c['task_id'] for c in cases]==[0,1,2,3]
    spec=policy['registry'][policy['coarse_candidate']];rows=[]
    support={p:digest(p) for p in ['scripts/coarse_stress.py','scripts/coarse_adequacy.py','scripts/coarse_budget_gate.py',*gate.SUPPORT]};alg=algorithm_hashes()
    for case in cases:
        for mult in sc['omitted_amplitude_multipliers']:
            ctx=stress_context(case,tasks['modes'],protocol,mult);use=gate.coarse_context(ctx,tasks['modes'],spec)
            for fit in ctx['fits']:
                seed,pooled,systems=fit;regions=ctx['problem'].regions
                sensors=make_sensors(ctx['problem'].grid,case,ctx['problem'].truth,seed)
                c,t,_=gate.coarse_solve(spec,use,systems)
                score,_=residual_check(regions,sensors,c,t,case['noise_std'],use['coarse_indices'])
                site=site_scores(regions,sensors,c,t,case['noise_std'])
                train,held=partition(sensors,case['sensor_seed']+cfg['split_seed_offset'],cfg['holdout_fraction'])
                train_systems=[local_system(r,s,case['ridge']) for r,s in zip(regions,train,strict=True)]
                ct,tt,_=gate.coarse_solve(spec,use,train_systems)
                hold=site_scores(regions,held,ct,tt,case['noise_std'])
                clean=[]
                for side,s in enumerate(sensors):
                    gx=s.x if side==0 else ctx['problem'].grid.nx-s.x
                    clean.append(Sensors(s.y,s.x,ctx['problem'].truth[s.y,gx]))
                clean_systems=[local_system(r,s,case['ridge']) for r,s in zip(regions,clean,strict=True)]
                cc,tc,_=gate.coarse_solve(spec,use,clean_systems)
                clean_scores=site_scores(regions,clean,cc,tc,case['noise_std'])
                row=dict(parent=case['name'],multiplier=mult,seed=seed,score=score,flag=int(score>cfg['threshold']),
                         site_left=site[0],site_right=site[1],site_max=max(site),site_max_flag=int(max(site)>cfg['threshold']),
                         holdout_left=hold[0],holdout_right=hold[1],holdout_max=max(hold),holdout_flag=int(max(hold)>cfg['threshold']),
                         clean_left=clean_scores[0],clean_right=clean_scores[1],
                         physical_error=metrics(ctx,pooled,c,t)['physical_error'])
                for side,s in enumerate(sensors):
                    gx=s.x if side==0 else ctx['problem'].grid.nx-s.x
                    signal=float(np.sqrt(np.mean(ctx['problem'].truth[s.y,gx]**2)))
                    row[f'site{side}_readings']=len(s.values);row[f'site{side}_truth_rms']=signal
                    row[f'site{side}_noise_to_signal']=case['noise_std'][side]/signal
                # Wider solves are offline references, not inputs to any score.
                for width,cut in [(144,[12,12]),(192,[16,12])]:
                    wide=gate.coarse_spec(cut,12,range(16),range(1,13));wc=gate.coarse_context(ctx,tasks['modes'],wide)
                    cw,tw,_=gate.coarse_solve(wide,wc,systems)
                    row[f'error{width}']=metrics(ctx,pooled,cw,tw)['physical_error']
                rows.append(row)
            print(case['name']+f' stress {mult}',flush=True)
    assert alg==algorithm_hashes() and all(digest(p)==h for p,h in support.items())
    summary=[]
    for mult in [1,4,16]:
        group=[r for r in rows if r['multiplier']==mult]
        summary.append(dict(multiplier=mult,noisy_fits=len(group),pooled_flags=sum(r['flag'] for r in group),
                            max_site_flags=sum(r['site_max_flag'] for r in group),holdout_flags=sum(r['holdout_flag'] for r in group)))
    out=Path(output);out.mkdir(parents=True,exist_ok=True);hashes={}
    for label,data in [('fits',rows),('summary',summary)]:
        p=out/f'adequacy_miss_{label}.csv';save_rows(p,data);hashes[p.name]=digest(p)
    inputs=['configs/adequacy_miss_diagnostic.json',cfg['stress_config'],*[sc[k] for k in ['protocol','tasks','policy']]]
    save_json(out/'adequacy_miss_manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              source_sha256=digest(__file__),support_sha256=support,algorithm_sha256=alg,input_sha256={p:digest(p) for p in inputs},
              output_sha256=hashes,processed_parent_ids=[0,1,2,3],validation_test_contexts=0,elapsed_seconds=time.perf_counter()-timer))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',default='runs/adequacy_miss');run(p.parse_args().output_dir)
