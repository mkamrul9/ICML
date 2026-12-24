"""Maximum-site paid check; previous pooled check preserved as a control."""
from coarse_adequacy import solve_checked as solve_pooled
import argparse,csv,time,subprocess
from pathlib import Path
import numpy as np
import coarse_budget_gate as gate
from coarse_stress import stress_context
from poisson_2d import make_sensors
from poisson_2d_independent import metrics,startup,task_summary,save_rows,save_json,digest,algorithm_hashes


def residual_check(regions,sensors,sources,trace,sigmas,indices):
    """Only local sensor residuals/noise scales; no reference field or stress label."""
    total,count,products=0.,0,0
    site_scores=[]
    for region,sensor,c,sigma in zip(regions,sensors,sources,sigmas,strict=True):
        if sigma<=0:raise ValueError('Check requires known positive noise scales.')
        residual=region.source_field[sensor.y,sensor.x][:,indices]@c[indices]+region.trace_field[sensor.y,sensor.x]@trace-sensor.values
        squared=float(np.sum((residual/sigma)**2))
        site_scores.append(float(np.sqrt(squared/len(residual))))
        total+=squared;count+=len(residual)
        products+=len(residual)*(len(indices)+len(trace)+3)
    # Two 8-byte commands and two 16-byte (sum of squares, count) replies.
    return max(site_scores),gate.Cost(48,products),site_scores,float(np.sqrt(total/count))


def solve_checked(ctx,fit,sensors,cap,specs,threshold):
    h,b,w=cap
    first=specs[0]
    initial=ctx['public_repair'].setup+gate.Cost(16,0)
    check_bound=gate.Cost(48,sum(len(s.values)*(96+ctx['q']+3) for s in sensors))
    first_price=gate.fit_quote(ctx['q'],96,12)
    available=gate.Cost((h*b-initial.bytes)//h,(h*w-initial.products)//h)
    if not (first_price+check_bound).fits(available):return None,None
    use=gate.coarse_context(ctx,range(1,13),first)
    c,t,spent=gate.coarse_solve(first,use,fit[2])
    score,paid,site_scores,pooled_score=residual_check(ctx['problem'].regions,sensors,c,t,ctx['case']['noise_std'],use['coarse_indices'])
    spent+=paid;selected=96;reason='adequate'
    if score>threshold:
        reason='needs_expansion_unaffordable'
        for spec in reversed(specs[1:]):
            price=gate.fit_quote(ctx['q'],spec['source_count'],12)+gate.Cost(16,0)
            if (spent+price).fits(available):
                wider=gate.coarse_context(ctx,range(1,13),spec)
                c,t,extra=gate.coarse_solve(spec,wider,fit[2]);spent+=extra+gate.Cost(16,0)
                selected=spec['source_count'];reason='expanded';break
    assert spent.fits(available)
    return (c,t,initial,spent),dict(score=score,site_left=site_scores[0],site_right=site_scores[1],pooled_score=pooled_score,selected=selected,reason=reason,check_bytes=paid.bytes,check_products=paid.products)


def run(output):
    timer=time.perf_counter();config=gate.read_json('configs/site_adequacy.json');stress=gate.read_json('configs/coarse_stress.json')
    protocol,tasks,policy,selection=[gate.read_json(stress[k]) for k in ['protocol','tasks','policy','selection']]
    cases=[c for c in tasks['cases'] if c['split']=='development']
    assert [c['task_id'] for c in cases]==[0,1,2,3]
    specs=[gate.coarse_spec(c,12,range(16),range(1,13)) for c in config['source_cutoffs']]
    methods=['checked','pooled_check','previous_gate','fixed96','fixed144','fixed192','adaptive','fixed_overall','classical','joint','retained','incremental']
    hashes=algorithm_hashes();support={p:digest(p) for p in ['scripts/coarse_adequacy.py','scripts/coarse_stress.py','scripts/coarse_budget_gate.py',*gate.SUPPORT]}
    rows,decisions=[],[]
    for case in cases:
        for multiplier in stress['omitted_amplitude_multipliers']:
            ctx=stress_context(case,tasks['modes'],protocol,multiplier);name=f"{case['name']}_omitted_x{multiplier}"
            sensor_sets={f[0]:make_sensors(ctx['problem'].grid,case,ctx['problem'].truth,f[0]) for f in ctx['fits']}
            for cap in gate.caps(protocol):
                h,b,w=cap;key=gate.cap_key(cap)
                for fit in ctx['fits']:
                    for method in methods:
                        value=None;initial=gate.Cost(0,0);paid=gate.Cost(0,0);identity=method
                        if method in ('checked','pooled_check'):
                            result,decision=(solve_checked if method=='checked' else solve_pooled)(ctx,fit,sensor_sets[fit[0]],cap,specs,config['standardized_residual_threshold'])
                            initial=gate.Cost(16,0)
                            if result:
                                c,t,initial,paid=result;value=metrics(ctx,fit[1],c,t)
                                if method=='checked':decisions.append(dict(task=name,parent=case['name'],multiplier=multiplier,seed=fit[0],cap=key,**decision))
                        elif method.startswith('fixed') and method[5:].isdigit():
                            spec=specs[[96,144,192].index(int(method[5:]))];use=gate.coarse_context(ctx,tasks['modes'],spec)
                            initial=startup(gate.classical_spec(spec),use);quote=gate.fit_quote(ctx['q'],spec['source_count'],12)
                            if (initial+gate.times(quote,h)).fits(gate.Cost(h*b,h*w)):
                                c,t,paid=gate.coarse_solve(spec,use,fit[2]);value=metrics(ctx,fit[1],c,t)
                            else:initial=gate.Cost(0,0)
                        elif method=='previous_gate':
                            d=gate.decide(policy,cap);spec=policy['registry'][d.candidate] if d.candidate else None
                            use=gate.coarse_context(ctx,tasks['modes'],spec) if d.branch=='coarse' else ctx
                            old=gate.run_gate(policy,d,cap,use,fit);initial=d.gate
                            if old:
                                value={k:old[k] for k in gate.METRICS};initial=gate.Cost(old['setup_bytes'],old['setup_products']);paid=gate.Cost(old['online_bytes'],old['local_products'])
                        else:
                            choice=selection['selections'][key][method]
                            if choice:
                                old=gate.execute(selection['registry'][choice['candidate']],ctx,protocol,cap,fit)
                                value={k:old[k] for k in gate.METRICS};initial=gate.Cost(old['setup_bytes'],old['setup_products']);paid=gate.Cost(old['online_bytes'],old['local_products'])
                        assert (initial+gate.times(paid,h)).fits(gate.Cost(h*b,h*w))
                        if value:assert value['flux']<1e-10
                        rows.append(dict(task=name,parent=case['name'],multiplier=multiplier,seed=fit[0],cap=key,method=method,candidate=identity,
                                         status='ok' if value else 'no_certified_policy',**gate.cap_record(cap),**(value or {k:None for k in gate.METRICS}),
                                         setup_bytes=initial.bytes,setup_products=initial.products,online_bytes=paid.bytes,local_products=paid.products))
            print('Completed '+name,flush=True)
    assert hashes==algorithm_hashes() and all(digest(p)==sha for p,sha in support.items())
    summary=[];tasks_summary=task_summary(rows)
    for mult in [1,4,16]:
        for cap in gate.caps(protocol):
            for method in methods:
                group=[r for r in tasks_summary if r['task'].endswith(f'_omitted_x{mult}') and r['cap']==gate.cap_key(cap) and r['method']==method and r['status']=='ok']
                summary.append(dict(multiplier=mult,cap=gate.cap_key(cap),method=method,parents=len(group),physical_error=float(np.mean([r['physical_error'] for r in group])) if group else None,
                                    total_bytes=float(np.mean([r['total_bytes'] for r in group])) if group else None,total_products=float(np.mean([r['total_products'] for r in group])) if group else None))
    out=Path(output);out.mkdir(parents=True,exist_ok=True);outputs={}
    for label,data in [('fits',rows),('tasks',tasks_summary),('summary',summary),('decisions',decisions)]:
        p=out/f'site_adequacy_{label}.csv';save_rows(p,data);outputs[p.name]=digest(p)
    inputs=['configs/site_adequacy.json','configs/coarse_stress.json',*[stress[k] for k in ['protocol','tasks','policy','selection']]]
    save_json(out/'site_adequacy_manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=digest(__file__),
              processed_parent_ids=[0,1,2,3],validation_test_contexts=0,algorithm_sha256=hashes,support_sha256=support,
              input_sha256={p:digest(p) for p in inputs},output_sha256=outputs,elapsed_seconds=time.perf_counter()-timer))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',default='runs/site_adequacy');run(p.parse_args().output_dir)
