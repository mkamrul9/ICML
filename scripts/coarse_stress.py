"""Paired development-only omitted-frequency stress; no policy tuning."""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import time
import numpy as np
import coarse_budget_gate as gate
from poisson_2d import fine_reference, sample_reference, read_modulation, make_sensors, pooled_fit, local_system
from poisson_2d_independent import context, execute, metrics, startup, task_summary, save_rows, save_json, digest, algorithm_hashes


def amplify(source,multiplier):
    result = source.copy()
    result[:,96:] *= multiplier
    result *= (np.linalg.norm(source,axis=1)/np.linalg.norm(result,axis=1))[:,None]
    return result


def stress_context(case,modes,protocol,multiplier):
    if case['split'] != 'development':
        raise ValueError('Only development cases may enter stress preparation.')
    ctx = context(case,modes,protocol)
    original = ctx['problem']
    sources = amplify(original.truth_sources,multiplier)
    truth = sample_reference(original.grid,*fine_reference(case,np.array(case['conductivity']),np.array(modes),sources,
                             read_modulation(case),np.array(case['source_x_modes'])))
    ctx['problem'] = replace(original,truth_sources=sources,truth=truth)
    ctx['fits'] = []
    for seed in case['seeds']:
        sensors = make_sensors(original.grid,case,truth,seed)
        coefficients,pooled = pooled_fit(original.response,original.grid,sensors,case['ridge'])
        systems = [local_system(r,s,case['ridge']) for r,s in zip(original.regions,sensors,strict=True)]
        ctx['fits'].append((seed,pooled,systems))
        ctx['pooled_coefficients'][seed] = coefficients
    ctx.pop('fixed_evaluation_cache',None)
    return ctx


def run(output):
    timer = time.perf_counter()
    config = gate.read_json('configs/coarse_stress.json')
    protocol,tasks,policy,prior,selection = [gate.read_json(config[k]) for k in ('protocol','tasks','policy','previous_policy','selection')]
    cases = [c for c in tasks['cases'] if c['split']=='development']
    if [c['task_id'] for c in cases] != protocol['split_ids']['development']:
        raise ValueError('Development cohort mismatch.')
    before = algorithm_hashes()
    support = {p:digest(p) for p in (*gate.SUPPORT,'scripts/coarse_budget_gate.py')}
    rows,source_rows,references = [],[],[]
    chosen = policy['registry'][policy['coarse_candidate']]
    for case in cases:
        for multiplier in config['omitted_amplitude_multipliers']:
            ctx = stress_context(case,tasks['modes'],protocol,multiplier)
            name = f"{case['name']}_omitted_x{multiplier}"
            source = ctx['problem'].truth_sources
            source_rows.append(dict(task=name,parent=case['name'],multiplier=multiplier,
                                    omitted_energy_fraction=float(np.sum(source[:,96:]**2)/np.sum(source**2)),
                                    source_norm=float(np.linalg.norm(source))))
            for fit in ctx['fits']:
                ref = gate.restricted_reference(gate.coarse_context(ctx,tasks['modes'],chosen),fit,chosen)
                references.append(dict(ref,task=name))
            for cap in gate.caps(protocol):
                key = gate.cap_key(cap)
                decision,old = gate.decide(policy,cap),gate.previous.decide(prior,cap)
                for method in ('gated',*config['comparators']):
                    spec = None
                    if method in ('gated','previous_gate'):
                        d,catalog = (decision,policy) if method=='gated' else (old,prior)
                        spec = catalog['registry'][d.candidate] if d.candidate else None
                    elif method=='fixed_coarse':
                        spec = chosen
                    else:
                        choice = selection['selections'][key][method]
                        spec = selection['registry'][choice['candidate']] if choice else None
                    for fit in ctx['fits']:
                        value = None
                        if method in ('gated','previous_gate'):
                            use = gate.coarse_context(ctx,tasks['modes'],spec) if spec and d.branch=='coarse' else ctx
                            value = (gate.run_gate if method=='gated' else gate.previous.run_gate)(catalog,d,cap,use,fit)
                        elif method=='fixed_coarse':
                            initial,online = gate.base.quote_cost(policy['quotes'][chosen['id']])
                            h,b,w = cap
                            if (initial+gate.times(online,h)).fits(gate.Cost(h*b,h*w)):
                                use = gate.coarse_context(ctx,tasks['modes'],chosen)
                                c,t,paid = gate.coarse_solve(chosen,use,fit[2])
                                value = dict(**metrics(ctx,fit[1],c,t),setup_bytes=initial.bytes,setup_products=initial.products,
                                             online_bytes=paid.bytes,local_products=paid.products)
                        elif spec:
                            value = execute(spec,ctx,protocol,cap,fit)
                        row = dict(task=name,parent=case['name'],multiplier=multiplier,seed=fit[0],cap=key,method=method,
                                   candidate=spec['id'] if spec else None,status='ok' if value else 'no_certified_policy',
                                   **gate.cap_record(cap),**{k:None for k in gate.METRICS},setup_bytes=0,setup_products=0,online_bytes=0,local_products=0)
                        if value:
                            row.update({k:value[k] for k in (*gate.METRICS,'setup_bytes','setup_products','online_bytes','local_products')})
                            h,b,w=cap
                            assert row['setup_bytes']+h*row['online_bytes'] <= h*b
                            assert row['setup_products']+h*row['local_products'] <= h*w
                            assert row['flux'] < 1e-10
                        elif method in ('gated','previous_gate'):
                            row['setup_bytes'] = d.gate.bytes
                        rows.append(row)
            print('Completed '+name,flush=True)
    assert before == algorithm_hashes() and all(digest(p)==sha for p,sha in support.items())
    summaries = task_summary(rows)
    aggregate = []
    for multiplier in config['omitted_amplitude_multipliers']:
        for cap in gate.caps(protocol):
            for method in ('gated',*config['comparators']):
                subset = [r for r in summaries if r['cap']==gate.cap_key(cap) and r['method']==method and r['task'].endswith(f'_omitted_x{multiplier}')]
                valid = [r for r in subset if r['status']=='ok']
                aggregate.append(dict(multiplier=multiplier,cap=gate.cap_key(cap),method=method,parents=len(valid),
                                      physical_error=float(np.mean([r['physical_error'] for r in valid])) if valid else None,
                                      source_error=float(np.mean([r['source_error'] for r in valid])) if valid else None,
                                      total_bytes=float(np.mean([r['total_bytes'] for r in valid])) if valid else None,
                                      total_products=float(np.mean([r['total_products'] for r in valid])) if valid else None))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    hashes={}
    for label,data in [('fits',rows),('tasks',summaries),('summary',aggregate),('sources',source_rows),('references',references)]:
        path=output/f'coarse_stress_{label}.csv';save_rows(path,data);hashes[path.name]=digest(path)
    save_json(output/'coarse_stress_manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              worktree_status=subprocess.check_output(['git','status','--porcelain'],text=True),
              processed_parent_ids=[c['task_id'] for c in cases],validation_or_test_contexts=0,source_sha256=digest(__file__),
              algorithm_sha256=before,support_sha256=support,input_sha256={p:digest(p) for p in ['configs/coarse_stress.json',*config.values()] if isinstance(p,str) and Path(p).is_file()},
              output_sha256=hashes,elapsed_seconds=time.perf_counter()-timer,numpy=np.__version__))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',default='runs/coarse_stress')
    run(parser.parse_args().output_dir)
