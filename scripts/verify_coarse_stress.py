import argparse,csv
from pathlib import Path
import numpy as np
from poisson_2d_independent import read_json,digest,algorithm_hashes,save_json

def audit(root):
    root=Path(root);m=read_json(root/'coarse_stress_manifest.json')
    for field in ['input_sha256','support_sha256']:
        for p,h in m[field].items():assert digest(p)==h,p
    assert digest('scripts/coarse_stress.py')==m['source_sha256']
    assert algorithm_hashes()==m['algorithm_sha256']
    assert m['processed_parent_ids']==[0,1,2,3] and m['validation_or_test_contexts']==0
    for p,h in m['output_sha256'].items():assert digest(root/p)==h
    def rows(label):
        with (root/f'coarse_stress_{label}.csv').open(newline='') as f:return list(csv.DictReader(f))
    fits,sources,refs,summary=rows('fits'),rows('sources'),rows('references'),rows('summary')
    assert len(fits)==16200 and len(sources)==12 and len(refs)==60 and len(summary)==810
    assert all(r['parent'].startswith('development_') for r in fits)
    successful=[r for r in fits if r['status']=='ok']
    for r in fits:
        h,b,w=[int(r[k]) for k in ['fit_count','bytes_cap_per_fit','products_cap_per_fit']]
        assert float(r['setup_bytes'])+h*float(r['online_bytes'])<=h*b
        assert float(r['setup_products'])+h*float(r['local_products'])<=h*w
        if r['status']=='ok':assert float(r['flux'])<1e-10
    for r in refs:assert float(r['full_interface_pooled_error'])<1e-9
    for r in summary:
        selected=[x for x in fits if x['multiplier']==r['multiplier'] and x['cap']==r['cap'] and x['method']==r['method'] and x['status']=='ok']
        parents=sorted({x['parent'] for x in selected})
        assert len(parents)==int(r['parents'])
        if parents:
            for key in ['physical_error','source_error']:
                expected=np.mean([np.median([float(x[key]) for x in selected if x['parent']==p]) for p in parents])
                assert abs(expected-float(r[key]))<1e-9*max(1,abs(expected))
    for parent in {r['parent'] for r in sources}:
        group=sorted([r for r in sources if r['parent']==parent],key=lambda r:int(r['multiplier']))
        norms=[float(r['source_norm']) for r in group]
        assert max(norms)-min(norms)<1e-9
        energies=[float(r['omitted_energy_fraction']) for r in group]
        assert energies[0]<energies[1]<energies[2]
    report=dict(status='passed',verifier_sha256=digest(__file__),independent_development_parents=4,paired_variants=12,
                successful_fits=len(successful),max_flux=max(float(r['flux']) for r in successful),
                restricted_reference_max_error=max(float(r['full_interface_pooled_error']) for r in refs),
                validation_test_contexts=0)
    save_json(root/'coarse_stress_verification.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',default='runs/coarse_stress');print(audit(p.parse_args().output_dir))
