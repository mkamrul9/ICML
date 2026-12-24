import argparse,csv
from pathlib import Path
from collections import Counter
import numpy as np
from poisson_2d_independent import read_json,digest,algorithm_hashes,save_json

def audit(root):
    root=Path(root);m=read_json(root/'site_adequacy_manifest.json')
    for field in ['input_sha256','support_sha256']:
        for p,h in m[field].items():assert digest(p)==h,p
    assert digest('scripts/site_adequacy.py')==m['source_sha256'] and algorithm_hashes()==m['algorithm_sha256']
    assert m['processed_parent_ids']==[0,1,2,3] and m['validation_test_contexts']==0
    for p,h in m['output_sha256'].items():assert digest(root/p)==h
    def read(label):
        with (root/f'site_adequacy_{label}.csv').open(newline='') as f:return list(csv.DictReader(f))
    fits,summary,decisions=read('fits'),read('summary'),read('decisions')
    assert len(fits)==21600 and len(summary)==1080
    assert all(r['parent'].startswith('development_') for r in fits)
    good=[r for r in fits if r['status']=='ok']
    for r in fits:
        h,b,w=[int(r[k]) for k in ['fit_count','bytes_cap_per_fit','products_cap_per_fit']]
        assert float(r['setup_bytes'])+h*float(r['online_bytes'])<=h*b
        assert float(r['setup_products'])+h*float(r['local_products'])<=h*w
        if r['status']=='ok':assert float(r['flux'])<1e-10
    by={(r['task'],r['seed'],r['cap'],r['method']):r for r in fits}
    for r in decisions:
        fit=by[r['task'],r['seed'],r['cap'],'checked']
        assert fit['status']=='ok' and int(r['check_bytes'])==48
        selected=int(r['selected']);score=float(r['score'])
        assert abs(score-max(float(r['site_left']),float(r['site_right'])))<1e-10
        if selected>96:assert score>2 and r['reason']=='expanded'
        if score<=2:assert selected==96 and r['reason']=='adequate'
        target=by[r['task'],r['seed'],r['cap'],f'fixed{selected}']
        assert target['status']=='ok'
        for k in ['physical_error','pooled_error','source_error','flux']:
            assert abs(float(fit[k])-float(target[k]))<1e-10
        coarse=by[r['task'],r['seed'],r['cap'],'fixed96']
        expected=float(coarse['local_products'])+int(r['check_products'])
        wire=float(coarse['online_bytes'])+48
        if selected>96:
            expected+=float(target['local_products']);wire+=float(target['online_bytes'])+16
        assert float(fit['local_products'])==expected and float(fit['online_bytes'])==wire
        assert float(fit['setup_bytes'])==float(coarse['setup_bytes'])+16
    for r in summary:
        group=[x for x in good if x['multiplier']==r['multiplier'] and x['cap']==r['cap'] and x['method']==r['method']]
        parents=sorted({x['parent'] for x in group});assert len(parents)==int(r['parents'])
        if parents:
            expected=np.mean([np.median([float(x['physical_error']) for x in group if x['parent']==p]) for p in parents])
            assert abs(expected-float(r['physical_error']))<1e-9
    old_path='examples/coarse_adequacy_fits.csv'
    old_manifest=read_json('examples/coarse_adequacy_manifest.json')
    assert digest(old_path)==old_manifest['output_sha256']['coarse_adequacy_fits.csv']
    with Path(old_path).open(newline='') as f:old=list(csv.DictReader(f))
    for r in old:
        method='pooled_check' if r['method']=='checked' else r['method']
        now=by[r['task'],r['seed'],r['cap'],method]
        for key in ['status','physical_error','pooled_error','source_error','flux','setup_bytes','setup_products','online_bytes','local_products']:assert now[key]==r[key],key
    report=dict(status='passed',verifier_sha256=digest(__file__),successful_fits=len(good),checked_decisions=len(decisions),
                validation_test_contexts=0,max_flux=max(float(r['flux']) for r in good),
                actions=dict(Counter(r['reason'] for r in decisions)))
    save_json(root/'site_adequacy_verification.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',default='runs/site_adequacy');print(audit(p.parse_args().output_dir))
