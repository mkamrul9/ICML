import argparse,csv
from pathlib import Path
import numpy as np
from poisson_2d_independent import read_json,digest,algorithm_hashes,save_json

def audit(root):
    root=Path(root);m=read_json(root/'adequacy_miss_manifest.json')
    for field in ['input_sha256','support_sha256']:
        for p,h in m[field].items():assert digest(p)==h,p
    assert digest('scripts/diagnose_adequacy_misses.py')==m['source_sha256'] and algorithm_hashes()==m['algorithm_sha256']
    assert m['processed_parent_ids']==[0,1,2,3] and m['validation_test_contexts']==0
    for p,h in m['output_sha256'].items():assert digest(root/p)==h
    def read(p):
        with Path(p).open(newline='') as f:return list(csv.DictReader(f))
    rows=read(root/'adequacy_miss_fits.csv');summary=read(root/'adequacy_miss_summary.csv');assert len(rows)==60 and len(summary)==3
    old_path='examples/coarse_adequacy_decisions.csv';old_manifest=read_json('examples/coarse_adequacy_manifest.json')
    assert digest(old_path)==old_manifest['output_sha256']['coarse_adequacy_decisions.csv']
    old={(r['parent'],r['seed'],r['multiplier']):r for r in read(old_path) if r['cap']=='5:64000:24000000'}
    for r in rows:
        assert r['parent'] in ['development_000','development_001','development_002','development_003']
        previous=old[r['parent'],r['seed'],r['multiplier']]
        assert abs(float(r['score'])-float(previous['score']))<1e-10
        a,b,n1,n2=[float(r[k]) for k in ['site_left','site_right','site0_readings','site1_readings']]
        assert abs(float(r['score'])-np.sqrt((n1*a*a+n2*b*b)/(n1+n2)))<1e-9
        assert abs(float(r['site_max'])-max(a,b))<1e-10
        for value,flag in [('score','flag'),('site_max','site_max_flag'),('holdout_max','holdout_flag')]:
            assert int(r[flag])==int(float(r[value])>2)
    for s in summary:
        group=[r for r in rows if r['multiplier']==s['multiplier']];assert len(group)==20
        for key,flag in [('pooled_flags','flag'),('max_site_flags','site_max_flag'),('holdout_flags','holdout_flag')]:assert int(s[key])==sum(int(r[flag]) for r in group)
    missed=[r for r in rows if r['multiplier']=='16' and r['flag']=='0'];assert len(missed)==6
    report=dict(status='passed',verifier_sha256=digest(__file__),development_parents=4,paired_noisy_fits=60,
                prior_scores_reproduced=60,strong_misses=6,misses_flagged_by_site_max=sum(int(r['site_max_flag']) for r in missed),
                old_decision_sha256=digest(old_path),validation_test_contexts=0)
    save_json(root/'adequacy_miss_verification.json',report);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',default='runs/adequacy_miss');print(audit(p.parse_args().output_dir))
