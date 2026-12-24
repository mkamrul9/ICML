# Development stress: stronger omitted source modes

Freeze the version-three gate and all previous comparator choices. For each of the four existing development parents, amplify source x modes 8–15 by factors 1, 4 and 16, then normalize each site's entire source coefficient vector back to its original L2 norm. This changes spectral allocation rather than total source strength. Recompute the fine-grid truth and observations; preserve material, mesh, sensor placement, absolute noise, ridge and five paired noise seeds. These twelve variants are paired shifts of **four parents**, not twelve independent physical tasks. Validation and test contexts are forbidden.

The comparison includes all thirty original caps, full setup and model commands, the previous balanced gate, identical fixed coarse solver and six original fixed/adaptive controls. The fixed full-source choices remain frozen, so this tests transfer of existing policies without stress-based retuning. Stronger omitted modes can change field scale and hence relative measurement SNR despite fixed coefficient norm; this is recorded as part of the stress scope. Restricted-model pooled checks verify numerical correctness without claiming the reduced model can represent the stressed truth.

Run with pinned dependencies from the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/coarse_stress.py --output-dir runs/coarse_stress
python -m unittest discover -s scripts -p "test_*.py"
```

Definitions are committed before execution. Earlier scripts, policies and artifacts are preserved. No stress result enters gate decisions. Results and checked artifacts follow after the run.
