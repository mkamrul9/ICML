# Paid source-model adequacy check

Development stress only, with the prior gate and all existing controls unchanged. Definitions are committed before the run. The threshold is fixed at standardized sensor residual RMS > 2; no truth field, stress multiplier or reconstruction error enters the online rule. Each site computes prediction residuals using the retained 96 source columns and full trace at its existing fitting sensors, divides by its declared positive measurement-noise standard deviation, and reports squared residual sum and count.

The check pays two eight-byte requests plus two sixteen-byte replies (48 bytes per fit), and n*(96+q+3) modeled products across sites for prediction, standardization and squares. This is a heuristic lack-of-fit score, not a calibrated statistical test: fitting reduces residuals and discretization can increase them. Noise scales are assumed known as in this simulator.

Reserve the coarse solve **and check** before admission. After a score above two, choose the widest affordable 144- or 192-coefficient source model at twelve ports. Pay the complete coarse solve already performed, check, an additional sixteen-byte source-choice command, complete wider solve and flux repair. Public stiffness setup is shared and paid once. If no expansion fits, return the coarse answer with an explicit needs-expansion/unaffordable flag. Do not promise a quality guarantee for that output. The original sixteen-byte initial gate command remains paid. No inter-fit factor reuse or free trial solve is used.

Compare all thirty original caps against the previous gate, fixed 96/144/192-source direct routes and six original frozen comparator groups. Fixed routes pay their own setup/solve costs and no adaptive check. Stress uses the same four development parents, three norm-preserving spectral multipliers and five paired noise seeds. Twelve variants are not twelve independent parents. No validation/test cases or tuning are used.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/coarse_adequacy.py --output-dir runs/coarse_adequacy
python -m unittest discover -s scripts -p "test_*.py"
```

Common FEM/system formation, memory operations, reference metrics and coordinator arithmetic retain the original exclusions. The decision function uses local sensor data and configured noise scales; physical references are accessed only for offline metrics after execution. Results follow after running the frozen definition.
