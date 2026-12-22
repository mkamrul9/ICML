# Local-first widening for the adaptive 2D solver

The [hard 2D benchmark](POISSON_2D_HARD.md) exposed a fallback problem. When a probe and both candidate actions could not fit, the controller picked the cheaper action. Cached uploads made a wider port cheaper and could displace a more useful local solve. The local-first guard removes both regressions at the same byte and modeled local-work caps, including coefficient basis setup.

## Reproduce on CPU

Use the [pinned 2D environment](../requirements-poisson-2d.txt) from the repository root. The checked run used Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1 and one BLAS thread on Windows.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_adaptive.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_adaptive.json --reuse-interface-blocks --local-first --output-stem poisson_2d_hard_adaptive --output-dir runs
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS use export OPENBLAS_NUM_THREADS=1. The run uses the same cases, five noise seeds, Jacobi checkpoints, fixed bases and direct Cholesky controls. It charges setup, probes, changed uploads and replies exactly as in the previous hard benchmark. The flag runs both reuse policies for the paired comparison. The command without the new flag still reproduces the earlier reuse experiment.

| Checked output | Contents |
| --- | --- |
| [Paired comparison](../examples/poisson_2d_hard_adaptive_reuse_local_first_comparison.csv) | 60 paired rows, of which 42 have feasible adaptive fits |
| [Fits](../examples/poisson_2d_hard_adaptive_reuse_local_first_fits.csv) | 210 fits with final rank, local steps, setup and online costs |
| [Decisions](../examples/poisson_2d_hard_adaptive_reuse_local_first_decisions.csv) | 835 checkpoint decisions and stops, including the guard reasons |
| [Cap summary](../examples/poisson_2d_hard_adaptive_reuse_local_first_summary.csv) | 120 fixed and adaptive rows under the original caps |

The full repository test suite should pass. The regression test reconstructs the original bad path on the hard case. A separate integration check on the smaller variable-conductivity case confirms that a stronger interface signal still permits the controller to widen.

## Decision rule

1. If a local step fits and a widening probe cannot be paid while preserving the feasible choices, take the local step. When local work is already the only affordable action, take it without a probe.
2. Widen only with a fresh, paid probe whose interface score exceeds its local score. The scores remain the field-change proxies from the [original controller](ADAPTIVE_2D.md#controller). The guard compares their magnitudes before the controller divides by resource cost. When the interface score is larger and both actions fit, the original cost-weighted rule can still choose local work.
3. If only widening is affordable, stop unless a probe is also affordable and supports widening. The cap charges any probe that was run, even if the solver stops after seeing its result. The controller still stops when neither action fits or both measured proxies are small.

This guard uses no pooled fit or true field. It changes the policy for choosing the next action and leaves the mesh, sensor splits, estimator, candidate ranks, local work ladder and setup accounting in place. In this benchmark all 335 paid probes favored local work and no local-first run widened. On the smaller test, the guarded public solver widened to eight modes when fresh probes favored expansion.

## Results at the original caps

The values are median relative field errors to pooled over five seeds. Budget is encoded bytes across all fits and modeled local products per fit, before reserving setup.

| Fits | Byte cap | Work cap per fit | Adaptive family | Previous reuse | Local-first | Best fixed Jacobi | Best fixed incl. direct |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1,632 | 1.8 million | Public sine | 66.39% | 37.91% | 37.91% | 37.91% |
| 5 | 150,000 | 1.8 million | Coefficient | 66.61% | 38.14% | 37.91% | 37.91% |
| 5 | 150,000 | 6 million | Coefficient | 38.14% | 18.45% | 18.40% | 0.0521% |
| 5 | 320,000 | 24 million | Public sine | 9.44% | 9.44% | 9.44% | Roundoff |

Local-first improved **15 of 42 feasible comparisons** against the previous reuse policy and tied in 27, using $10^{-12}$ as the relative-error tie tolerance. The two earlier regressions relative to the full-upload controller disappeared. At the five-fit, 150,000-byte cap and six million products per fit, the coefficient controller now stops at rank one after 16 local steps. The previous reuse policy ended at rank two after four. The corrected trajectory used **149,424 bytes** instead of **149,904 bytes**, including the unchanged **147,264-byte** setup, and spent more modeled local work within the cap.

The [PCG benchmark](ADAPTIVE_PCG_2D.md) applies the same guard under the original budgets with a stronger local solver and a fixed PCG comparator.

Local-first tied the best fixed Jacobi result in 30 feasible comparisons and tied the best fixed result including direct solves in 10. It did not improve on either fixed reference. Direct Cholesky still gives the strongest accuracy where affordable. These paired cases were used to diagnose the fallback, so they test a targeted fix. A claim about the guard on other PDEs or sensing regimes would require separate evaluation.
