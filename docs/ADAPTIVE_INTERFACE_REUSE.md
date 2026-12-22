# Reusing transmitted interface blocks

The adaptive solver now keeps the coordinator's assembled interface system within each inverse fit. When the solver adds modes at the same local iteration count, it transmits just the entries involving the new modes. The comparator is the [original adaptive controller](ADAPTIVE_2D.md), which sends a complete snapshot at every checkpoint. Both use the same noisy variable-conductivity case, fixed controls, byte caps and modeled local work caps.

## Reproduce on CPU

Use the [pinned 2D environment](../requirements-poisson-2d.txt) from the repository root. The checked run used Python 3.14.0 on Windows with NumPy 2.3.4 and SciPy 1.17.1. Use your virtual environment interpreter if applicable.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_adaptive.py --config configs/poisson_2d_modulated.json --budgets configs/poisson_2d_fixed_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_adaptive.json --reuse-interface-blocks --output-dir runs
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS set the thread variable with export OPENBLAS_NUM_THREADS=1. The flag runs the reuse and full-upload protocols on the same configuration, checks that the fixed-control rows agree, and writes the joined comparison. Expect the full repository test suite to pass and these output files:

| Checked output | Contents |
| --- | --- |
| [Fits](../examples/poisson_2d_adaptive_reuse_fits.csv) | 180 feasible fits, with 435 incremental expansions and the associated avoided upload bytes |
| [Decisions](../examples/poisson_2d_adaptive_reuse_decisions.csv) | 1,333 checkpoint decisions and stops, with cumulative costs and avoided bytes at each decision |
| [Summary](../examples/poisson_2d_adaptive_reuse_summary.csv) | 96 rows comparing the adaptive variants and both fixed references at the original caps |
| [Paired comparison](../examples/poisson_2d_adaptive_reuse_comparison.csv) | 48 paired scenario and policy rows, 36 of which are feasible, with old and new costs and errors |

## When reuse is valid

For $r$ modes the unknown vector orders the $r$ trace coefficients before the $r$ flux multipliers. At a fixed Jacobi iteration count, the columns already solved at a site keep the same right-hand sides and iteration state. Consequently, growing a nested basis preserves the Schur entries between retained axes and their right-hand-side entries. The old multiplier axes move to new positions in the larger packed triangle. The coordinator remaps both groups, copies the old aggregate values into those positions, and sums the uploaded cross terms, new block and new right-hand-side entries. The solution reply still sends the entire current vector, since adding modes can change all its entries.

For an expansion from rank $r$ to $r'$, the skipped upload from each site contains $(2r)(2r+1)/2+2r$ binary64 values. Growing rank one to two therefore avoids **80 bytes** across the two uploads. Growing rank two to four avoids **224 bytes**. A local iteration increase changes the approximate inverse, so every existing entry is refreshed and replaces the cache. Each fit starts with an empty coordinator cache. The simulation assumes ordered delivery and synchronized checkpoint commands. Recovery traffic from dropped messages or restarted clients is outside the experiment.

The regression tests compare a sequence of complete and incremental checkpoints, including an expansion after a local update. They check the reconstructed coefficients, work accounting and exact message sizes. The implementation still assembles the complete matrix and right-hand side at each site. That deliberately preserves the original local work model and isolates the communication change. Setup traffic and work for the coefficient basis, paid probes, control packets and complete replies remain charged.

## Results at the original caps

All 180 executed fits respected both caps. In **8 of 36 feasible paired comparisons**, median field error relative to pooled improved by more than $10^{-12}$; the other 28 tied at that tolerance. Fixed policies still had lower error in every tested scenario, including the Jacobi-only comparison. The following rows all use five fits and a local cap of 700,000 modeled products per fit. Byte totals include setup and all traffic.

| Total cap | Adaptive family | Full uploads: bytes and error | Reuse: bytes and error | Best fixed error |
| ---: | --- | --- | --- | --- |
| 13,440 B | Public sine | 11,920 B, 2.204% | 12,640 B, 0.806% | 0.0217% |
| 27,840 B | Coefficient-informed | 27,048 B, 0.0229% | 23,384 B, 0.00746% | Roundoff |
| 46,920 B | Coefficient-informed | 43,808 B, $9.69\times10^{-8}$ relative | 31,584 B, $9.69\times10^{-8}$ relative | Roundoff |
| 46,920 B | Public sine | 42,840 B, 0.242% | 23,240 B, 0.242% | Roundoff |

The paired CSV distinguishes the uploads avoided along the reuse controller's realized path from the net change between the two controllers. At 13,440 bytes, for example, the sine controller avoided 7,200 bytes along its new path, then used some of that room to reach five modes. Its actual total rose by 720 bytes within the same cap, and the error fell. At 46,920 bytes, the coefficient controller reached rank six with 128 Jacobi steps in both protocols. It avoided 12,400 bytes on the reuse path, with a net saving of **12,224 bytes (27.9%)** after the changed decisions and probe traffic. Under that cap the fixed rank-six direct policy still reached roundoff at **15,888 bytes**. Caching removes repeated uploads of unchanged entries, while local updates and additional checkpoints still carry a cost.
