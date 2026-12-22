# Preconditioned CG on the hard 2D benchmark

Diagonally preconditioned conjugate gradient (PCG) reduced the hard-case field error in all 42 feasible paired comparisons against the Jacobi controller. The adaptive PCG runs matched or trailed the best fixed PCG choices, and direct Cholesky was more accurate whenever the budget admitted it. Improving the local solver helped more than changing when the interface widens.

The [flux balance follow-up](CONSERVATIVE_PCG_2D.md) reruns this benchmark with a budgeted trace correction and measures how enforcing conservation affects field error.

## Reproduce the CPU run

Use the [pinned 2D environment](../requirements-poisson-2d.txt) from the repository root. The checked run used Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 on Windows with one BLAS thread.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_adaptive.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_adaptive.json --reuse-interface-blocks --local-first --local-solver pcg --output-stem poisson_2d_hard_adaptive --output-dir runs
python scripts/profile_poisson_2d_local.py --case configs/poisson_2d_hard.json hard_modulated_noisy --repeats 101
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS set the variable with export OPENBLAS_NUM_THREADS=1. Use the virtual environment interpreter if applicable. The sweep reruns the matching Jacobi controller to build the paired output. The optional profile prints wall time separately from the checked CSVs.

| Checked output | Contents |
| --- | --- |
| [Paired comparison](../examples/poisson_2d_hard_adaptive_reuse_local_first_pcg_comparison.csv) | 60 rows, 42 feasible, with Jacobi versus PCG and the fixed-control errors |
| [Fits](../examples/poisson_2d_hard_adaptive_reuse_local_first_pcg_fits.csv) | 210 feasible adaptive fits with setup and online costs |
| [Decisions](../examples/poisson_2d_hard_adaptive_reuse_local_first_pcg_decisions.csv) | 844 checkpoints, probes and stops |
| [Cap summary](../examples/poisson_2d_hard_adaptive_reuse_local_first_pcg_summary.csv) | 150 rows, including fixed Jacobi, fixed PCG and the best fixed policy when direct fits are allowed |

## How the local solver fits into the interface equations

The hard benchmark has two 192-coefficient local source blocks. With the trace and multiplier restricted to a chosen port, the local Lagrangian is

$$
\mathcal L_i(c,z)=\tfrac12 c^\top A_i c+c^\top B_i z-d_i^\top c+
\tfrac12 z^\top C_i z-e_i^\top z .
$$

Here the symbols $B_i,C_i,e_i$ have already been projected to the port. $A_i$ is positive definite because of the ridge term. PCG starts at zero and uses the diagonal of $A_i$ as its preconditioner. It solves each column of $[B_i,d_i]$ independently. Existing columns keep their PCG state when modes are added. Columns whose preconditioned residual norm has fallen below $10^{-13}$ of its initial value are frozen. The work model still charges all requested iterations.

At a finite iteration count, independent PCG columns do not generally give a symmetric matrix $B_i^\top X_i$, where $X_i$ is the approximate response to $B_i$. To preserve symmetry, write the local recovery as $c=x_{d,i}-X_i z$ and substitute this map into the Lagrangian. For $R_{B,i}=B_i-A_iX_i$ and $r_{d,i}=d_i-A_ix_{d,i}$, the site sends the upper triangle and vector from

$$
K_i=C_i-B_i^\top X_i-X_i^\top R_{B,i},\qquad
b_i=e_i-B_i^\top x_{d,i}-X_i^\top r_{d,i}.
$$

This matrix is symmetric in exact arithmetic. The implementation averages the two triangles to remove roundoff asymmetry before packing. It recomputes the local residuals from the approximate columns. Exact column solves recover the original Schur system. At a finite iteration count, the recovered source may still have a nonzero physical flux imbalance. The experiment reports that imbalance using the original full interface equations. When the rank grows at a fixed iteration count, the old columns and their packet entries remain valid. A local iteration change refreshes the complete packet.

Three tests check that cached PCG columns agree with fresh solves, that the packet is the Hessian and right-hand side of the substituted Lagrangian, and that incremental checkpoints agree with complete uploads. This avoids using a triangular copy of the ordinary nonsymmetric PCG approximation as if it came from a symmetric system.

## Work and byte caps

The hard benchmark keeps the same five paired seeds, work caps, byte caps, candidate ranks and iteration levels as the [Jacobi comparison](ADAPTIVE_LOCAL_FIRST.md). The controller uses the same local-first rule and residual probe. It pays the same coefficient basis setup of 147,264 bytes when applicable, as well as all actual control, probe, upload and reply bytes. Its component computations are local to each site. The pooled solution is used after the fit for measurement.

The local work proxy counts $m^2+6m$ modeled products per PCG column iteration for an $m$-coefficient block. It also charges initialization, one explicit residual matrix application per checkpoint, and the additional condensation products. It credits cached iterations exactly as in the Jacobi run. Cholesky uses the same direct-solve accounting as the hard benchmark. These caps describe modeled local arithmetic. Common finite-element preparation, coordinator work, and network framing are outside the caps.

On seed 11 with 13 right-hand sides, the local profile measured PCG-16 at **1.93–1.97 ms** per site, Jacobi-16 at **0.77–0.79 ms**, and direct Cholesky at **0.24 ms**. Relative error in the aggregate local $A_i$ energy norm dropped from about 0.995 to 0.707 at the left site and from 0.993 to 0.467 at the right. These timings cover only the local elimination kernels and exclude the controller, packet construction and communication. The stronger iterative solver improved accuracy, while direct factorization remains cheap at this block size.

## Comparison at identical caps

Field errors are medians relative to the pooled fit on the five noise seeds. The work cap is modeled local products per fit before reserving setup. The byte cap covers the stated number of fits.

| Fits | Total byte cap | Work cap per fit | Adaptive family | Adaptive Jacobi | Adaptive PCG | Best fixed PCG | Best fixed incl. Cholesky |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1,632 B | 1.8 million | Public sine | 37.91% | 15.52% | 15.52% | 15.52% |
| 5 | 150,000 B | 6 million | Public sine | 18.40% | 4.09% | 4.09% | 0.0521% |
| 5 | 150,000 B | 6 million | Coefficient | 18.45% | 4.13% | 4.09% | 0.0521% |
| 5 | 320,000 B | 24 million | Public sine | 9.44% | 3.08% | 3.04% | Roundoff |

At the 150,000-byte cap and six million products per fit, adaptive public PCG and fixed PCG both reach rank one with 16 iterations. Over five fits, adaptive used 2,520 bytes and about 29.0 million modeled local products; fixed used 560 bytes and about 19.8 million modeled local products. Fixed rank-12 Cholesky reached 0.0521% within the caps. The public adaptive maximum weak flux imbalance at those budgets rose from **0.00833 with Jacobi** to **0.01747 with PCG** despite lower field error. This distinction matters for physical consistency.

Across the full sweep, adaptive PCG improved every feasible median relative to adaptive and fixed Jacobi, tied fixed PCG in 20 comparisons and trailed it in 22. It tied the best overall fixed choice in 10 and trailed it in 32. PCG made 21 scored port expansions possible in the coefficient family on this case. Those expansions reused the old upload entries. The results establish a stronger iterative control and a practical limit for the present controller. They do not establish an accuracy, conservation or wall-time advantage over direct solves for this finite inverse block.
