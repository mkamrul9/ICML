# Joint source and interface fitting with flux balance

The later [terminal-expansion experiment](JOINT_TERMINAL_EXPANSION.md) fixes premature stopping in the joint controller. Use its new configuration for the revised rule. The original configuration and outputs below remain the legacy control.

The joint update treats the source coordinates as optimization variables while enforcing the original full-interface flux constraint. On the representative five-fit cap, adaptive public PCG reached 4.72% field error to pooled with roundoff flux imbalance. The previous trace-only correction reached 19.05%. Fixed PCG with the same joint update matched 4.72% with fewer bytes, and corrected fixed Cholesky reached 0.03497%.

## Reproduce the CPU experiment

Run from the repository root using the [pinned environment](../requirements-poisson-2d.txt). The checked environment is Windows, Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_joint.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_adaptive.json --output-dir runs
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS, set the thread limit with `export OPENBLAS_NUM_THREADS=1`. Expect 40 passing tests. The command regenerates the earlier PCG, Jacobi, Cholesky and trace-correction comparisons directly from their configurations before adding the joint results.

| Checked file | Contents |
| --- | --- |
| [Adaptive fits](../examples/poisson_2d_hard_joint_pcg_fits.csv) | 105 feasible fits with source-space dimensions, setup, online costs, field errors and original KKT residuals |
| [Fixed joint sweep](../examples/poisson_2d_hard_joint_pcg_fixed.csv) | 110 fixed PCG candidates with the same joint update |
| [Matched caps](../examples/poisson_2d_hard_joint_pcg_summary.csv) | 450 rows across the original 30 budget scenarios, including the 360 regenerated reference rows |
| [Decisions](../examples/poisson_2d_hard_joint_pcg_decisions.csv) | 375 initial checkpoints, local steps, direction expansions and stops, including probe costs |

## Joint equations

The original local inverse variables satisfy

$$
A_i c_i+B_i z=d_i,\qquad
\sum_i(B_i^\top c_i+C_i z-e_i)=0,\qquad z=(t,p).
$$

The [earlier PCG method](ADAPTIVE_PCG_2D.md) substitutes an approximate affine source recovery into the Lagrangian. The [trace correction](CONSERVATIVE_PCG_2D.md) then holds those sources fixed. For this experiment, let $W_i$ span the approximate PCG responses to $[B_i\operatorname{diag}(V,V),d_i]$. Here $V$ supplies $r$ chosen interface directions for generating source responses. Take an orthonormal basis by SVD and discard singular values at or below $10^{-12}$ times the largest. The source variables become $c_i=W_i a_i$, with $k_i\le\min(m,2r+1)$ free coordinates per site.

Optimize over $a_i$, the full trace $t$, and the full multiplier $p$. With $W_i^\top A_iW_i=L_iL_i^\top$, define

$$
P_i=L_i^{-1}W_i^\top B_i,\qquad
h_i=L_i^{-1}W_i^\top d_i .
$$

The coordinator receives the encoded factors and solves

$$
\left[\sum_i(C_i-P_i^\top P_i)\right]z
  =\sum_i(e_i-P_i^\top h_i).
$$

Each site recovers its updated source locally using

$$
c_i=W_i L_i^{-\top}(h_i-P_i z).
$$

This is an exact constrained minimization within the current local source spaces. It enforces the full physical flux constraint because all multiplier coordinates remain present. It also enforces trace stationarity and source stationarity projected onto each $W_i$. Source directions outside those spaces remain approximate.

The full trace and multiplier each have 39 coordinates throughout. The reported rank $r$ controls which PCG source-response directions are generated. This changes the role of the basis compared with the older reduced-interface fit. The full-dimensional coupling explains the increased traffic. Every accepted checkpoint updates sources and trace together. The pooled fit is used only to measure error.

## Controller and reuse

The controller retains the existing local-first rule and paid residual probes. It chooses the next PCG iteration level or expands the directions used to construct the local source spaces. PCG columns retain their state across both actions. The whitened factors depend on the current source space and are uploaded in full at each checkpoint. The decision log records all checkpoint and probe traffic.

Refitting minimizes the objective for the source space at that checkpoint. Since the PCG response spaces can change with the iteration count, the algorithm makes no monotonic field-error guarantee. The current residual proxies remain heuristic allocation indicators.

## Setup and budget model

The experiment uses the same [hard-case definition](../configs/poisson_2d_hard.json) and [30 cap combinations](../configs/poisson_2d_hard_adaptive.json), including all five paired noise seeds. The per-fit caps are applied after deducting setup over the one- or five-fit horizon.

Public-basis setup sends the two regional trace-objective Hessians and trace stiffnesses as binary64 upper triangles, for 24,960 bytes. The coefficient family reuses the stiffness from its existing coefficient setup and adds 12,480 bytes for the trace-objective Hessians. Its adaptive total setup is therefore 159,744 bytes. Setup work includes sensor trace-Hessian formation and the applicable regional stiffness or coefficient-map construction. Sensor coordinates are fixed across the five noise seeds. The code checks that the cached trace Hessians remain identical.

A site uploads a two-byte source-width header, its $k_i\times2q$ factor $P_i$, its $k_i$-value load $h_i$, and the $q$-value trace right-hand side. It receives a four-byte command and the $2q$-value trace/multiplier reply. The encoded total per checkpoint is

$$
\sum_i\left[4+2+8\{k_i(2q+1)+q\}+16q\right].
$$

At $q=39$ and $k_i=3$ this is 5,676 bytes across both sites. A public first fit therefore needs at least 30,636 bytes including setup. Runs with smaller available budgets are marked infeasible.

The local work model charges requested PCG column iterations at $m^2+6m$ modeled products, even if a column freezes after convergence. It adds RHS projection, source-space construction, reduced Hessian and response formation, Cholesky, whitening and source recovery. For planning it bounds the source width by $k=\min(m,2r+1)$ and uses a conservative SVD allowance of $4mk^2+8k^3$. The exact formula is in [the implementation](../scripts/poisson_2d_joint.py). Actual encoded bytes are recorded. Fixed-policy traffic uses the maximum across the five seeds, and fixed-policy work is charged from a zero start. Fixed and adaptive methods use the same local arithmetic formula. The coordinator solve, common finite-element preparation and network framing follow the earlier accounting exclusions.

The existing fixed controls remain in the summary under their original names. The new `fixed_joint_pcg` row selects the lowest observed median field error among feasible fixed joint candidates. This is a retrospective fixed-policy selection using evaluation results. The `fixed_best_full_balance` row refers to the earlier fixed control set, including Cholesky.

## Results at matched caps

These results use five fits, a 150,000-byte total cap, and six million modeled local products per fit before setup. Field error is the median relative to the pooled solution. Flux is the maximum full-interface weak residual across seeds. Bytes include setup.

| Method | Total bytes | Total local products | Field error to pooled | Max full flux |
| --- | ---: | ---: | ---: | ---: |
| Fixed PCG, uncorrected | 560 | 19.82 million | 4.09% | 0.01747 |
| Adaptive PCG, uncorrected | 2,520 | 28.96 million | 4.09% | 0.01747 |
| Adaptive PCG, trace-only full correction | 21,280 | 29.05 million | 19.05% | $4.34\times10^{-17}$ |
| Fixed PCG, joint update | 53,340 | 21.03 million | 4.72% | $6.96\times10^{-16}$ |
| Adaptive PCG, joint update | 110,460 | 27.97 million | 4.72% | $6.96\times10^{-16}$ |
| Fixed rank-12 Cholesky, full correction | 46,600 | 27.78 million | 0.03497% | $1.56\times10^{-17}$ |

The median adaptive joint error to the fine physical reference is 4.93% in this case. The pooled and physical references measure different errors.

Across all 105 feasible adaptive joint fits, the largest full flux residual is $6.96\times10^{-16}$, the largest trace stationarity residual is $1.62\times10^{-16}$, and the largest projected source stationarity residual is $1.78\times10^{-17}$. The 110 fixed joint candidates have a largest full flux residual of $1.37\times10^{-15}$.

Across the 21 feasible family/cap comparisons, adaptive joint fitting improves field error over the earlier adaptive full trace correction in 14 and worsens it in seven. The tight-work cases spend more of their budget on setup and reduction and can only afford the initial source space. Against fixed joint PCG, adaptive ties four comparisons and trails 17. It trails the best earlier fully balanced fixed control in all 21.

At the larger five-fit 320,000-byte cap and 24 million local products per fit, adaptive public joint PCG reaches 4.35% field error, fixed joint PCG reaches 2.89%, and full fixed Cholesky matches pooled to roundoff within the cap. These outcomes support simultaneous constrained source fitting as a correction to the conservation defect. The present adaptive policy still requires evidence of a budget advantage.

## Verification

Five new tests compare decoded joint packets with an independently assembled reduced KKT minimizer, verify full-source stationarity, cover a zero-response space, check that joint fitting improves the objective over a feasible trace-only fit, and exercise hard-case caps and cached PCG growth. Expanding from a cached checkpoint agrees with a fresh solve.

The checked outputs were replayed from the documented command and compared byte for byte. All feasible reported rows were checked against both original caps, and all 360 regenerated reference summary rows matched the prior checked experiment. Using the complete source space on the hard case also matched the pooled field to numerical tolerance.

The [data protocol](DATA_PROTOCOL.md) explains the generated observations and the evaluation split required for later training experiments.
