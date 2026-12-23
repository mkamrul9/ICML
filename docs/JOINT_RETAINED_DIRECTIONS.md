# Retaining source directions during local updates

This experiment addresses the nonnested local progression found in [the action diagnostic](JOINT_ACTION_DIAGNOSTIC.md). Previously a later PCG approximation replaced the source response space. The new method preserves every accepted source-basis direction and adds numerically independent components from the next PCG responses. The terminal-expansion rule remains enabled. The objective, physical task, observations, noise seeds, interface families and original 30 budget scenarios are unchanged.

## Definition frozen before evaluation

Let $W$ contain the previous orthonormal source basis and $X$ the current PCG responses. Form $R=(I-WW^T)X$ with two projection passes. Retain left singular vectors of $R$ above $10^{-12}\|X\|_F$, project those new vectors twice against $W$, apply reduced QR, then append them to $W$. The old columns are copied unchanged; a global relative SVD cutoff is never reapplied to them. The first checkpoint uses the previous initial SVD rule. Width is capped by the number of regional source coefficients, currently 192.

For a local-iteration update, at most $2r+1$ new directions can be added. For an expansion at unchanged iteration count, the existing PCG columns are unchanged and only $2(r_{new}-r_{old})$ new columns can contribute. The planner uses these bounds and the source widths already sent in the last packet headers. All trace/multiplier coordinates remain present. In exact arithmetic the feasible source spaces are nested, so constrained objective values cannot increase; field and source accuracy against an evaluation reference need not be monotonic.

## Cost accounting and controls

The arithmetic model charges the original RHS projection and requested cached PCG updates, two residual projections, Frobenius scaling, a residual SVD allowance, two projections of the new vectors, QR, and factor/recovery work for the enlarged source basis. QR and factor work use the actual new width; prospective decisions use a conservative width bound. Each checkpoint uploads the full refreshed whitened factor and load for that width. Storage of the retained $m\times k$ basis is local; memory copies and peak resident memory are not priced by the existing arithmetic model. Setup and probes retain their original costs. Coordinator arithmetic, common finite-element preparation and network framing retain the previously declared exclusions.

For explicit reproduction, put $n=2q$, $p=2r+1$, $s=\min(m,p)$, old width $k_0$, added width $d$ and final width $k=k_0+d$. For $u$ requested new PCG column iterations, RHS/PCG work is $2mqr+2mqr+2mp+u(m^2+6m)$. Initial SVD work is $4ms^2+8s^3$. With $0<k_0<m$, extra basis work is

$$mp+4mk_0p+4mps+8s^3+4mk_0d+4md^2.$$

At $k_0=m$ no basis construction is needed. Factor and recovery work is

$$m^2k+mk^2+mkn+mk+\frac{k(k-1)(k+1)}6+
\frac{k(k-1)(n+1)}2+kn+\frac{k(k-1)}2+mk.$$

These are modeled arithmetic allowances, not measured FLOPs. Per-site checkpoint traffic is $4+2+8\{k(2q+1)+q\}+16q$ bytes. See `basis_products`, `factor_products` and `retained_price` in [the implementation](../scripts/poisson_2d_joint_retained.py). Only old widths, requested actions and declared bounds enter planning; no unperformed SVD or reference error is available for free.

The earlier fixed PCG, Jacobi, Cholesky, correction and fixed joint controls are recomputed unchanged. An additional fixed retained-direction control follows the same prescribed iteration levels at one fixed interface rank. It builds the retained source space locally and sends only the final packet. Its candidate price includes every local basis update, one final factor/recovery and one command/upload/reply, plus setup. Intermediate packets and coordinator fits used to enumerate candidates in the benchmark are not prerequisites of that fixed policy and are not charged to it. Maximum byte and work prices across the five noise seeds are used for eligibility. Selection is retrospective on development errors, as for the earlier fixed sweep. This control distinguishes retaining directions from adaptively choosing the update schedule.

## Reproduce on CPU

From the repository root with the [pinned dependencies](../requirements-poisson-2d.txt):

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_joint_retained.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_joint_retained.json --output-dir runs/joint_retained
python scripts/verify_joint_retained.py --output-dir runs/joint_retained
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux/macOS use `export OPENBLAS_NUM_THREADS=1`. The new adaptive configuration adds only `retain_source_directions: true` to the [terminal-guard settings](../configs/poisson_2d_hard_joint_terminal.json). Output prefix is `poisson_2d_hard_joint_retained_pcg_`: `fits`, `fixed`, `summary`, `decisions`, `retained_fixed` CSVs and a provenance manifest. The original fixed sweep remains in `fixed`; `retained_fixed` records the additional control. The summary adds a fixed retained row at each of the 30 scenarios.

This is a development experiment on one synthetic physical task with five noise repetitions. It does not train a neural network or establish performance on independent tasks. See [the data protocol](DATA_PROTOCOL.md).
