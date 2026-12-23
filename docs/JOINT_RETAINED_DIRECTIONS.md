# Retaining source directions during local updates

The subsequent [factor-row reuse experiment](JOINT_FACTOR_ROWS.md) implements incremental local factorization and transmits only newly appended rows. This full-upload retained stage remains its numerical and budget control.

This experiment addresses the nonnested local progression found in [the action diagnostic](JOINT_ACTION_DIAGNOSTIC.md). Previously a later PCG approximation replaced the source response space. The new method preserves every accepted source-basis direction and adds numerically independent components from the next PCG responses. The terminal-expansion rule remains enabled. The objective, physical task, observations, noise seeds, interface families and original 30 budget scenarios are unchanged.

## Definition frozen before evaluation

Let $W$ contain the previous orthonormal source basis and $X$ the current PCG responses. Form $R=(I-WW^T)X$ with two projection passes. Retain left singular vectors of $R$ above $10^{-12}\|X\|_F$, project those new vectors twice against $W$, apply reduced QR, then append them to $W$. The old columns are copied unchanged; a global relative SVD cutoff is never reapplied to them. The first checkpoint uses the previous initial SVD rule. Width is capped by the number of regional source coefficients, currently 192.

For a local-iteration update, at most $2r+1$ new directions can be added. For an expansion at unchanged iteration count, the existing PCG columns are unchanged and only $2(r_{new}-r_{old})$ new columns can contribute. The planner uses these bounds and the source widths already sent in the last packet headers. All trace/multiplier coordinates remain present. In exact arithmetic the feasible source spaces are nested, so constrained objective values cannot increase; field and source accuracy against an evaluation reference need not be monotonic.

## Cost accounting and controls

The arithmetic model charges the original RHS projection and requested cached PCG updates, two residual projections, Frobenius scaling, a residual SVD allowance, two projections of the new vectors, QR, and factor/recovery work for the enlarged source basis. QR and factor work use the actual new width; prospective decisions use a conservative width bound. Each checkpoint uploads the full refreshed whitened factor and load for that width. Storage of the retained $m\times k$ basis is local; memory copies and peak resident memory are not priced by the existing arithmetic model. Setup and probes retain their original costs. Coordinator arithmetic, common finite-element preparation and network framing retain the previously declared exclusions.

For explicit reproduction, put $n=2q$, $p=2r+1$, $s=\min(m,p)$, old width $k_0$, added width $d$ and final width $k=k_0+d$. For $u$ requested new PCG column iterations, RHS/PCG work is $4mqr+2mp+u(m^2+6m)$. Initial SVD work is $4ms^2+8s^3$. With $0<k_0<m$, extra basis work is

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

## Checked results

The method, costs and configuration were committed as `9046bee` before evaluation. The full run used a clean tree, Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1 and one OpenBLAS thread on Windows. Recomputing all controls, adaptive fits and the added fixed sweep took about 32 seconds on this machine. This is benchmark runtime, not a measured distributed-network runtime.

All 105 previously feasible fits remain feasible. Relative to the terminal-expansion controller, 11 individual fits improve, 35 tie and 59 worsen. Across the 21 feasible family/cap medians, two improve, seven tie and twelve worsen. The two median improvements are small: at a single-fit six-million-product cap with either 64,000 or 160,000 bytes, public adaptive field error changes from 15.0703% to 15.0688%.

For five fits with a 150,000-byte total cap and six million modeled local products per fit before setup:

| Method | Total bytes including setup | Total modeled local products | Median field error to pooled |
| --- | ---: | ---: | ---: |
| Previous terminal-expansion adaptive public joint PCG | 110,460 | 27.97 million | 4.7217% |
| Retained-direction adaptive public joint PCG | 101,040 | 14.16 million | 15.2616% |
| Fixed retained-direction joint PCG, one final upload | 91,260 | 25.66 million | 4.5832% |
| Previous fixed joint PCG | 53,340 | 21.03 million | 4.7217% |
| Fixed rank-12 Cholesky with full balance | 46,600 | 27.78 million | 0.03497% |

The retained adaptive method reaches iteration level 4 with six source directions per site in the representative seed; the previous controller reaches level 16 with three. At 39 trace coordinates, a two-site upload/reply costs 5,676 bytes for width three, 9,468 for width six, and 13,260 for width nine. After its first two checkpoints and paid probe, the retained controller cannot afford the next full refreshed packet. Its unused computation allowance does not remove the communication cap. The fixed retained control can build the richer local space without sending intermediate packets.

With five fits, 320,000 total bytes and 24 million products per fit, adaptive public error worsens from 2.9937% to 4.3393%; retained fixed PCG reaches 3.2319%, previous fixed joint PCG reaches 2.8940%, and full fixed Cholesky agrees with pooled to roundoff. The retained adaptive physical-reference error is 4.4720% in this larger-cap case. Full-reference and pooled errors answer different questions.

Across all 21 feasible family/cap comparisons, retained adaptive fitting beats the new fixed retained control in three, ties one and trails 17. It ties previous fixed joint PCG once and trails it in 20. It trails the best earlier fully balanced fixed control in all 21. Across the 15 distinct caps where the fixed retained control fits, it improves on previous fixed joint PCG at five, ties at two and worsens at eight. Those fixed comparisons and prices are retrospective development results, not unseen-task feasibility certificates.

Retaining directions therefore fixes a local approximation defect but does not improve the overall budgeted controller in this benchmark. Direction accumulation is standard subspace enrichment; this experiment does not establish a new method or an adaptive performance advantage.

## Numerical and cost verification

The audit replays all 415 decisions and 310 accepted checkpoints, including 205 updates after initialization and 100 local-iteration updates. All 205 updates decrease the constrained objective; the smallest decrease is about $9.93\times10^{-7}$. The old basis columns are preserved exactly, maximum source-space containment error is $1.96\times10^{-15}$, and maximum orthogonality error is $1.95\times10^{-15}$. The largest adaptive source width is 15. Two direction-expansion updates worsen field error; none of the 100 accepted local updates does so on this development case. Nested objective progress does not imply physical-error monotonicity.

The maximum full flux residual is $2.85\times10^{-16}$, trace stationarity is $1.75\times10^{-16}$, and projected source stationarity is $1.34\times10^{-17}$. All source-width packet sizes and planned/actual work bounds pass the original setup-inclusive byte and work caps. The 390 earlier control summary rows and 110 original fixed joint candidates remain unchanged. The verifier independently rebuilds the six fixed retained policies selected across the caps, charging all local basis updates and just one final factor/upload.

All 48 tests pass. The new tests check preservation under large response-scale changes, an independent reduced KKT solve through local and direction updates, the equivalence and lower cost of a fixed single-upload schedule, and hard-case caps. The legacy diagnostic still reproduces all 105 original fits and 375 decisions exactly. A second full run reproduces the five raw and two derived numerical CSVs byte for byte. Manifests contain code revisions, clean states, configuration hashes and output hashes; the verification record also hashes its script and derived outputs.

Byte-identical replay was checked in the listed Windows environment. Different BLAS builds or platforms can change roundoff and saved residual digits. The audit deliberately rejects changed control CSVs; investigate the environment before replacing checked references. Numerical nesting and conservation checks retain their explicit tolerances.

| Checked artifact | Contents |
| --- | --- |
| [Fits](../examples/poisson_2d_hard_joint_retained_pcg_fits.csv) | 105 final fits, widths, costs and residuals |
| [Original fixed candidates](../examples/poisson_2d_hard_joint_retained_pcg_fixed.csv) | The unchanged 110 fixed joint candidates |
| [Fixed retained candidates](../examples/poisson_2d_hard_joint_retained_pcg_retained_fixed.csv) | 110 prescheduled, single-upload retained candidates |
| [Summary](../examples/poisson_2d_hard_joint_retained_pcg_summary.csv) | 480 rows including all old controls and new fixed retained selections |
| [Decisions](../examples/poisson_2d_hard_joint_retained_pcg_decisions.csv) | 415 recorded decisions with probe and cumulative costs |
| [Comparison](../examples/poisson_2d_hard_joint_retained_pcg_comparison.csv) | All 21 feasible adaptive comparisons |
| [Checkpoint audit](../examples/poisson_2d_hard_joint_retained_pcg_checkpoints.csv) | 310 replayed checkpoints with objective/error changes, containment and costs |
| [Manifest](../examples/poisson_2d_hard_joint_retained_pcg_manifest.json) and [verification](../examples/poisson_2d_hard_joint_retained_pcg_verification.json) | Provenance, checksums and audit totals |

## Next separate experiment

Retained basis ordering offers a concrete reuse opportunity. In exact arithmetic, appending basis columns leaves the previous leading Cholesky block and leading whitened response/load rows unchanged. A future protocol could cache those rows and transmit only new ones, with versioned messages, replay checks and paid incremental factorization. The current experiment still refreshes the full factor at every checkpoint. Any reuse experiment must price its bookkeeping and preserve the full constrained solution. Batching local updates before communicating is another separate control. Neither option is implemented or claimed to improve accuracy here. Independent physical-task validation remains required.
