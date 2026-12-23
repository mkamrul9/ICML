# Reusing transmitted factor rows

The [retained-direction method](JOINT_RETAINED_DIRECTIONS.md) keeps its old source basis as an unchanged prefix. This experiment uses that ordering to preserve old local factors and cached coordinator rows. Only newly appended whitened response/load rows are uploaded. The regional trace-data right-hand side is sent once per fit. Setup, the physical case, interface families, five noise seeds and the original 30 budget scenarios remain unchanged.

## Definition before evaluation

Write the retained reduced Hessian with old basis $W$ and new columns $V$. If the previous Cholesky factor is $L$, form

$$Q=(L^{-1}W^TAV)^T,\quad S=V^TAV-QQ^T,\quad R=\operatorname{chol}(S),$$
$$L_{new}=\begin{bmatrix}L&0\\Q&R\end{bmatrix},\quad
P_{add}=R^{-1}(V^TB-QP),\quad h_{add}=R^{-1}(V^Td_i-Qh).$$

Here $A,B,d_i$ are the local unreduced KKT blocks. The earlier $L$, $P$ and $h$ prefixes are copied unchanged. The coordinator retains them, applies $K\leftarrow K-P_{add}^TP_{add}$ and $b\leftarrow b-P_{add}^Th_{add}$, and solves the full trace/multiplier system. Its initial $K$ is the paid setup matrix; initial $b$ also receives each site's trace-data load. This is standard block factorization and low-rank updating. It is not a new mathematical principle.

Every fit starts with a fresh factor-row cache, even when setup is amortized over five fits. Sensor values change between noise realizations, so data-dependent factors are never reused across those fits. The coordinator still assembles a full dense interface KKT matrix, as in the preceding joint methods.

The local matrices and observation right-hand sides remain fixed within a fit. Changing conductivity, sensors or learned features would require invalidating or rebuilding the affected cache and charging those operations. The present protocol is not a reuse rule for changing neural features or nonlinear operators.

## Wire protocol and costs

Messages use binary64 values in network byte order. Each site receives an 8-byte command `(sequence:uint32, rank:uint16, steps:uint16)`. Its upload has an 8-byte header `(sequence:uint32, old_width:uint16, new_width:uint16)`, followed by the new rows, each consisting of $2q$ response values and one load value. Sequence zero also carries $q$ trace-data values. The reply has a 4-byte sequence header and $2q$ solution values. Empty row additions still pay command/header/reply costs. Probes include a 4-byte sequence prefix in both request and reply, adding 16 bytes across two sites compared with the earlier probes.

For $d$ added rows and $n=2q$, a site's checkpoint traffic is

$$20+8n+8d(n+1)+8q\,\mathbf{1}_{sequence=0}.$$

At $q=39$, the initial width-three checkpoint costs 5,704 bytes across two sites, 28 bytes more than the earlier full upload because of version bookkeeping. Later checkpoints send no old rows or repeated trace-data load. The cache validates sequence, width progression, site count, payload length and finite values before committing any update. Replies and probes check sequence as well. Sites and fit context are identified by their modeled channels; the sequence checks apply within one fit. The modeled transport is synchronous and ordered; packet-loss recovery, reconnection and asynchronous execution are not implemented.

The local arithmetic model retains all PCG and source-basis costs from the previous stage. For source size $m$, old width $a$, added width $d$ and $n=2q$, incremental factor formation costs

$$m^2d+mad+md^2+\frac{a(a-1)d}{2}+d^2a+
\frac{d(d-1)(d+1)}6+mdn+md+da(n+1)+\frac{d(d-1)(n+1)}2.$$

Recovery at width $k=a+d$ additionally costs $kn+k(k-1)/2+mk$. The controller uses conservative added-width bounds before doing an SVD or factor update. Setup and all probes are charged. Coordinator arithmetic, common finite-element preparation, memory copies and network framing keep the previous exclusions; no end-to-end speed or memory claim follows from this model.

The previous fixed controls, including single-upload retained PCG, are rerun unchanged. A new fixed incremental control preschedules local basis and block-factor updates, then sends just one final full packet and recovers its source once. It pays every local basis/factor update and its final recovery, plus setup and one command/upload/reply. Retrospective selection and maximum observed prices across the five seeds follow the prior development protocol. This gives fixed policies access to the same local factor reuse without charging unnecessary intermediate messages.

## Reproduce locally

From the repository root in the [pinned CPU environment](../requirements-poisson-2d.txt):

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_joint_rows.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_joint_rows.json --output-dir runs/joint_rows
python scripts/verify_joint_rows.py --output-dir runs/joint_rows
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux/macOS use `export OPENBLAS_NUM_THREADS=1`. The new configuration adds only `reuse_factor_rows: true` to the previous retained-direction settings. Output prefix is `poisson_2d_hard_joint_rows_pcg_`, with `fits`, `fixed`, `summary`, `decisions`, `retained_fixed`, `incremental_fixed` CSVs and a provenance manifest. The summary adds one fixed incremental selection for each original cap scenario. This remains a development experiment on one generated physical task, not independent task validation or neural training.

## Checked results

The implementation, costs and configuration were committed as `21667f5` before evaluation. A clean-tree CPU run on Windows with Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1 and one OpenBLAS thread took about 38 seconds, including recomputation of all controls and the additional fixed sweep. Benchmark wall time includes different comparison work between stages and should not be interpreted as deployment speed.

All 105 previously feasible fits remain feasible. Against the full-upload retained controller, 61 fits improve field error, 35 tie and nine worsen. Across the 21 feasible family/cap medians, 12 improve, seven tie and two worsen. Against the previous terminal-expansion controller the corresponding median counts are also 12/7/2. The cache is numerically transparent at a fixed update schedule; these accuracy changes arise because revised costs change which actions the controller can afford and select.

For five fits under a 150,000-byte total cap and six million modeled local products per fit before setup:

| Method | Total bytes including setup | Total modeled local products | Median field error to pooled |
| --- | ---: | ---: | ---: |
| Previous full-upload retained adaptive PCG | 101,040 | 14.16 million | 15.2616% |
| New factor-row adaptive PCG | 104,720 | 28.63 million | 4.5832% |
| Fixed retained PCG, one final upload | 91,260 | 25.66 million | 4.5832% |
| Fixed incremental PCG, one final upload | 91,260 | 25.61 million | 4.5832% |
| Previous fixed joint PCG | 53,340 | 21.03 million | 4.7217% |
| Fixed rank-12 Cholesky with full balance | 46,600 | 27.78 million | 0.03497% |

New adaptive physical-reference error is 4.7120% in this case. The new controller spends more of the computation allowance and reaches a richer retained space. A fixed schedule can reach the same solution with less traffic and work because it needs only one upload and recovery.

At five fits, 320,000 total bytes and 24 million products per fit, new public adaptive error is 2.9728% versus 4.3393% for full-upload retention; coefficient-informed adaptive error is 2.9646% versus 4.6076%. Their physical-reference errors are 3.2641% and 3.2179%. Previous fixed joint PCG reaches 2.8940% to pooled, the fixed incremental control reaches 3.2319%, and full fixed Cholesky matches pooled to roundoff. The direct control's physical-reference error remains 1.2395%.

Across all 21 feasible family/cap comparisons, the new adaptive controller beats previous fixed joint PCG in five, ties once and trails in 15. It beats each of the single-upload retained and incremental fixed controls in seven, ties four and trails in ten. It still trails the strongest earlier fully balanced fixed control in all 21. Thus row reuse improves the retained controller but does not establish overall superiority or a novel allocation result.

The two median regressions versus full-upload retention are public adaptive at a single-fit 160,000-byte/24-million-product cap (3.1006% to 3.1020%) and coefficient-informed adaptive at the five-fit 800,000-byte total/24-million-product-per-fit cap (2.9470% to 3.0141%). More affordable actions do not guarantee that the proxy chooses a better final estimate. Twenty-three accepted updates worsen field error while the fitted objective remains nonincreasing; none of the 130 accepted local updates worsens field error on this development case.

## Full-upload equivalence and traffic audit

The audit replays every one of the 530 decisions and 425 accepted checkpoints, including 320 updates. At each accepted checkpoint it independently regenerates the same source space, freshly factors it and uploads the full summary. The largest relative field difference between this independent full-upload solve and the cached solve is $1.07\times10^{-13}$; the largest source-coordinate difference, normalized by $\max(1,\|c_{full}\|)$, is $3.35\times10^{-12}$. The old local Cholesky, response and load prefixes and coordinator-cached rows agree exactly. All objectives are nonincreasing within the checked tolerance.

The largest full flux residual is $2.34\times10^{-16}$, the largest trace/projected-source stationarity residual across checkpoints is $1.62\times10^{-16}$, and the largest source-space containment error is $2.05\times10^{-15}$. The audit checks every command/header/reply byte, original setup-inclusive cap and prospective local work bound. All 420 earlier control summary rows and both earlier 110-candidate fixed sweeps are unchanged. It separately rebuilds the six fixed incremental policies selected across caps with only one final upload and recovery.

Across the 105 repeated development runs, 2,170 new factor rows are uploaded and 5,160 cached row uses avoid retransmission. On exactly those new schedules, legacy full uploads would consume 3,446,660 more bytes and 283,197,360 more modeled local products. These are summed descriptive ledger savings over repeated caps/noise, not independent samples or a total-cost reduction relative to an old controller that took fewer actions. Seventy of those hypothetical full-upload schedules would exceed the original cap. They are diagnostic counterfactuals, not eligible equal-budget baselines.

For example, at the representative five-fit cap and seed 11, the new online path uses 15,952 bytes and 5,564,980 products per fit after setup. The identical schedule with full uploads/full refactorization would use 28,476 bytes and 6,532,072 products and would not fit. This directly separates savings from changing the source approximation.

All 53 tests pass. New tests cover independent reduced KKT/full-upload equivalence, exact row-prefix preservation, zero-width and empty additions, malformed/stale packet rejection without cache mutation, a single-upload fixed incremental schedule, hard-case caps, and unchanged probe scores with their added sequence cost. The legacy diagnostic still exactly reproduces its 105 fits and 375 decisions. A second complete run reproduces all six raw and three derived numerical CSVs byte for byte. This replay was checked in the listed Windows environment; different BLAS builds/platforms can change roundoff and strict control CSV comparisons.

| Checked artifact | Contents |
| --- | --- |
| [Fits](../examples/poisson_2d_hard_joint_rows_pcg_fits.csv) | 105 final fits, source widths, costs and residuals |
| [Original fixed sweep](../examples/poisson_2d_hard_joint_rows_pcg_fixed.csv) and [retained fixed sweep](../examples/poisson_2d_hard_joint_rows_pcg_retained_fixed.csv) | The two unchanged 110-candidate controls |
| [Incremental fixed sweep](../examples/poisson_2d_hard_joint_rows_pcg_incremental_fixed.csv) | 110 new prescheduled single-upload controls with local factor reuse |
| [Summary](../examples/poisson_2d_hard_joint_rows_pcg_summary.csv) | 510 matched-cap summary rows |
| [Decisions](../examples/poisson_2d_hard_joint_rows_pcg_decisions.csv) | 530 decisions and paid costs |
| [Comparison](../examples/poisson_2d_hard_joint_rows_pcg_comparison.csv) | All 21 feasible adaptive comparisons and fixed baselines |
| [Checkpoint audit](../examples/poisson_2d_hard_joint_rows_pcg_checkpoints.csv) | Cached/full-upload agreement, transmitted widths and costs |
| [Same-path reuse ledger](../examples/poisson_2d_hard_joint_rows_pcg_reuse.csv) | Per-fit byte/work savings and hypothetical full-upload cap violations |
| [Manifest](../examples/poisson_2d_hard_joint_rows_pcg_manifest.json) and [verification](../examples/poisson_2d_hard_joint_rows_pcg_verification.json) | Code revisions, clean states, configuration/output hashes and audit counts |

## Remaining research decision

Source retention and factor-row reuse now have a correct budgeted implementation in the fixed linear inverse setting. The allocation proxies still lack a reconstruction-error certificate, and strong eligible fixed controls lead. Before adding further heuristics or claiming generalization, evaluate separate development/validation/test physical tasks and tune fixed policies only on validation data. A later batching or stopping study should distinguish reduction in fitted objective from physical accuracy and price its decision information. Cache reuse alone is an established numerical technique, not a standalone novelty claim.
