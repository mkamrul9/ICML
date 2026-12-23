# Reusing transmitted factor rows

The [retained-direction method](JOINT_RETAINED_DIRECTIONS.md) keeps its old source basis as an unchanged prefix. This experiment uses that ordering to preserve old local factors and cached coordinator rows. Only newly appended whitened response/load rows are uploaded. The regional trace-data right-hand side is sent once per fit. Setup, the physical case, interface families, five noise seeds and the original 30 budget scenarios remain unchanged.

## Definition before evaluation

Write the retained reduced Hessian with old basis $W$ and new columns $V$. If the previous Cholesky factor is $L$, form

$$Q=(L^{-1}W^TAV)^T,\quad S=V^TAV-QQ^T,\quad R=\operatorname{chol}(S),$$
$$L_{new}=\begin{bmatrix}L&0\\Q&R\end{bmatrix},\quad
P_{add}=R^{-1}(V^TB-QP),\quad h_{add}=R^{-1}(V^Td_i-Qh).$$

Here $A,B,d_i$ are the local unreduced KKT blocks. The earlier $L$, $P$ and $h$ prefixes are copied unchanged. The coordinator retains them, applies $K\leftarrow K-P_{add}^TP_{add}$ and $b\leftarrow b-P_{add}^Th_{add}$, and solves the full trace/multiplier system. Its initial $K$ is the paid setup matrix; initial $b$ also receives each site's trace-data load. This is standard block factorization and low-rank updating. It is not a new mathematical principle.

Every fit starts with a fresh factor-row cache, even when setup is amortized over five fits. Sensor values change between noise realizations, so data-dependent factors are never reused across those fits. The coordinator still assembles a full dense interface KKT matrix, as in the preceding joint methods.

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
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_joint_rows.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_joint_rows.json --output-dir runs/joint_rows
python scripts/verify_joint_rows.py --output-dir runs/joint_rows
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux/macOS use `export OPENBLAS_NUM_THREADS=1`. The new configuration adds only `reuse_factor_rows: true` to the previous retained-direction settings. Output prefix is `poisson_2d_hard_joint_rows_pcg_`, with `fits`, `fixed`, `summary`, `decisions`, `retained_fixed`, `incremental_fixed` CSVs and a provenance manifest. The summary adds one fixed incremental selection for each original cap scenario. This remains a development experiment on one generated physical task, not independent task validation or neural training.
