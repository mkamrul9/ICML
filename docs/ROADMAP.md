# Research roadmap

The project studies a trade-off in one setting first: how regional sites doing inverse PDE reconstruction divide a fixed budget between improving their local solutions and exchanging interface information. The [literature review](LITERATURE.md) and [problem definition](RESEARCH_GAP.md) record the rationale and the closest alternatives. Durations below are planning estimates in working days.

| Order and estimate | Work and output | Evidence to continue |
| --- | --- | --- |
| 0 · Completed | Repository, documented search and gap assessment, reproduction guide, and executable two-strip interface diagnostic. | Coworker can re-run the diagnostic locally and trace each proposed claim to the relevant prior work. |
| 1 · Completed | [Equation comparison](EQUATION_COMPARISON.md) covers the closest estimators, inverse models and exchange rules. Keep the candidate centered on the joint cost of two error sources in the inverse saddle system. | The distinction justifies an exact prototype. A publication claim still requires a computable and useful new estimate or policy. |
| 2 · Completed for straight interfaces | [The 1D references](POISSON_BASELINES.md) recover known sources. [The 2D references](POISSON_2D.md) add a material jump, multiple source modes, and a 23-degree-of-freedom interface. Both include noisy and sensor-imbalanced cases. | The pooled and full-interface fits agree to tolerance in both dimensions. The 2D interface reactions balance, and forward refinement is second order against the manufactured solution. |
| 3 · Numerical controls verified | [The fixed budget sweep](FIXED_BUDGETS_2D.md) varies precision, retained modes and local work. The [variable conductivity case](POISSON_2D_MODULATED.md) couples interface modes, and the [coefficient-informed basis](COEFFICIENT_PORTS_2D.md) provides a strong setup-aware comparator. Replication of FedPINN and adaptation to the same sensor access remain pending. | The controls separate local solve error from interface error. The coefficient-informed port recovers the full fixed-PDE optimum when it spans all six source responses. Test adaptive allocation where this fixed setup is too expensive or the PDE can change. |
| 4 · First adaptive trial complete | [The first controller](ADAPTIVE_2D.md) chooses local iterations or interface width using locally computed residual probes. It was evaluated at the same byte and modeled work caps as the fixed controls, with setup and repeated exchanges charged. | The fixed controls win on this benchmark. Before positioning adaptation as an improvement, test incremental transmissions and problems where local solves are expensive enough to justify probing. |
| 5 · 10–20 days | Stress-test across sensor and compute imbalance, coefficient contrast, region count and many trace modes. Run the same comparison with fixed-feature PINNs, then optional nonlinear local PINNs. Compile all outcomes, including unsuccessful cases and compute measurements. | Results hold on more than the simple diagnostic. Comparisons use the same data access, budget accounting and comparable tuning; uncertainty and failure regimes are visible. |
| 6 · 5–10 days | Write and audit the paper. Recreate tables and plots from a fresh checkout and hand the repo to a coworker for independent reproduction. Match claims to the proof or experiment and prepare supplementary files. | Coauthor can reproduce the principal figure and trace each claim to evidence. Submit when the proof, comparisons and artifact are ready. |

## Experiment protocol to freeze after Stage 3

| Role | Initial comparison |
| --- | --- |
| Pooled reference | Centralized numerical inverse solution to the same regularized problem. Add a centralized PINN for neural comparisons. Treat pooled access as a reference and disclose the extra data access. |
| Local reference | Independent regional models with a declared provisional artificial boundary condition. |
| Standard federation | Shared-model FedAvg/FedPINN and one strong drift-aware or curvature-aware comparator where appropriate. Report trainable parameters and its message accounting. |
| Strong interface baseline | Full-trace classical Schur solver and tuned fixed-cadence interface solver. Add a delayed PECANN-style exchange for the neural comparison and identify any differences from the published method. |
| Limited interface budget | Fixed low-mode and magnitude-based truncation, a spectral or POD port, quantization where relevant, and independently tuned communication cadence and local solve tolerances. Include an offline error-balanced oracle if attainable. |
| Ablations | Same local models and initial conditions with adaptive bytes only, adaptive local solves only, and both. Run equal-byte and equal-local-work comparisons and count all setup and auxiliary messages. |

Use 1D for feasibility and diagnostics. Use 2D spatially variable material properties and sparse sensor observations as the main test. Start with two regions and add four and eight after the two-region reference is stable. Cross a balanced and a deliberately imbalanced sensor placement with low and high contrast and at least two noise levels. Use crossed or staged sweeps to fit the compute budget. Select budgets using development instances, then run a predeclared held-out set with at least five paired seeds where methods are stochastic. Add a public or realistic geometry if the synthetic tests support the claim. Burgers is optional because it changes the proof setting and addresses a different physical mechanism.

The primary result is global relative field error against bytes transmitted, at matched local work. Also report energy error, source reconstruction error or identifiability limits, held-out sensor RMSE, interface value and flux mismatch, total local iterations or residual evaluations, model size, total runtime and time or bytes to a declared accuracy target. Report per-seed data and paired differences, with uncertainty across held-out tasks. For sparse communication, count index, value, scale, version and per-message fields, transfers in both directions and setup traffic. Where the run is simulated, report encoded payload and local wall time, and reserve network latency or bandwidth claims for measured network experiments.

## Compute and venue

The diagnostic runs with standard-library Python on a CPU. Stage 2 should start locally. Measure training time and memory on the smallest neural experiment before scheduling the full sweep. Kaggle or another GPU runtime is optional and can use the same experiment entry point once the training environment is pinned.

ICML 2027 lists January 14, 2027 at 11:59 p.m. AoE for abstracts and January 22, 2027 at 11:59 p.m. AoE for papers. It suggests that authors create their OpenReview accounts by December 31, 2026 AoE. The estimates above make the 2027 main track a stretch for a new project with no prior implementation. Use the evidence milestones to decide when to submit, and confirm anonymization and artifact rules for the intended cycle. [ICML 2027 call for papers](https://icml.cc/Conferences/2027/CallForPapers).

## Decision log

| Date | Decision and rationale |
| --- | --- |
| 2026-12-22 | Begin with geographically partitioned inverse diffusion and known local conductivity. The regional data restriction gives a concrete use for federation, and an inverse source problem with a fixed basis gives an exact quadratic reference. |
| 2026-12-22 | Prioritize interface representation and local solve fidelity. Generic interface exchange, adaptive interface conditions and error balancing each have close antecedents documented in the review. |
| 2026-12-22 | Keep the current diagnostic independent of neural frameworks. Establish the sign conventions, energy weighting and payload unit with a small analytical case before committing to a training stack. |
| Stage 1–2 update | The inverse problem enforces flux by a multiplier, giving a generally indefinite interface Schur system. The 1D reference uses exact condensation and a pooled finite-element cross-check. The allocation claim now needs a practically computable stability estimate and a multi-mode 2D test. |
| 2D update | The complete interface Schur solve matches the pooled fit in all configured runs. Use this as the reference for fixed compression and approximate local solves, charging setup traffic, messages and local work. |
| Fixed budget update | Source-informed modes recover the exact fit with 528 bytes in the separable test. Preserve this strong control and test a geometry or coefficient field that couples modes before claiming that adaptive communication adds value. |
| Variable conductivity update | The full-interface solver matches the pooled fit at roundoff. With the same 528-byte source-mode policy, the median field difference to pooled is 0.894%. Additional local iterations approach that compression error. Keep binary32 and a basis derived from forward responses as comparison points for a future allocator. |
| Coefficient-informed fixed port update | At rank six, the response span recovers the pooled fit at 1,632 online bytes with 7,728 setup bytes. Very tight total caps still favor public sine bases. Use the setup-aware cap comparison as a baseline for studying adaptation. |
| Adaptive trial | Scored decisions chose both local refinement and more interface data, but repeated messages and probe overhead coincided with worse error than the best fixed controls at every tested cap. Keep this comparison as a reference before modifying the protocol. |
