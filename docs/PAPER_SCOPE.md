# Paper scope, working title and achievement checks

The [independent-task evaluation](INDEPENDENT_CASES.md) is now complete: four new development, eight validation and twenty held-out test tasks, with five noises each. At the prespecified primary cap, adaptive mean physical error is 16.21% versus 1.94% for the frozen validation-selected fixed comparator. The fixed comparator wins all twenty tasks; the paired error-difference interval is [10.82, 18.36] percentage points in its favor. The primary adaptive-advantage criterion fails. This supersedes single-case performance interpretations below.

The latest [factor-row reuse experiment](JOINT_FACTOR_ROWS.md) sends only new rows from retained source spaces and updates local factors incrementally. Cached and full-upload solves agree to numerical tolerance. Relative to full-upload retention, 12 of 21 feasible development medians improve, seven tie and two worsen. It beats fixed joint PCG in five comparisons but trails the strongest eligible balanced fixed control in all 21. Correctness and monotonic fitted objectives remain separate from a demonstrated overall allocation advantage. The [terminal guard](JOINT_TERMINAL_EXPANSION.md) and [retained-direction stage](JOINT_RETAINED_DIRECTIONS.md) remain reproducible controls.

The [full-text joint-method review](JOINT_METHOD_REVIEW.md) narrows the candidate contribution further: inverse boundary-error analysis, joint parameter/boundary estimation and conservation-constrained reduction already exist. Our present joint solver is a correctness reference. An original allocation result remains unestablished. The [plain-language guide](PLAIN_LANGUAGE.md) explains the application, current synthetic evidence and target.

Proposed working title is **Flux-Constrained Inverse Learning under Communication and Computation Budgets**.

The original topic heading was *federated learning as domain decomposition*. The repository heading, *Communication budgets for federated PDE reconstruction*, names the project. The proposed paper title reflects the current inverse problem and measured budgets. The title remains provisional while the contribution is established.

## Title and novelty check

On 23 December 2026, exact-phrase web searches for the proposed title and a shorter alternative, *Budgeted Interface Coordination*, returned unrelated results and no identified exact-title match. A broader search combined flux constraints, inverse learning and communication budgets. An academic full-text search also checked the topic. This is a record of the indexed search results at that date, with incomplete coverage of unpublished and unindexed work.

| Check | Query or comparison | Result and implication |
| --- | --- | --- |
| Exact candidate title | `"Flux-Constrained Inverse Learning under Communication and Computation Budgets"` | No matching paper title identified among the returned results. The wording is a usable provisional title. |
| Short alternative | `"Budgeted Interface Coordination" inverse` | No matching research title identified among returned results. |
| Related terminology | `"flux-constrained" "inverse" "communication"` and academic search for flux-constrained inverse learning with communication/computation budgets | No exact-title collision identified. Closest scientific methods are assessed through their equations and assumptions. |
| Original broad topic | `"federated learning as domain decomposition"` | Searches reveal established connections among federation, splitting and regional PDE solvers. A broad connection alone does not establish our contribution. |
| Method originality | Compare the 30-paper matrix, especially PECANN, inverse DDM, optimal ports, error balancing and inexact federated optimization | The component methods have substantial precedent. A distinct allocation result or failure characterization still needs evidence. |

The title search supports provisional wording. Novelty must be judged from the actual assumptions, equations, algorithm and results. The [expanded review](LITERATURE.md) and [equation comparison](EQUATION_COMPARISON.md) are the evidence trail.

## Identified problem

Regional organizations observe a shared physical system at different sensor locations. They seek the global temperature or concentration field and the unknown regional sources driving it. Raw observations stay at each site under our data-sharing assumption. Sites exchange permitted derived interface quantities.

Our initial setting is steady diffusion with known conductivity,

$$
-\nabla\cdot(a_i\nabla u_i)=f_i
$$

in each region. Unknown source coefficients determine $f_i$. The field must share an interface trace and balance outward flux across the interface. The regularized inverse fit minimizes sensor misfit plus source regularization.

Finite local work leaves an inaccurate inverse fit. Restricted interface information can also distort the global reconstruction. Spending more on one does not necessarily repair the other. The joint question is how a regional solver should allocate a fixed communication and computation budget to improve the same physical inverse estimate.

The latest experiments exposed a concrete additional problem. Correcting only the interface trace can restore flux balance while increasing field error because the source estimates are held fixed. Joint source fitting addresses this failure within a chosen local source space. Deciding how to improve that space economically remains the allocation problem.

## Intended achievement

The candidate research objective is to build a rule using locally available residual information that chooses between additional local solution work and more informative coupling messages, while preserving physical balance and satisfying both caps. Its value must be measured against strong alternatives with the same information access.

| Objective | Evidence required | Current evidence |
| --- | --- | --- |
| Recover the intended inverse reference | The full solver matches pooled field and objective to declared numerical tolerances | Verified for the implemented Poisson references. The complete-source joint check matched the hard-case pooled field at about $2.92\times10^{-13}$ relative error. |
| Preserve physical balance under approximate local work | Evaluate the original full-interface weak reaction, including omitted directions, for every reported fit | All 105 feasible adaptive joint fits have full flux residual below $7\times10^{-16}$. Projected-only balance in earlier variants leaves a full residual. |
| Respect the original allowed costs | Count setup, local work, probes, uploads, commands and replies, including failed or unused decisions where applicable | Current modeled local products and encoded bytes are checked at all reported feasible caps. Measured total latency and coordinator work remain additional evaluation needs. |
| Improve allocation over strong controls | Better reconstruction at the same caps than validation-tuned fixed ports, independent local stopping and strong direct controls where affordable | The held-out primary comparison fails: the validation-selected fixed Cholesky policy wins all twenty test tasks, with 1.94% mean physical error versus 16.21% adaptive. Adaptive improves on the separately tuned fixed joint PCG control on eighteen tasks, but this does not establish an advantage over strong fixed methods. |
| Establish a scientific distinction | A new useful inverse-error estimate, a consequence of the information restriction, or a supported limitation distinct from existing results | Existing KKT identities and the joint Galerkin minimization establish correctness. A novel allocation theorem or advantage remains open. |
| Show relevance to scientific learning | Compare matched regional fixed-feature or PINN fits and federated/interface neural baselines when making neural claims | Current evidence concerns numerical source reconstruction. Neural experiments remain a later stage. |
| Generalize beyond development cases | Select parameters on development/validation tasks, then evaluate new sources, coefficients, sensor layouts and region counts | Separate task sets are now implemented and evaluated in the independent-case study. Generalization of a performance advantage is not established; the primary comparison favors the fixed control. Geometry, region-count and neural generalization remain untested. |

## Information and computation assumptions to resolve

The original [hypothesis](RESEARCH_GAP.md) seeks a decision rule that does not require access to pooled sensors, an exact global solution or an assembled dense global interface operator. The implemented joint control assembles and solves a full interface KKT matrix at the coordinator from paid regional factors. Its local source bases and source coefficients remain at the sites, and pooled fields are used only for evaluation.

Consequently the joint control supplies a conservative numerical reference with a declared information model. A final method claiming the original operator restriction must avoid relying on that full assembly. If the intended method keeps full assembly, revise the hypothesis explicitly and compare alternatives with the same coordinator access. The current local-work proxy excludes coordinator arithmetic and common finite-element preparation. End-to-end claims require measured or modeled costs for those operations as well.

## Proposed evaluation before claiming success

These are proposed research criteria to freeze before the final test results are examined.

1. **Correctness and conservation.** Retain the exact-control relative field tolerance of $10^{-9}$ against pooled and the full weak flux tolerance of $10^{-10}$ on the current discretization. Report failures and residual scaling when the PDE or mesh changes. Require zero cap violations.
2. **Matched comparisons.** Tune fixed ranks, iteration counts and controller settings on validation cases. Include public and coefficient-informed ports, independent residual-based local stopping, a randomized reduction control where applicable, and Cholesky whenever it fits. For neural claims, add FedPINN and an interface method such as PECANN with the same sensor access.
3. **Task separation.** Plan an initial held-out collection of at least 20 physical tasks with new source, coefficient or sensor-layout seeds and five paired noise realizations per task. Use a pilot to assess variability before freezing the final test size. Keep training/development, validation and test tasks distinct.
4. **Primary outcome.** Compare relative field error to the physical reference at matched total bytes and computation. Also report field error to pooled, source error, held-out sensor RMSE, full flux, setup amortization and wall time. The current field-to-pooled diagnostic measures optimization agreement and can differ from physical accuracy.
5. **Evidence of an allocation benefit.** Compute paired task-level error differences against the strongest eligible validation-selected baseline and report a 95% uncertainty interval, keeping noise repetitions within their task. A positive claim requires the interval to support improvement and an effect large enough to justify the method's overhead. Choose that practical effect threshold before the final test, using the pilot and application needs.
6. **Ablations and failure cases.** Compare the complete controller with fixed decisions, local-only adaptation, message-only adaptation, and joint fitting at identical ranks and iterations. Test contrast, sensor imbalance, weak source identifiability, tighter caps and more regions.
7. **Independent reproduction.** A coworker should reproduce the principal results from a fresh checkout with pinned dependencies, recorded configurations and the exact source commit. Check that the paper's tables match the saved outputs.

The implementation passes numerical correctness, flux and modeled cap checks on the independent cohort. The defined in-family evaluation is complete, and the primary performance criterion is not met. Broader geometry, region-count and model-class validation remains future work. These criteria assess our stated research claim. Conference acceptance remains a separate peer-review decision.
