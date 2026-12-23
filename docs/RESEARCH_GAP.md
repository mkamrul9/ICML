# Problem and candidate research gap

The subsequent [independent-task study](INDEPENDENT_CASES.md) freezes settings on eight validation tasks and evaluates twenty test tasks. Its primary result favors a fixed Cholesky control on all twenty tasks, with mean physical errors 1.94% fixed versus 16.21% adaptive at equal allowed caps including setup. The remaining allocation hypothesis is unsupported by this held-out assessment. Further changes must be developed outside the reported test set and assessed on fresh held-out cases.

The [full-text joint-method review](JOINT_METHOD_REVIEW.md) supersedes any broader novelty interpretation below. Existing methods already connect boundary errors with inverse source errors, jointly estimate physical parameters and reduced boundary coordinates, and enforce conservation in reduced optimization. The remaining conditional gap concerns inexpensive locally available action ranking under paid byte/work caps, with full conservation and declared coordinator access. Its benefit is currently unproven.

## Setting

Reconstruct a steady temperature or concentration field from sparse interior observations. Neighboring organizations hold measurements for disjoint regions. Their shared interface locations and the external boundary condition are public. Site i knows its local positive diffusion coefficient a_i and its own sensor coordinates and measurements. It can evaluate local PDE residuals and compute outgoing normal fluxes, while its sensor records, source coefficients and model weights stay local for interface-only methods. Treat the allowed transmission of traces and derived scalar summaries as a data-handling assumption. Formal privacy is a separate research question.

Begin with -div(a_i grad u_i) = f_i in region i and a finite basis for the unknown f_i. Measure u_i at local sensor points with controlled noise. Use known boundary conditions and enforce a shared value trace and balance of outward fluxes across each internal interface. Start with a quadratic regularized inverse objective with a fixed known coefficient and a convex local solver. Record the rank or conditioning of the sensor-to-source map. Measure error to both the optimum of the regularized problem and the physical ground truth. Sparse measurements can make several sources observationally indistinguishable even when a regularizer selects one.

The initial protocol assumes synchronous clients and one shared interface basis per edge. The baseline estimates the field and local sources on their native regions. It is a useful global solution if the assembled field accurately predicts held-out observations and respects interface physics.

## Hypothesis

**At a fixed byte budget and a fixed local work budget, a rule that chooses between improving local solves and refining transmitted interface messages using separate estimates of their errors can reduce held-out reconstruction error compared with tuned fixed policies.** The rule should use quantities available to the sites without access to pooled sensors, the exact global solution, or an assembled dense interface operator.

The hypothesized gain comes from two regimes. A site with an inaccurate local fit can produce a poor flux estimate despite a high-resolution message. A well-solved site can still give its neighbor poor boundary information when the message omits an important mode. A controller should behave differently in these regimes. Spatial proximity, interface agreement and good local training loss each leave open the possibility of poor estimation of the unknown source.

| Candidate claim | Status | Evidence needed |
| --- | --- | --- |
| Federated PINNs or Schwarz-PINNs are new | Rejected | FedSciML, DeepDDM and Schwarz PINNs already cover the foundations. |
| Choose interface conditions or delay exchanges | Rejected as a standalone contribution | METALIC, CoPINN and PECANN cover these mechanisms. |
| Compress boundary information or balance two sources of error | Rejected as a standalone contribution | Port reduction with estimation and finite-element domain decomposition error balancing already cover these ideas. |
| Geometry alone gives a FedAvg client-drift bound | Deprioritized | SCAFFOLD studies gradient dissimilarity. Any version would need assumptions tying the data distributions and loss gradients to geometry, with a counterexample when those assumptions fail. |
| A locally computable, costed allocation rule for inverse learning with compressed interface messages and heterogeneous approximate solves | Candidate | A genuine information constraint, a bound or failure characterization covering it, and an advantage over matched port reduction, delayed communication and inexact-solve policies. |

## Technical target and failure tests

1. Derive a reference identity for the discretized quadratic problem. Let x denote all local variables and t the interface coefficients. For a positive definite Hessian with local block A, cross block B and interface block C, elimination gives S = C - Bᵀ A⁻¹ B. For a candidate (x, t), write r_x and r_t for its objective gradients. The squared Hessian error to the optimum equals r_xᵀ A⁻¹ r_x plus (r_t - Bᵀ A⁻¹ r_x)ᵀ S⁻¹ (r_t - Bᵀ A⁻¹ r_x). This follows from block elimination and serves as an oracle check. It is standard algebra and assumes an appropriate positive definite regularization or restriction.
2. Replace the oracle quantities with usable information. Investigate one inexpensive option first, such as an edge-local diagonal bound or cached spectral estimate plus per-site residual certificates. Include errors from compressed messages and local solves in the same stated norm. Log inference compute, basis construction, setup probes, estimates and broadcasts. A bound to the regularized optimum needs an additional stability or noise argument to become a bound to the true field.
3. Compare the derivation with the separated estimates of Rey et al., optimal port estimators, and inverse domain decomposition. Identify which term or information restriction changes the result. If an existing method yields the same rule and result under the same assumptions, drop the novelty claim and test a sharper question about identifiability or limits of compression. [Separated error bounds](https://arxiv.org/abs/1312.4505), [port error estimation](https://arxiv.org/abs/1808.02946), [linear inverse domain decomposition](https://doi.org/10.3934/ipi.2015.9.163).
4. Try to falsify the rule on asymmetric conditioning, uneven sensors and varying material contrast, including a case with weakly identifiable sources and a simple homogeneous control. If a fixed policy or a strong reduced-port solver achieves the same trade-off, report that result. Establish accuracy at equal bytes and work on held-out instances before testing broader settings.
5. Transfer to local PINNs only after the convex comparison is informative. Separate discretization/model approximation error from optimizer error. Show how any diagnostic is estimated in practice. A proof for convex fixed features should be stated for that model, with nonlinear training treated as empirical evidence unless a separate proof is established.

The [equation comparison](EQUATION_COMPARISON.md) refines this target for a flux-constrained inverse problem. Its condensed KKT system is indefinite, so the SPD identity above is a reference for alternate parametrizations, outside the saddle system itself. The [1D Poisson baselines](POISSON_BASELINES.md) solve the first inverse case exactly. The two-strip diagnostic checks how energy weights change which modes to send when the exact trace is available. Estimation, budget allocation and PINNs remain research milestones in [the roadmap](ROADMAP.md).

## Current evidence and scope

The [30-work review](LITERATURE.md) confirms direct precedents for the component methods. Current experiments have verified pooled/full-interface agreement, charged setup and online traffic, and implemented both trace correction and joint source fitting. Joint fitting restores full flux balance while allowing source updates. The adaptive joint method still trails the strongest fully balanced fixed control in every feasible comparison in the current hard-case sweep.

The joint numerical control assembles a full interface KKT operator at the coordinator from communicated factors. This differs from the original hypothesis's restriction on requiring an assembled dense interface operator. A final allocation claim must explicitly retain or revise that restriction and use comparators with the same access. Locally retained sensor records alone do not establish a formal privacy guarantee.

The [paper scope](PAPER_SCOPE.md) gives the provisional title, measurable objectives, current achievements and proposed held-out evaluation criteria. The novel allocation estimate, performance advantage and neural transfer remain open research targets.
