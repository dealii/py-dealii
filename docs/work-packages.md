# Parallel work packages

[Plan](plan.md) · [Contracts](contracts.md) · [Verification](verification.md)

**Status — unassigned, planning only.** Each row below describes a future unit of work. The proposed source directories do not exist yet. The coordinator can assign several packages to one person or agent when capacity is limited. Each package has one accountable owner.

## Before parallel development

The first review should resolve D1–D5 in the [project plan](plan.md). Walk through the Poisson and hyperelastic examples, then trace one quadrature point of the asymmetric fixture across all components. Confirm argument numbering, layout, weights, sign of the residual, identity of discrete fields and the meaning of raw assembly.

The coordinator records the decisions, a baseline revision and the package assignments. After implementation is authorized, **P00** creates the shared build and test skeleton, extension registration points and a versioned fixture specification. It must include one reference manifest, one malformed manifest, expected results for the asymmetric fixture and a minimal test double for the point function. Require clean installation of the skeleton and a checked fixture round trip before splitting work.

## Ownership and dependencies

Dependencies refer to accepted interfaces on the shared baseline. A package may prototype against a frozen fixture while another owner completes the producer. Integration requires the real producer.

| ID | Owner role and exclusive paths | Prerequisites | Deliverable and exit test |
| --- | --- | --- | --- |
| P00 | Coordinator · root build files, `cmake/`, `.github/`, `spec/`, `tests/fixtures/`, package exports, extension registration | M0 | Build skeleton, test discovery, fixture schema and forward declarations. Two minimal readers validate the same fixture in Python and C++. |
| P01 | Python frontend · `python/dealii/model/`, `tests/model/` | P00 | Domains, element descriptors, spaces, functions and constants. Both example forms support UFL analysis and differentiation using placeholder native handles. Test identity and lifetime. |
| P02 | Form analysis · `python/dealii/forms/`, `tests/forms/` | P00 | UFL normalization, terminal metadata and rank-aware factorization. Compare coefficient arrays with independent substitution, including rectangular blocks. |
| P03 | JIT · `python/dealii/jit/`, `tests/jit/` | P00 | Generate C++ from fixture graphs, compile, cache and load. Demonstrate invalidation, recovery after failure and race-free first use. |
| P04 | Native discretization · `cpp/discretization/`, `tests/discretization/` | P00 | Mesh, mapping, spaces, DoFs, markers, constraints and native bindings. Check Q1/Q2 counts, component ordering and nonzero data. |
| P05 | Independent references · `tests/reference/` | P00 | Closed-form point values, independent C++ cell integrals and manufactured solutions. Confirm that a transposed fixture fails. Avoid production form lowering and contraction helpers. |
| P06 | Kernel integration · `cpp/kernel/`, `python/dealii/binding/`, `tests/kernel/` | P01–P03 and P04 handles | Bind actual operands to ordered native inputs. Validate versions, sizes and object lifetimes. Compile a real UFL form and compare the loaded kernel with P05. |
| P07 | Assembled runtime · `cpp/assembly/`, `tests/assembly/` | P04 and P00 fixture, then P06 | Rank 0–2 FEValues assembly and joint constrained system. Compare local tensors, raw outputs and free systems with P05. |
| P08 | Linear solve · `cpp/linear/`, `python/dealii/linear/`, `tests/linear/` | P04, P06, P07 | Connect the user-facing variational solve to serial algebra. Validate nonzero lifting, residual diagnostics and convergence. |
| P09 | Nonlinear solve · `cpp/nonlinear/`, `python/dealii/nonlinear/`, `tests/nonlinear/` | P08 and vector support in P01–P07 | Hyperelastic equilibrium, automatic or explicit tangent, consistent constraints and step control. Pass variation, patch and invalid-state tests. |
| P10 | Operator action · `cpp/action/`, `tests/action/` | P06, P07 for scalar action, P09 for final nonlinear comparison | First integrate the directional form via FEValues. Then use MatrixFree. Verify equality on free DoFs and handle partial SIMD batches. |
| P11 | Examples and distribution · `examples/`, `docs/tutorials/`, `tests/installation/` | P08 for Poisson, P09 for elasticity, P10 for action | Run examples from an installed package outside the checkout. Publish a tested support table and reproducible benchmark protocol for review. |

The coordinator owns the thin public dispatcher, package-level exports, build registration and shared fixtures. Component owners supply isolated registration functions, tests and a short integration note. The owner of P05 reviews numerical comparisons independently of the producer. A package that requires changes to another owner's files first proposes the change and its failing example to that owner.

## Suggested schedule

| Wave | Concurrent assignments | Integration checkpoint |
| --- | --- | --- |
| 0 | Coordinator leads M0 review, then P00 after authorization | Publish a common revision and freeze the first fixture version |
| 1 | P01, P02, P03, P04, P05 independently | Review a scalar form, an asymmetric contraction, a compiled fixture and native DoF counts |
| 2 | P06 combines frontend, native handles and compiler. P07 starts with a point-function double. P05 prepares distorted cells. | Replace the double with the compiled kernel and close M1 |
| 3 | P08 solves Poisson. P01–P04 and P06–P07 extend their own paths for vector fields and nonlinear forms. P10 starts scalar action. | Close M2 independently of vector work |
| 4 | P09 integrates Newton. P05 checks variations. P10 exercises vector action. P11 packages Poisson. | Close M3 with the installed nonlinear example |
| 5 | P10 compares all actions. P11 validates installation and performance. Coordinator checks dependencies and release questions. | Close M4, then review M5 separately |

With three implementation slots, begin with P01, P03 and P04. After P01 provides a sample form, move that slot to P02. Schedule P05 before accepting the first integrated numerical result. Keep the coordinator responsible for integration and review throughout.

## Working agreement

- Start every package from a named baseline commit. Give each worker a separate Git worktree, virtual environment, build directory and test output path. Keep reference installations read-only. Check the allocated resources before parallel builds and share the CPU and memory budget.
- Use the repository's contribution policy and personal forks for topic branches. Rebase dependent work onto the accepted predecessor. No worker should update another worker's branch or publish a merge as part of a handoff.
- Freeze interfaces for each wave. A proposed change must identify affected consumers, provide a new fixture and describe compatibility. The coordinator updates the shared specification first. Producers and consumers then move to the same revision.
- Keep production paths independent of test doubles. At integration, run both component tests and the first end-to-end example that uses the changed contract. Record whether tests ran against a fixture or the actual dependency.
- Keep private machine names, user paths, credentials and ephemeral build locations out of tracked project documentation. Record local execution details in the working session.

## Assignment and handoff template

Copy this into a future work item and fill in the values before assigning it.

```text
Package ID and goal
Owner and independent reviewer
Baseline commit and fixture version
Permitted paths and shared files requiring coordination
Required producers and downstream consumers
Smallest runnable example and independent expected result
Tests, versions, tolerances and resource budget
Out-of-scope changes and open design questions
```

At handoff, add the commit, changed paths, commands, observed results, skipped configurations, remaining risks and the next consumer to notify. Report local tests and hosted CI separately. A completed component test is evidence for its own package. Closing a milestone also requires the integrated checks in the verification plan.
