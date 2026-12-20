---
summary: "When to use BNGsim and when to use another tool, and tips on compilers, solvers, sensitivities, steady states, SSA vs. PSA, NFsim and RuleMonkey, and JAX."
---

# When to use BNGsim

| Task | BNGsim | Alternatives |
|---|---|---|
| Simulate an SBML or Antimony model | Yes (Antimony needs `bngsim[antimony]`) | libRoadRunner, Tellurium, COPASI, AMICI (ODEs only) |
| Simulate a BNGL model, network-based or network-free | Yes (needs `bngsim[bngl]` and Perl) | BioNetGen |
| Run many simulations (scans, batches, replicates) | Yes, on parallel threads | COPASI, AMICI |
| Forward sensitivity analysis | Yes | AMICI, libRoadRunner |
| Gradients over thousands of parameters | Yes, by splitting the forward sensitivities across cores; no adjoint method, [on purpose](features.md#what-bngsim-leaves-out-on-purpose) | AMICI (adjoint) |
| Parameterization, uncertainty quantification, model checking | Yes, through PyBNF, which reads and writes PEtab problems | COPASI, AMICI with pyPESTO |
| Models with delays, algebraic rules, or fast reactions | No, [on purpose](features.md#what-bngsim-leaves-out-on-purpose): 12 of the 1,083 curated BioModels with an SBML file use one. BNGsim refuses them rather than simulate a different system | Other tools |
| Graphical user interface | No | COPASI |
| ODEs written as a Python function | No | SciPy (`solve_ivp`), Diffrax |

Information about other tools comes from our inspection of their source code in
July and August 2026 (libRoadRunner 2.9.2, AMICI 1.0.1, COPASI 4.46, BioNetGen
2.9.3).

[Known limitations](about/limitations.md) lists what BNGsim refuses, where it
departs from other simulators on purpose, and where to find the open defects
that can give a wrong answer with no error. Before you rely on a result,
[check it](user-guide/checking.md).

## Tips

- **Compiler.** If a C compiler is available, BNGsim uses it automatically.
  Without one, a wheel install compiles in-process with the MIR JIT it carries,
  which makes somewhat slower code. A source build needs
  `-DBNGSIM_ENABLE_MIR=ON` for that.
- **Linear solver.** BNGsim picks a dense or sparse (KLU) solver for each
  model. To override, pass `force_dense_linear_solver=True` or
  `force_sparse_linear_solver=True` to `Simulator`.
- **Many parameters.** `sim.compute_all_sensitivities(..., n_workers=8)`
  divides the parameters among threads. On a cluster, give each process its
  own share of the parameters (`params=`) and put the columns back together.
  The forward sensitivities split by parameter, and an adjoint gradient does
  not, so with enough cores for each condition the forward gradient is the
  faster one in wall-clock time. You pay for it in core-hours, and an adjoint
  gradient can still run the conditions in parallel: on a problem with 4,088
  parameters, BNGsim needed more than about 64 cores a condition to be faster.
  [What BNGsim leaves out on purpose](features.md#what-bngsim-leaves-out-on-purpose)
  has the measurement.
- **Steady states.** Use `sim.steady_state()` instead of a long simulation. It
  tells you whether a steady state was reached (`ss.converged`). With
  `method="newton"`, BNGsim simulates first and then refines the result with
  KINSOL's Newton solver. Simulating first avoids convergence to an unstable
  steady state. `sim.steady_states()` searches for the other steady states,
  stable and unstable, by running Newton from many starts. It can miss one.
- **SSA vs. PSA.** Use PSA (`method="psa"`) when you care about means, not
  variances. It is much faster for models with large populations. Use SSA
  (`method="ssa"`) when fluctuations matter.
- **NFsim and RuleMonkey.** BNGsim includes two independent network-free
  simulators: RuleMonkey (`method="rm"`), first published in 2010 and recently
  rewritten, and NFsim (`method="nf"`). Network-free results are otherwise hard
  to check, so compare the two.
- **BNGsim's NFsim vs. standalone NFsim.** BNGsim's NFsim has bug fixes, and it
  refuses models that standalone NFsim simulates incorrectly without warning.
  It also skips process launch and model parsing on each run.
  `nfsim_v1143_compat=True` reproduces NFsim 1.14.3 trajectories.
- **JAX.** To differentiate through a simulation in a JAX workflow, use
  `bngsim.jax.differentiable_solve` (`bngsim[jax]`).
