---
summary: "What BNGsim does: formats, methods, analyses, results and interchange; what sets it apart; its engines; and the tools that use it."
---

# What BNGsim does

| | |
|---|---|
| **Model formats** | SBML and Antimony; BNGL, through BNG2.pl; BioNetGen's `.net` networks. The network-free methods read the XML that BioNetGen writes, passed as `xml_path` |
| **Methods** | ODE integration (SUNDIALS CVODE, with a dense or a sparse KLU linear solver); exact stochastic simulation (`ssa`); the partial-scaling approximation (`psa`); network-free simulation with NFsim (`nf`) and RuleMonkey (`rm`) |
| **Analyses** | forward sensitivities to parameters and to initial conditions, including through events (CVODES); Fisher information; steady states, with their sensitivities; conservation laws; parameter scans |
| **Running** | thread-parallel batches (`run_batch`) and replicates with the GIL released; stepwise runs (`run_until`) with state changes between steps; stop conditions; a wall-clock limit on runs, batches and scans; a BNGL file's own actions (`run_bngl`) |
| **Results** | NumPy arrays, with access by observable name; pandas, xarray and HDF5 through extras |
| **Interchange** | `.net` to and from SBML; SBML to compartmental BNGL; SED-ML protocols; COMBINE (`.omex`) archives. A conversion can be validated by a round-trip ladder, which is a check and not a proof ([interchange](https://bngsim.readthedocs.io/en/latest/user-guide/interchange.html)) |

## What BNGsim leaves out on purpose

BNGsim covers what models in practice need, and leaves out what few of them
need. Each choice below was measured. None of them is a defect; the
[known limitations](about/limitations.md) are a separate list.

**Adjoint sensitivity analysis.** For a gradient over many parameters, BNGsim
splits the forward sensitivities by parameter across cores. An adjoint
gradient cannot be split that way. The
[gradient study](https://github.com/lanl/bngsim-benchmarks/pull/204) in
bngsim-benchmarks measured the trade on the model of a published fitting
problem (Fröhlich et al., 2018, Cell Systems; 1,396 species): a gradient over
4,088 of its parameters, at 10 of its conditions, of a synthetic time-course
objective. Split over 1,024 cores (38 nodes, timed as separate jobs), BNGsim's
forward gradient came to 12.8 s, 13 times less wall-clock time than the
168.5 s of AMICI's adjoint gradient on one core, and the two gradients agreed
to about 1e-8. With the ten conditions run in parallel as well, it came to
1.5 s on 10,240 cores, against 20 s for the adjoint on 10 cores. The speed is
bought with hardware and electricity: the split gradient used about 10,700
core-seconds and the adjoint about 170, and on a single core the adjoint is the
cheaper method from about 75 parameters up
([the single-core sweep](https://github.com/lanl/bngsim-benchmarks/issues/67)).
Both methods also run a fit's conditions in parallel. A condition is a
separate simulation, such as one cell line under one drug; the measurement
times within one simulation are not separate, and an adjoint handles all of
them in one backward solve. So what decides wall-clock time is whether there
are cores to spare after one for each condition. The adjoint cannot use them;
the split forward gradient turns them into speed, at a cost in core-seconds
that grows with the number of parameters. With few conditions and many cores,
as in the study, the split gradient is faster. With more conditions than
cores, every core is busy either way and the method with less total work is
faster, which over many parameters is the adjoint. Where the line falls
depends on the model, the number of parameters, and whether the conditions are
time courses or steady states; the study measured one case, and a fit of the
whole Fröhlich problem, whose 9,169 conditions are steady states, has not been
timed. For a fit with few conditions, on an institutional cluster, the trade
is an easy one. On one machine, `compute_all_sensitivities(n_workers=...)` splits the parameters among
threads; across machines, give each process its share of the parameters with
`params=`.

**Delays, algebraic rules, fast reactions and qualitative models.** BNGsim
integrates ordinary differential equations or runs stochastic simulations, and
these four need something else. A `delay()` term makes a delay-differential
equation. An algebraic rule adds a constraint that the state must satisfy at
every instant, which makes the system differential-algebraic. A reaction marked
fast is assumed to be always at equilibrium, which is the same kind of
constraint. SBML's qual package describes logical models, such as Boolean gene
networks, with no rates to integrate. BNGsim refuses a model that uses one of
these rather than simulate a different system. Few curated models use them. Of
the 1,096 manually curated models in BioModels on 20 December 2026, we read
the SBML files of 1,083 (12 have no SBML file, and BioModels' server timed out
on every request for one). Of
these, 7 use `delay()`, none has an algebraic rule, 5 have a fast reaction and
3 require the qual package: 15 models (1.4%) in all. Delayed events, which 47
of them use, are supported. The
[census](https://github.com/lanl/bngsim-benchmarks/tree/main/census/biomodels/2026-12-20)
lists every model and what was found in it.

## Engines

BNGsim's engines are written in C++. ODE integration and steady-state solving
use CVODE and KINSOL from SUNDIALS. Stochastic simulation uses BNGsim's own SSA
and PSA. Network-free simulation uses NFsim and RuleMonkey.

## Who uses it

[PyBioNetGen](https://github.com/RuleWorld/PyBioNetGen) and
[PyBNF](https://github.com/lanl/PyBNF) use BNGsim. PyBNF uses it for
parameterization, uncertainty quantification, and model checking
([guide](user-guide/pybnf.md)). [PySB](https://pysb.org) models run on BNGsim
through `bngsim.pysb` ([guide](user-guide/pysb.md)).

## What sets it apart

- **One library for deterministic, stochastic and network-free simulation.** A
  model loaded once can be integrated, run stochastically and solved for its
  steady state through one API, where the model admits each, with no
  translation between tools. For BNGL models, both network-free engines (NFsim
  and RuleMonkey) run in the same process as the rest.
- **It refuses what it cannot simulate faithfully.** A model with an algebraic
  rule, a `delay()` term, a fast reaction, or an SBML package that changes its meaning
  raises an error that names the construct. BNGsim does not drop the construct
  and integrate a different system. The same holds for sensitivities: where a
  derivative cannot be computed correctly, the run says so.
- **Its results are compared with other simulators' every night.** BNGL models
  are compared with BioNetGen's `run_network`, SBML models with libRoadRunner,
  sensitivities with AMICI and finite differences, and SBML semantics with the
  SBML test suite. A regression raises an alert. Results will be in
  [bngsim-benchmarks](https://github.com/lanl/bngsim-benchmarks)
  ([how BNGsim is checked](about/benchmarks.md)).
- **It is built to be embedded.** A run starts no subprocess and writes no
  result files. The ODE and stochastic engines hold no global state, so many
  models and simulators coexist in one process, and the GIL is released during
  a run. Some steps do reach outside a run. BNG2.pl expands a `.bngl` file into
  a network, which is cached on disk. A C compiler, where there is one, builds
  compiled code, which is cached too; otherwise the MIR JIT compiles it in the
  process. An NFsim run has effects on the whole process, among them one
  shared random-number stream
  ([what an NFsim run changes](https://bngsim.readthedocs.io/en/latest/user-guide/network-free.html#what-an-nfsim-run-changes-in-your-process)).
  [PyBNF](https://github.com/lanl/PyBNF) and
  [PyBioNetGen](https://github.com/RuleWorld/PyBioNetGen) use BNGsim this way
  ([PyBNF guide](https://bngsim.readthedocs.io/en/latest/user-guide/pybnf.html)).
