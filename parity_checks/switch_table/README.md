# `switch_table` — the switch table against today's code

The check behind #1922 (phase 2.5 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). `bngsim._switch_table`
lists every comparison and kink of a model off the expression tree; [the switch
table](../../docs/development/switch-table.md) says what each entry holds. This
suite checks that list two ways:

1. **Against today's code**, over every model on hand. For each model,
   [`oracle.py`](oracle.py) builds the table and reads back every surface
   today's engine stops or roots at: the time stops a run places
   (`time_discontinuity_conditions`, the SBML loader's registered conditions
   among them), the state roots a plain run gives CVODE
   (`state_switch_root_conditions`), each event's trigger, and the knots of a
   table read at time or at a unit-rate counter (`table_function_breaks`).
   Today's lists hold rewritten texts (a `floor(u)` as `sin(pi*(u))<0`, a `min`
   as each pair of its arguments, an `abs(u)` inside a comparison as `u` and
   `-u`), so each is read back to the surfaces it stands for. A surface is keyed
   by its residual up to a factor of a number and parameters, functions
   followed. Every one of today's surfaces must match a switch of the table, and
   every switch of the table that today has no surface for must have a reason.
2. **Against the discontinuity suite** (`--suite`): for each of
   `parity_checks/discontinuity`'s cases, one entry per surface that a rate law
   or an event trigger reads, its kind, and what it reads (a clock counted as
   the suite's `state`, as the suite declares every clock switch), against the
   case's declared switches. The cases that differ are listed in
   `_SUITE_KNOWN` with why, and the check holds each to exactly that.

`python/tests/test_switch_table.py` runs the first check over every model git
tracks, and the second over the whole suite.

## Positive controls

- **A construct dropped.** With `floor`, `ceil`, `trunc` and `frac` taken out of
  the pass (`_INTEGER_STEPS`'s branch made unreachable), the oracle finds a
  surface of today's that the table does not hold in 20 of the 32 BioModels in
  `rr_parity/models` that hold a `floor` or a `ceiling`, such as
  BIOMD0000000214's `floor(time()/24)`. The other 12 write theirs inside a
  comparison, where today roots on the comparison through it.
- **Mutants.** 23 changes to the pass, each made in a copy and run against the
  tests: a bend never or always found, a surface solved only for a name to the
  power 1, either kind of clock left out, a reactant's rate taken as constant,
  either kind of D8 mark left out, a parameter-only switch marked, `<` read as
  `>`, `not` or `xor` ignored, a one-term residual's name not held to vanish, a
  parameter of a one-term residual refused as a divisor, the reads of a name not
  taken again once the clocks are known, function bodies not followed for marks,
  every switch taken as read by a rate law, a table's `step` and `linear`
  swapped, `delay` not read, `floor` and its kin dropped, an `abs` residual
  negated, every switch given a surface of its own, and a body that does not
  parse skipped. The tests fail under each.

## Running it

```bash
.venv/bin/python parity_checks/switch_table/oracle.py --out runs/switch_table.jsonl --workers 6 \
    --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml benchmarks/suites/biomodels/data/sbml_downloads \
    --sbml tests/data
.venv/bin/python parity_checks/switch_table/oracle.py --summary runs/switch_table.jsonl
.venv/bin/python parity_checks/switch_table/oracle.py --suite
.venv/bin/python parity_checks/switch_table/oracle.py --one path/to/model.net
```

Each model runs in its own process with a time limit (`--timeout`, 300 s), so a
slow or crashing load costs one row; `--resume` skips the files a run already
has. Files are taken once each by content: rr_parity's models and the BioModels
downloads overlap. `~/.cache/bngsim/networks` holds the `.net` files BNG2.pl
wrote for every BNGL model `Model.from_bngl` has loaded on this machine; the
SBML directories are materialized locally (`rr_parity/materialize.py`,
`benchmarks/suites/biomodels/fetch.py`). It runs in no CI leg. A run over all
of them takes about six minutes on six workers, and the slowest table is under
a second.

## The last run

At d9386378, 2026-12-05. 3,870 files, each once by content. 3,832 loaded; the
engine refused the other 38, 34 SBML models and four networks, as in the
expression tree's run.

| | |
|---|---|
| tables that failed to build | 0 |
| models with switches | 1,009 |
| switches | 8,685 |
| surfaces they cross on | 4,325 |
| ... jumps / bends | 7,749 / 936 |
| ... reading parameters only / time / a clock / the state | 1,063 / 2,951 / 3,446 / 1,225 |
| counter clocks (contract D7) | 18,608, 3,251 of them made by a reaction |
| switches reading a delayed value | 0 |
| surfaces of today's code | 4,257 |
| ... that the table does not hold | 0 |
| ... that could not be read back | 0 |
| switches of the table that today has no surface for, without a reason | 0 |

Most counter clocks are species that no reaction changes, or that the engine
holds fixed, which are clocks at rate 0. No model on hand reads a delayed value
in a condition: no loader makes one yet (#525, #505).

### What each switch reads, by the list of today's that holds it

| reads | today's list | switches |
|---|---|---|
| a clock | time stops | 3,178 |
| time | event trigger and registered | 993 |
| time | registered | 924 |
| time | time stops | 750 |
| the state | state roots | 636 |
| the state | registered | 230 |
| the state | event trigger and registered | 194 |
| time | registered and time stops | 170 |
| a clock | state roots | 141 |
| a clock | event trigger and registered | 78 |
| parameters only | event trigger and registered | 40 |
| time | event trigger | 32 |
| a clock | registered | 27 |
| time | event trigger, registered and time stops | 10 |
| time | a table's knots | 4 |
| the state | registered and state roots | 2 |
| a clock | registered and state roots | 2 |

The 3,178 clock switches today stops at as time are its unit-rate counters
(`_structurally_unit_rate`). The 141 + 2 it roots on as state are clocks at
another rate, or at rate 0, which contract D7 schedules instead. A switch on
"registered" is one the SBML loader registers as a condition to stop at; one on
"event trigger" is a comparison of a trigger, which today roots on as a whole.
The 40 that read parameters only are comparisons in SBML triggers, such as
`Cycle_Int < 0` in a piecewise of time, or a whole trigger such as
`numTissuePos >= 1`.

### The table's switches that today has no surface for

| reason | switches |
|---|---|
| it reads parameters only, so no run crosses it | 1,021 |
| no rate law reads it (an observable's function, or one nothing reads) | 151 |
| it is inside another switch's condition, as `floor(time()/24)` in `floor(time()/24) > 3`, which today writes the outer comparison through | 71 |
| it is in an event's assignment, read only when the event fires | 19 |
| it is an equality, which a run crosses only by landing on it | 11 |
| a value read as a truth value, as `if(Aobs, …)` | 1 |

## The discontinuity suite

102 cases; 92 match their declarations and 10 differ, each as `_SUITE_KNOWN`
says:

| case | declared | the table | why |
|---|---|---|---|
| `table_index_function` | 2 time jumps | 1 time jump | one table is one switch: its knots are its surfaces, two of which change its value |
| `triangle_time` | 3 time bends | 2 time bends | `max(0, 1 - abs(u))`: the `abs` is one surface, and the `max`'s residual has two zeros |
| `triangle_clock`, `clock_triangle_weak`, `coupling_triangle` | 3 bends | 2 bends | as `triangle_time`, at a clock |
| `event_unlisted_value` | 1 time jump | 2 state and 2 time jumps | `y` is a clock at rate 0 that an event sets, read as state; the `floor` inside the comparison is a switch of its own; the two triggers are switches too |
| `event_double_apart` | 4 time jumps | 3 time jumps | `time()==0.3` and `time()>=0.3` share one surface |
| `event_trigger_step` | 1 state jump | 1 state and 1 time jump | the trigger holds an `if` over time, a switch of its own |
| `counter_onset_sbml` | 2 bends | 1 jump and 1 bend | the onset is continuous only where a parameter is above 1, so the table lists it as a jump, the reading that is safe for sensitivities |
| `mod_state` | 1 state jump | 2 state jumps | the `mod`'s jumps at integers are inside the comparison, a switch of their own |

The suite's clock sawtooth declared its shutting surface a jump, though its
rate falls to 0 there continuously; this branch declares it a bend.

## Every D8 mark

A mark is a branch not finite past its own surface (`past`), or on it (`on`),
which contract D8 has the engine evaluate only on its own side, or refuse. The
2026-11-29 text scan behind D8 found one model with such a branch,
BIOMD0000000373. The pass finds 170 marks in 107 models (6 BioModels, 100 BNGL
networks, and one in the repository): it follows functions, reads a power that a
parameter sets (`X^(a-1)`) as one that may not be whole, and marks a log or a
division that is not finite on the surface too. Most of the BNGL rows are one
construct, a power onset such as `s^(a-1)` past `t >= on`, in many variants of a
few models. Rows that differ only in the model are one row. Side 0 is where the
residual is positive.

| corpus | models | function: operation | condition | reads | sides | not finite |
|---|---|---|---|---|---|---|
| BioModels | BIOMD0000000238 | `gNfTf1`: `X1^(Nf-1.0)` | compare `X1` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNfTf2`: `X2^(Nf-1.0)` | compare `X2` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNfTf3`: `X3^(Nf-1.0)` | compare `X3` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNsTs1`: `X1^(Ns-1.0)` | compare `X1` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNsTs2`: `X2^(Ns-1.0)` | compare `X2` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNsTs3`: `X3^(Ns-1.0)` | compare `X3` > | time | 0 | past |
| BioModels | BIOMD0000000373 | `rad`: `abs((adp-atot)^2.0-4.0*adp^2.0)^(1.0/2.0)` | abs `(adp-atot)^2.0-4.0*adp^2.0` >= | state | 0, 1 | past |
| BioModels | BIOMD0000000373 | `rgpdh`: `abs(fbp*1.0/1.0^2.0)^(1.0/2.0)` | abs `fbp*1.0/1.0^2.0` >= | state | 0, 1 | past |
| BioModels | MODEL1006230121 | `hbmd`: `(xXBpostr-x_0)/abs(xXBpostr-x_0)` | abs `xXBpostr-x_0` >= | state | 0, 1 | on |
| BioModels | MODEL1006230121 | `hfmd`: `-xXBprer/abs(xXBprer)` | abs `xXBprer` >= | state | 0, 1 | on |
| BioModels | MODEL1006230121 | `ppforce_t`: `(SL-SLrest)/abs(SL-SLrest)` | abs `SL-SLrest` >= | clock | 0, 1 | on |
| BioModels | MODEL2403070001 | `G_meal`: `(k01*(time()-Tmeal))^sigma` | compare `Tmeal-time()` > | time | 1 | past |
| BioModels | MODEL2403070001 | `G_meal`: `(time()-Tmeal)^(sigma-1.0)` | compare `Tmeal-time()` > | time | 1 | past |
| BioModels | MODEL2405200001, MODEL2411290001 | `S`: `SAp/SAs` | compare `SAs` > | state | 0 | on |
| BNGL | FDC_aCD21_v1, immob_compart_v1, immob_unavailR_v2, immob_unavailR_v4, immob_unavailR_v6 | `lnFDCdens`: `ln(B/a)` | compare `B` > | state | 0 | past and on |
| BNGL | FDC_aCD21_v1, actCells_v11b, all_data_v3_scatter_search, immob_compart_v1, immob_unavailR_v2, immob_unavailR_v4, immob_unavailR_v6, junk_2, model_with_ActivatedCells_PyBNF_v8, primary_infection_v4 | `lnVconc`: `ln(2*V/(nu*1000))` | compare `V` > | state | 0 | past and on |
| BNGL | Hill, hill1 | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^(h-1)` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
| BNGL | Hill, hill1 | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^h` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
| BNGL | IgE_v3_it_works | `exact_func`: `n_dimers_with_b0g0_ULyn/n_denom` | compare `n_denom` > | state | 0 | on |
| BNGL | ODE_model | `avg_poly_length_ODE`: `(M0-Monomer_ODE)/npolymers_ODE` | compare `npolymers_ODE` > | state | 0 | on |
| BNGL | PBPK_v1 | `ratio_Clymph_vs_Cplasma`: `NL/VL/(NP/VP)` | compare `NP` > | state | 0 | on |
| BNGL | PBPK_v2 | `ratio_ClymphTotal_vs_Cplasma`: `NL_total/VL/(NP/VP)` | compare `NP` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `fA_cumulative`: `(Ninfections-Ncases)/Ninfections` | compare `Ninfections` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `fH_cumulative`: `Nhospitalizations/Ncases` | compare `Ncases` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `fR_cumulative`: `(Nhospitalizations-D)/Nhospitalizations` | compare `Nhospitalizations` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `uniform_IFR`: `D/Ninfections` | compare `Ninfections` > | state | 0 | on |
| BNGL | cf_1.2_1983, cf_1.2_8486, cf_1.2_8501, cf_1.8_1983, cf_1.8_8486, cf_1.8_8501, cf_3.0_1983, cf_3.0_8486, cf_3.0_8501, clk_func, clk_sf, comov_ic, comov_out, dcol_a1.2, dcol_a1.5, dcol_a1.8, m15_lambda_a1.2, m15_lambda_a1.5, m15_lambda_a1.8, m8, prim_onset, v2_1373_1.2, v2_1373_3.0, v2_8689_1.2, v2_8689_3.0, v4 | `prod`: `s^(a-1)` | compare `t-on` >= | clock | 0 | past |
| BNGL | close1, close_a1.1, close_a1.5, close_counter, close_sw, repro_close_ksw0, repro_close_ksw0.05, v_1.1_counter_le_1, v_1.2_counter_le_0, v_1.5_counter_le_0, v_1.5_counter_le_1 | `prod`: `(1-s)^(a-1)` | compare `on+D-t` >= | clock | 0 | past |
| BNGL | close_time | `prod`: `(1-s)^(a-1)` | compare `on+D-time()` >= | time | 0 | past |
| BNGL | detailed_balance | `equil_relation_K1`: `K1*cyt_CaM_calcium*free_KRAS/KRAS_CaM_calcium` | compare `KRAS_CaM_calcium` > | state | 0 | on |
| BNGL | detailed_balance | `equil_relation_K2`: `K2*cyt_CaM_no_calcium*free_KRAS/KRAS_CaM_no_calcium` | compare `KRAS_CaM_no_calcium` > | state | 0 | on |
| BNGL | detailed_balance | `equil_relation_K4`: `K4*KRAS_CaM_no_calcium/KRAS_CaM_calcium` | compare `KRAS_CaM_calcium` > | state | 0 | on |
| BNGL | edg_dynamic_rate_zero_obs | `consumeRate`: `k_consume*Pool/(Pool+0.0)` | compare `Pool` > | state | 0 | on |
| BNGL | m | `S`: `SAp/SAs` | compare `SAs` > | state | 0 | on |
| BNGL | m18, m18_a1.1, m18_a1.2, m18_a1.3, m18_a1.7, m18_a1.9, m18b, m18b_A1.1, m18b_A1.2, repro_shared_exp_a, sw2_1.2_0, sw_1.2_0_a, sw_1.3_0_a, sw_1.3_0_b, sw_1.5_0_a, sw_1.7_0_a, sw_1.7_0_b, sw_1.9_0_a, sw_1.9_0_b | `prod`: `s1^(a-1)` | compare `t-on` >= | clock | 0 | past |
| BNGL | m18, m18_a1.1, m18_a1.2, m18_a1.3, m18_a1.7, m18_a1.9, repro_shared_exp_a, sw2_1.2_0, sw_1.2_0_a, sw_1.3_0_a, sw_1.5_0_a, sw_1.7_0_a, sw_1.9_0_a | `prod`: `s2^(a-1)` | compare `t-2*on` >= | clock | 0 | past |
| BNGL | m18b, m18b_A1.1, m18b_A1.2, sw_1.3_0_b, sw_1.7_0_b, sw_1.9_0_b | `prod`: `s2^(b-1)` | compare `t-2*on` >= | clock | 0 | past |
| BNGL | m_vs_p_v1 | `lnBmono`: `ln(Bmono)` | compare `Bmono` > | state | 0 | past and on |
| BNGL | m_vs_p_v1 | `lnBpoly`: `ln(Bpoly)` | compare `Bpoly` > | state | 0 | past and on |
| BNGL | model_for_phase2_v12 | `totFDC`: `log10(B)` | compare `B` > | state | 0 | past and on |
| BNGL | model_for_phase2_v2 | `lnFDCdens`: `ln(V_bnd_R/a)` | compare `V_bnd_R` > | state | 0 | past and on |
| BNGL | model_for_phase2_v2 | `lnVconc`: `ln(2*freeV/(nu*1000))` | compare `freeV` > | state | 0 | past and on |
| BNGL | model_step2_v1 | `log_B`: `log10(B)` | compare `B` > | state | 0 | past and on |
| BNGL | poly | `AvgLen`: `nA_in_Polymers/npoly` | compare `npoly` > | state | 0 | on |
| BNGL | poly | `RateFactor`: `1/npoly` | compare `npoly` > | state | 0 | on |
| BNGL | poly | `RateFactor`: `k/npoly^2` | compare `npoly` > | state | 0 | on |
| BNGL | sw2_1.1_1, sw2_1.2_1, sw_1.2_1_a, sw_1.2_1_b, sw_1.3_1_a, sw_1.3_1_b, sw_1.5_1_a, sw_1.5_1_b, sw_1.7_1_a, sw_1.7_1_b, sw_1.9_1_a, sw_1.9_1_b | `prod`: `s1^(a-1)` | compare `t-on` > | clock | 0 | past |
| BNGL | sw2_1.1_1, sw2_1.2_1, sw_1.2_1_a, sw_1.3_1_a, sw_1.5_1_a, sw_1.7_1_a, sw_1.9_1_a | `prod`: `s2^(a-1)` | compare `t-2*on` > | clock | 0 | past |
| BNGL | sw_1.2_1_b, sw_1.3_1_b, sw_1.5_1_b, sw_1.7_1_b, sw_1.9_1_b | `prod`: `s2^(b-1)` | compare `t-2*on` > | clock | 0 | past |
| BNGL | v_1.1_counter_lt_0 | `prod`: `(1-s)^(a-1)` | compare `on+D-t` > | clock | 0 | past |
| BNGL | v_1.1_time_lt_0 | `prod`: `(1-s)^(a-1)` | compare `on+D-time()` > | time | 0 | past |
| BNGL | var_A_literal_distinct, var_A_literal_shared | `prod`: `s1^0.1` | compare `time()-on` >= | time | 0 | past |
| BNGL | var_A_literal_distinct | `prod`: `s2^0.1000001` | compare `time()-2*on` >= | time | 0 | past |
| BNGL | var_A_literal_shared | `prod`: `s2^0.1` | compare `time()-2*on` >= | time | 0 | past |
| BNGL | var_B_counter | `prod`: `((t-t0-0*tau)/D)^(a-1)` | compare `t-(t0+0*tau)` >= | clock | 0 | past |
| BNGL | var_B_counter | `prod`: `((t-t0-1*tau)/D)^(a-1)` | compare `t-(t0+1*tau)` >= | clock | 0 | past |
| BNGL | var_B_counter | `prod`: `((t-t0-2*tau)/D)^(a-1)` | compare `t-(t0+2*tau)` >= | clock | 0 | past |
| BNGL | var_B_periodic_tau | `prod`: `((time()-t0-0*tau)/D)^(a-1)` | compare `time()-(t0+0*tau)` >= | time | 0 | past |
| BNGL | var_B_periodic_tau | `prod`: `((time()-t0-1*tau)/D)^(a-1)` | compare `time()-(t0+1*tau)` >= | time | 0 | past |
| BNGL | var_B_periodic_tau | `prod`: `((time()-t0-2*tau)/D)^(a-1)` | compare `time()-(t0+2*tau)` >= | time | 0 | past |
| repository | hill_rewrite | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^(n-1)` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
| repository | hill_rewrite | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^n` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
