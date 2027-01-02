"""
bngsim C++ engine bindings (low-level)
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['COUNTS_ROUNDOFF_STEPS', 'CvodeSimulator', 'HAS_KLU', 'HAS_LAPACK_DENSE', 'HAS_MIR', 'HAS_NFSIM', 'HAS_RULEMONKEY', 'HeldClocks', 'HeldComparison', 'HeldDependent', 'HeldEventMeta', 'HeldEventRead', 'HeldEventRoot', 'HeldEventStop', 'HeldFlip', 'HeldHolds', 'HeldInstant', 'HeldParamPartial', 'HeldPartial', 'HeldPlan', 'HeldRefusal', 'HeldRescheduleResult', 'HeldRoot', 'HeldRootSlot', 'HeldSurfaceKind', 'HeldTimer', 'ModelBuilder', 'NetworkModel', 'NfsimSimulator', 'ResultCore', 'RuleMonkeySimulator', 'SensitivitySeedEnd', 'SolverOptions', 'SolverStats', 'SsaDiagnostics', 'SsaSimulator', 'SteadyStateOptions', 'SteadyStateResultCore', 'TimeSpec', 'bench_ssa_propensity_jit', 'emit_ssa_propensity_source_structure', 'find_steady_state', 'net_file_structure', 'net_function_tables', 'net_refuse_parameters_that_read_state', 'reserved_names', 'ssa_propensity_plan']
class CvodeSimulator:
    def __init__(self, model: NetworkModel) -> None:
        """
        Create an ODE (CVODE) simulator for the given model
        """
    def forget_pivot_order(self) -> None:
        """
        The next run factorizes its Newton matrix from the beginning, as a new simulator's first run does.
        """
    def last_run_roundoff_steps(self) -> tuple[int, int, float]:
        """
        The steps the last run() took where t + h == t, the first row it recorded after one (-1 for none), and the spacing of the doubles there.
        """
    def run(self, times: TimeSpec, opts: SolverOptions = ...) -> ResultCore:
        """
        Run ODE simulation (releases GIL)
        """
    def run_held(self, times: TimeSpec, opts: SolverOptions, plan: HeldPlan, reschedule: typing.Any = None) -> ResultCore:
        """
        Run a held copy on the held engine by its plan (releases GIL)
        """
    def set_max_steps(self, max_steps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def set_tolerances(self, rtol: typing.SupportsFloat | typing.SupportsIndex, atol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def set_tolerances(self, rtol: typing.SupportsFloat | typing.SupportsIndex, atol: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    def set_trajectory_clamp_kept(self, kept: bytes) -> None:
        """
        Hand a rebuilt simulator the marks trajectory_clamp_kept() returned.
        """
    def steady_state_held(self, opts: SteadyStateOptions, written: NetworkModel, plan_from: collections.abc.Callable) -> SteadyStateResultCore:
        """
        Find the steady state of a held copy on the held engine (releases GIL)
        """
    def trajectory_clamp_kept(self) -> bytes:
        """
        What the non-finite retry put back on the trajectory the last run that returned left, one byte per species, for a run that continues it.
        """
class HeldClocks:
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, t_start: typing.SupportsFloat | typing.SupportsIndex, species: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], start: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], rates: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def rates(self) -> list[float]:
        ...
    @rates.setter
    def rates(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def species(self) -> list[int]:
        ...
    @species.setter
    def species(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def start(self) -> list[float]:
        ...
    @start.setter
    def start(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def t_start(self) -> float:
        ...
    @t_start.setter
    def t_start(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class HeldComparison:
    gt_expr: str
    holds_above: bool
    holds_below: bool
    holds_on: bool
    residual_expr: str
    text: str
    def __init__(self) -> None:
        ...
    @property
    def gx(self) -> list[HeldPartial]:
        ...
    @gx.setter
    def gx(self, arg0: collections.abc.Sequence[HeldPartial]) -> None:
        ...
class HeldDependent:
    in_rhs: bool
    probe_expr: str
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, slot: typing.SupportsInt | typing.SupportsIndex, in_rhs: bool, probe_expr: str) -> None:
        ...
    @property
    def slot(self) -> int:
        ...
    @slot.setter
    def slot(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class HeldEventMeta:
    holds_on_threshold: bool | None
    is_scheduled: bool
    moves_schedule: bool
    def __init__(self) -> None:
        ...
    @property
    def clocks(self) -> list[int]:
        ...
    @clocks.setter
    def clocks(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def gives_back(self) -> list[int]:
        ...
    @gives_back.setter
    def gives_back(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def moved_slots(self) -> list[int]:
        ...
    @moved_slots.setter
    def moved_slots(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def moved_triggers(self) -> list[int]:
        ...
    @moved_triggers.setter
    def moved_triggers(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
class HeldEventRead:
    gt_expr: str
    has_fixed_rest: bool
    is_read_again: bool
    residual_expr: str
    def __init__(self) -> None:
        ...
    @property
    def events(self) -> list[int]:
        ...
    @events.setter
    def events(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def gates(self) -> list[str]:
        ...
    @gates.setter
    def gates(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def gx(self) -> list[HeldPartial]:
        ...
    @gx.setter
    def gx(self, arg0: collections.abc.Sequence[HeldPartial]) -> None:
        ...
    @property
    def root(self) -> int:
        ...
    @root.setter
    def root(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def triggers(self) -> list[int]:
        ...
    @triggers.setter
    def triggers(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
class HeldEventRoot:
    gp_complete: bool
    grad_complete: bool
    gt_expr: str
    has_residual: bool
    has_steps: bool
    is_equality: bool
    reads_state: bool
    residual_expr: str
    def __init__(self) -> None:
        ...
    @property
    def around(self) -> list[str]:
        ...
    @around.setter
    def around(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def comparisons(self) -> list[HeldComparison]:
        ...
    @comparisons.setter
    def comparisons(self, arg0: collections.abc.Sequence[HeldComparison]) -> None:
        ...
    @property
    def event_idx(self) -> int:
        ...
    @event_idx.setter
    def event_idx(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def gp(self) -> list[HeldParamPartial]:
        ...
    @gp.setter
    def gp(self, arg0: collections.abc.Sequence[HeldParamPartial]) -> None:
        ...
    @property
    def gx(self) -> list[HeldPartial]:
        ...
    @gx.setter
    def gx(self, arg0: collections.abc.Sequence[HeldPartial]) -> None:
        ...
class HeldEventStop:
    fires_after: bool
    moved_from_crossing: bool
    never_holds: bool
    on_timer: bool
    past_timer: bool
    reads_state: bool
    stays: bool
    strict: bool
    touch: bool
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, event_idx: typing.SupportsInt | typing.SupportsIndex, touch: bool = False, strict: bool = False, reads_state: bool = False, fires_after: bool = False, tau: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [], moved_from_crossing: bool = False) -> None:
        ...
    @property
    def event_idx(self) -> int:
        ...
    @event_idx.setter
    def event_idx(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tau(self) -> list[float]:
        ...
    @tau.setter
    def tau(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
class HeldFlip:
    in_rhs: bool
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, slot: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex, in_rhs: bool = True, tau: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [], moves: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [], rounding: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def moves(self) -> list[float]:
        ...
    @moves.setter
    def moves(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def rounding(self) -> int:
        ...
    @rounding.setter
    def rounding(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def slot(self) -> int:
        ...
    @slot.setter
    def slot(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tau(self) -> list[float]:
        ...
    @tau.setter
    def tau(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def value(self) -> float:
        ...
    @value.setter
    def value(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class HeldHolds:
    """
    Members:
    
      Gt
    
      Ge
    
      Eq
    
      Ne
    
      Sgn
    """
    Eq: typing.ClassVar[HeldHolds]  # value = <HeldHolds.Eq: 2>
    Ge: typing.ClassVar[HeldHolds]  # value = <HeldHolds.Ge: 1>
    Gt: typing.ClassVar[HeldHolds]  # value = <HeldHolds.Gt: 0>
    Ne: typing.ClassVar[HeldHolds]  # value = <HeldHolds.Ne: 3>
    Sgn: typing.ClassVar[HeldHolds]  # value = <HeldHolds.Sgn: 4>
    __members__: typing.ClassVar[dict[str, HeldHolds]]  # value = {'Gt': <HeldHolds.Gt: 0>, 'Ge': <HeldHolds.Ge: 1>, 'Eq': <HeldHolds.Eq: 2>, 'Ne': <HeldHolds.Ne: 3>, 'Sgn': <HeldHolds.Sgn: 4>}
    @typing.overload
    def __eq__(self, other: HeldHolds) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: HeldHolds) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class HeldInstant:
    lands_clocks: bool
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, t: typing.SupportsFloat | typing.SupportsIndex, flips: collections.abc.Sequence[HeldFlip], lands_clocks: bool = False, event_stops: collections.abc.Sequence[HeldEventStop] = [], row_flips: collections.abc.Sequence[HeldFlip] = []) -> None:
        ...
    @property
    def event_stops(self) -> list[HeldEventStop]:
        ...
    @event_stops.setter
    def event_stops(self, arg0: collections.abc.Sequence[HeldEventStop]) -> None:
        ...
    @property
    def flips(self) -> list[HeldFlip]:
        ...
    @flips.setter
    def flips(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def row_flips(self) -> list[HeldFlip]:
        ...
    @row_flips.setter
    def row_flips(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def t(self) -> float:
        ...
    @t.setter
    def t(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class HeldParamPartial:
    expr: str
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, column: typing.SupportsInt | typing.SupportsIndex, expr: str) -> None:
        ...
    @property
    def column(self) -> int:
        ...
    @column.setter
    def column(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class HeldPartial:
    expr: str
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, species: typing.SupportsInt | typing.SupportsIndex, expr: str) -> None:
        ...
    @property
    def species(self) -> int:
        ...
    @species.setter
    def species(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class HeldPlan:
    check_timers: bool
    clocks: HeldClocks
    elapsed: bool
    goes_on: bool
    def __init__(self) -> None:
        ...
    @property
    def at_rows(self) -> list[HeldDependent]:
        ...
    @at_rows.setter
    def at_rows(self, arg0: collections.abc.Sequence[HeldDependent]) -> None:
        ...
    @property
    def branches(self) -> list[float]:
        ...
    @branches.setter
    def branches(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def dependents(self) -> list[HeldDependent]:
        ...
    @dependents.setter
    def dependents(self, arg0: collections.abc.Sequence[HeldDependent]) -> None:
        ...
    @property
    def event_meta(self) -> list[HeldEventMeta]:
        ...
    @event_meta.setter
    def event_meta(self, arg0: collections.abc.Sequence[HeldEventMeta]) -> None:
        ...
    @property
    def event_reads(self) -> list[HeldEventRead]:
        ...
    @event_reads.setter
    def event_reads(self, arg0: collections.abc.Sequence[HeldEventRead]) -> None:
        ...
    @property
    def event_roots(self) -> list[HeldEventRoot]:
        ...
    @event_roots.setter
    def event_roots(self, arg0: collections.abc.Sequence[HeldEventRoot]) -> None:
        ...
    @property
    def flow_scales(self) -> list[HeldPartial]:
        ...
    @flow_scales.setter
    def flow_scales(self, arg0: collections.abc.Sequence[HeldPartial]) -> None:
        ...
    @property
    def instants(self) -> list[HeldInstant]:
        ...
    @instants.setter
    def instants(self, arg0: collections.abc.Sequence[HeldInstant]) -> None:
        ...
    @property
    def refusals(self) -> list[HeldRefusal]:
        ...
    @refusals.setter
    def refusals(self, arg0: collections.abc.Sequence[HeldRefusal]) -> None:
        ...
    @property
    def roots(self) -> list[HeldRoot]:
        ...
    @roots.setter
    def roots(self, arg0: collections.abc.Sequence[HeldRoot]) -> None:
        ...
    @property
    def start_jumps(self) -> list[HeldFlip]:
        ...
    @start_jumps.setter
    def start_jumps(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def start_over(self) -> float:
        ...
    @start_over.setter
    def start_over(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def start_row_flips(self) -> list[HeldFlip]:
        ...
    @start_row_flips.setter
    def start_row_flips(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def start_rows(self) -> list[float]:
        ...
    @start_rows.setter
    def start_rows(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def start_species(self) -> list[int]:
        ...
    @start_species.setter
    def start_species(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def start_triggers(self) -> list[list[float]]:
        ...
    @start_triggers.setter
    def start_triggers(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        ...
    @property
    def stops(self) -> list[float]:
        ...
    @stops.setter
    def stops(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def t_end(self) -> float:
        ...
    @t_end.setter
    def t_end(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def timers(self) -> list[HeldTimer]:
        ...
    @timers.setter
    def timers(self, arg0: collections.abc.Sequence[HeldTimer]) -> None:
        ...
class HeldRefusal:
    holds: HeldHolds
    on_surface: bool
    op_text: str
    owner: str
    residual_expr: str
    def __init__(self) -> None:
        ...
    @property
    def side(self) -> int:
        ...
    @side.setter
    def side(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def slot(self) -> int:
        ...
    @slot.setter
    def slot(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def switch_id(self) -> int:
        ...
    @switch_id.setter
    def switch_id(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class HeldRescheduleResult:
    clocks: HeldClocks
    may_place_timers: bool
    same_stops: bool
    whole: bool
    def __init__(self) -> None:
        ...
    @property
    def gone(self) -> list[float]:
        ...
    @gone.setter
    def gone(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def immediate_flips(self) -> list[HeldFlip]:
        ...
    @immediate_flips.setter
    def immediate_flips(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def instants(self) -> list[HeldInstant]:
        ...
    @instants.setter
    def instants(self, arg0: collections.abc.Sequence[HeldInstant]) -> None:
        ...
    @property
    def row_flips(self) -> list[HeldFlip]:
        ...
    @row_flips.setter
    def row_flips(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def start_jumps(self) -> list[HeldFlip]:
        ...
    @start_jumps.setter
    def start_jumps(self, arg0: collections.abc.Sequence[HeldFlip]) -> None:
        ...
    @property
    def start_triggers(self) -> list[list[float]]:
        ...
    @start_triggers.setter
    def start_triggers(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        ...
    @property
    def stops(self) -> list[float]:
        ...
    @stops.setter
    def stops(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
class HeldRoot:
    fades: bool
    gp_complete: bool
    grad_complete: bool
    gt_expr: str
    has_jump: bool
    reads_state: bool
    residual_expr: str
    surface_kind: HeldSurfaceKind
    def __init__(self) -> None:
        ...
    @property
    def gp(self) -> list[HeldParamPartial]:
        ...
    @gp.setter
    def gp(self, arg0: collections.abc.Sequence[HeldParamPartial]) -> None:
        ...
    @property
    def gx(self) -> list[HeldPartial]:
        ...
    @gx.setter
    def gx(self, arg0: collections.abc.Sequence[HeldPartial]) -> None:
        ...
    @property
    def knots(self) -> list[float]:
        ...
    @knots.setter
    def knots(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def reads_slots(self) -> list[int]:
        ...
    @reads_slots.setter
    def reads_slots(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def slots(self) -> list[HeldRootSlot]:
        ...
    @slots.setter
    def slots(self, arg0: collections.abc.Sequence[HeldRootSlot]) -> None:
        ...
class HeldRootSlot:
    holds: HeldHolds
    in_rhs: bool
    is_jump: bool
    is_rint: bool
    roundn_scale_expr: str
    surface_kind: HeldSurfaceKind
    def __init__(self) -> None:
        ...
    @property
    def affects(self) -> list[int]:
        ...
    @affects.setter
    def affects(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def knots(self) -> list[float]:
        ...
    @knots.setter
    def knots(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def sign(self) -> int:
        ...
    @sign.setter
    def sign(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def slot(self) -> int:
        ...
    @slot.setter
    def slot(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def switch_id(self) -> int:
        ...
    @switch_id.setter
    def switch_id(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class HeldSurfaceKind:
    """
    Members:
    
      Zero
    
      Floor
    
      Ceil
    
      Trunc
    
      HalfIntegers
    
      Knots
    """
    Ceil: typing.ClassVar[HeldSurfaceKind]  # value = <HeldSurfaceKind.Ceil: 2>
    Floor: typing.ClassVar[HeldSurfaceKind]  # value = <HeldSurfaceKind.Floor: 1>
    HalfIntegers: typing.ClassVar[HeldSurfaceKind]  # value = <HeldSurfaceKind.HalfIntegers: 4>
    Knots: typing.ClassVar[HeldSurfaceKind]  # value = <HeldSurfaceKind.Knots: 5>
    Trunc: typing.ClassVar[HeldSurfaceKind]  # value = <HeldSurfaceKind.Trunc: 3>
    Zero: typing.ClassVar[HeldSurfaceKind]  # value = <HeldSurfaceKind.Zero: 0>
    __members__: typing.ClassVar[dict[str, HeldSurfaceKind]]  # value = {'Zero': <HeldSurfaceKind.Zero: 0>, 'Floor': <HeldSurfaceKind.Floor: 1>, 'Ceil': <HeldSurfaceKind.Ceil: 2>, 'Trunc': <HeldSurfaceKind.Trunc: 3>, 'HalfIntegers': <HeldSurfaceKind.HalfIntegers: 4>, 'Knots': <HeldSurfaceKind.Knots: 5>}
    @typing.overload
    def __eq__(self, other: HeldSurfaceKind) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: HeldSurfaceKind) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class HeldTimer:
    def __init__(self, event_idx: typing.SupportsInt | typing.SupportsIndex, trigger: str, times: collections.abc.Sequence[str], strict: collections.abc.Sequence[bool]) -> None:
        ...
    @property
    def event_idx(self) -> int:
        ...
    @property
    def strict(self) -> list[bool]:
        ...
    @property
    def times(self) -> list[str]:
        ...
    @property
    def trigger(self) -> str:
        ...
class ModelBuilder:
    def __init__(self) -> None:
        ...
    def add_discontinuity_trigger(self, condition_expr: str) -> None:
        """
        Register a time-dependent inequality condition (e.g. 'time()<=0.125') as a discontinuity trigger (GH #72). It is compiled and registered as a CVODE root so the ODE integrator stops at the time threshold and cannot step over a narrow forcing pulse encoded by a piecewise assignment rule. No state assignment; duplicate strings are ignored.
        """
    def add_event(self, id: str, trigger_expr: str, assignments: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, str]], delay: typing.SupportsFloat | typing.SupportsIndex = 0.0, priority: typing.SupportsInt | typing.SupportsIndex = 0, persistent: bool = True, initial_value: bool = True, use_values_from_trigger_time: bool = True, delay_expr: str = '', priority_expr: str = '', assignment_ode_only: collections.abc.Sequence[bool] = []) -> None:
        """
        Add a discrete event. assignments = [(sp_idx_0based, value_expr_str), ...]. delay_expr/priority_expr (when non-empty) override the constant delay/priority: the delay is evaluated when the event is triggered, the priority when it executes (issue #752). assignment_ode_only (GH #81) is a parallel bool list; true entries apply under ODE only and are skipped under SSA (the compartment-resize concentration rescale that must not perturb counts).
        """
    def add_function(self, name: str, expression: str, deferred: bool = False) -> int:
        """
        Add a function (named expression). Returns 0-based index. A deferred function is read only by event assignments: the right-hand side and the event roots do not evaluate it (issue #1186).
        """
    def add_inline_table_function_spec(self, func_name: str, xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], index_name: str = 'time', method: str = 'linear') -> None:
        """
        Register a table function whose data is inline in the model rather than in a file — BNG's tfun([xs],[ys],index) form. xs must be monotonically increasing and the same length as ys.
        """
    def add_observable(self, name: str, entries: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> int:
        """
        Add an observable. entries = [(sp_idx_0based, factor), ...]. Returns 0-based index.
        """
    def add_parameter(self, name: str, value: typing.SupportsFloat | typing.SupportsIndex, expression: str = '', is_expression: bool = False, is_compartment_size: bool = False, is_internal: bool = False) -> int:
        """
        Add a parameter. Returns 0-based index. is_expression=True means expression defines the value and `value` is only a seed; call order among such parameters need not be dependency order, since build() sorts them and every later re-derivation walks that order (issue #568). is_compartment_size=True marks the parameter as an SBML compartment size, whose value the loader folds into load-time constants a write cannot reach (per-species volume factors, amount-declared ICs, mass-action rate constants, SSA propensity volumes, the emitted inv_vf table), so set_param refuses a value-changing write instead of desyncing the two representations (issue #164). Default False leaves .net and every non-compartment parameter unchanged.
        """
    def add_reaction(self, reactants: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], products: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], type: str, rate_law: str, stat_factor: typing.SupportsFloat | typing.SupportsIndex = 1.0, apply_species_factor: bool = True, ssa_volume_factor: typing.SupportsFloat | typing.SupportsIndex = 1.0, per_species_volume_scaling: bool = False, is_rate_rule_ode: bool = False, ssa_live_volume_idx0: typing.SupportsInt | typing.SupportsIndex = -1, ssa_live_volume_exp: typing.SupportsFloat | typing.SupportsIndex = 0.0, ode_only: bool = False) -> int:
        """
        Add a reaction. type = 'elementary', 'functional', or 'mm'. apply_species_factor=False marks an SBML-style functional rate where the kinetic-law expression already includes the reactant population factor. ssa_volume_factor is an SSA-only multiplier converting an ODE-units rate (storage/time) to amount/time propensity; SBML loaders pass V_c (the reaction's compartment volume). Default 1.0 leaves .net and V=1 SBML behavior unchanged. per_species_volume_scaling=True is the cross-compartment ODE accumulator: compute_derivs divides the rate by each affected species's volume_factor instead of using a scalar rate. Default false preserves .net and uniform-V_s SBML behavior. is_rate_rule_ode=True (GH #81) marks a Functional `[] -> [X]` reaction compiled from an SBML rate rule; the SSA/PSA loop integrates X deterministically instead of firing it as a stochastic channel (ODE path unaffected). ssa_live_volume_idx0/ssa_live_volume_exp (GH #81) apply the SSA live-volume correction for a variable-volume compartment: the propensity is multiplied by (ssa_volume_factor/conc[idx])^exp where idx is the promoted compartment species and exp = n_h-1. Default idx0=-1 leaves .net / static-V byte-identical. Returns 0-based index.
        """
    def add_reaction_live_volume_term(self, rxn_idx0: typing.SupportsInt | typing.SupportsIndex, live_idx0: typing.SupportsInt | typing.SupportsIndex, v_static: typing.SupportsFloat | typing.SupportsIndex, exp: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        GH #144 (case 4): append a cross-compartment SSA live-volume term to a reaction. compute_rxn_rate multiplies the SSA propensity by (v_static / conc[live_idx0])^exp. One term per variable-volume compartment the reaction touches. No-op if rxn_idx0 is out of range.
        """
    def add_species(self, name: str, init_conc: typing.SupportsFloat | typing.SupportsIndex, fixed: bool = False, volume_factor: typing.SupportsFloat | typing.SupportsIndex = 1.0, amount_valued: bool = False, reported: bool = True) -> int:
        """
        Add a species. Returns 0-based index. volume_factor is the storage→amount conversion factor used by the SSA fire step (Δstorage = ±1/volume_factor per fire); SBML loaders pass the species's compartment volume V_c. Default 1.0 leaves .net and V=1 SBML behavior unchanged. amount_valued=True makes the species participate in reaction species factors by its amount (stored × volume_factor) rather than the stored concentration (GH #75, hasOnlySubstanceUnits=true semantics); default False is byte-identical. reported=False keeps the species as full integrator state but omits it from the trajectory output columns (GH #71 — event-mutated parameters/compartments promoted to species); default True is byte-identical.
        """
    def add_species_param_ref(self, species_idx0: typing.SupportsInt | typing.SupportsIndex, param_name: str) -> None:
        """
        Record that species[species_idx0]'s initial concentration is controlled by the parameter named param_name. Used by CVODES forward sensitivity analysis to seed dY_i(0)/dp_k = 1 when p_k is requested via sensitivity_params.
        """
    def add_table_function_spec(self, func_name: str, filepath: str, index_name: str = 'time', method: str = 'linear', header_name: str = '') -> None:
        """
        Register a file-backed table function to load during build(), before the function expressions that call it are compiled. func_name is the runtime identifier ExprTk calls as 'tfun_<func_name>()'; header_name is the .tfun column-2 header to accept and defaults to func_name. Take both, and the filepath, index_name and method, from net_function_tables() rather than reading tfun(...) syntax yourself.
        """
    def build(self) -> NetworkModel:
        """
        Finalize and build the NetworkModel. Builder is consumed.
        """
    def enable_rateof(self) -> None:
        """
        Enable SBML rateOf csymbol support (GH #106). Call when the model references rateOf(species) in event triggers or rate-rule / assignment-rule functions (emitted as 'rate_of__<species>' tokens). build() then sizes the live derivative buffer and registers the accessor variables those expressions read.
        """
    def set_compute_conservation_laws(self, enabled: bool) -> None:
        """
        Enable/disable conservation-law detection in build() (GH #102). The detector is dense O(n_species^3) Gaussian elimination consumed only by the steady-state solver; disable it to keep setup O(reactions) for very large ODE-only networks (~100K species). Default True preserves existing behavior.
        """
    def set_last_event_assignment_rescale(self, assign_idx0: typing.SupportsInt | typing.SupportsIndex, size_expr: str, base_assign_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Issue #936: mark an assignment of the most recently added event as the concentration rescale a compartment resize injects. size_expr is the compartment's size; base_assign_idx0 the event's own assignment to the same species, or -1. The engine stores base * size before / size after the event's other assignments rather than the assignment's expression.
        """
    def set_last_event_size_jump(self, compartment: str, before: str = '') -> None:
        """
        Issue #1054: mark the most recently added event as the rescale where the piecewise assignment-rule size of the compartment jumps. The ODE engine executes it before the other events of its instant read their trigger, values and delay. before, where given, is the compartment's size before the jump (issue #1181).
        """
    def set_net_file_dir(self, dir: str) -> None:
        """
        Set the directory a relative table-function path resolves against — the source .net file's own directory, which is where BNG writes the .tfun beside it. Empty leaves a relative path to resolve against the process's working directory.
        """
    def set_param_volume_write_refused(self, name: str) -> None:
        """
        Issue #170: mark a compartment size this loader could not resolve to a live volume, so set_param keeps refusing a value-changing write to it. No-op if the name is not a known parameter.
        """
    def set_reaction_live_volume(self, rxn_idx0: typing.SupportsInt | typing.SupportsIndex, ssa_live_volume_idx0: typing.SupportsInt | typing.SupportsIndex, ssa_live_volume_exp: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        GH #81: set the SSA live-volume correction on an already-added reaction (rxn_idx0 = 0-based index from add_reaction). Used by the SBML loader to tag a variable-volume reaction once its event-resized compartment has been promoted to a species (which happens after reaction emission). No-op if rxn_idx0 is out of range.
        """
    def set_reaction_ssa_falling_factorial(self, rxn_idx0: typing.SupportsInt | typing.SupportsIndex, terms: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex]]) -> None:
        """
        Give a Functional reaction an SSA falling factorial: terms is a list of (0-based species index, m) for each species its kinetic law holds to the power m >= 2, so the SSA propensity takes n(n-1)...(n-m+1) where the law has n^m. The ODE path ignores it. No-op if rxn_idx0 is out of range.
        """
    def set_reaction_ssa_volume_param(self, rxn_idx0: typing.SupportsInt | typing.SupportsIndex, param_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Issue #170: bind a reaction's SSA propensity volume to a compartment-size parameter, so compute_rxn_rate reads the live value rather than the number baked at load. No-op if rxn_idx0 is out of range.
        """
    def set_species_continuous(self, species_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Issue #718: mark a state slot as a continuous quantity (a promoted SBML parameter or compartment, or an assignment- or rate-rule target) rather than a molecule count, so SSA/PSA do not round it to a whole number. No-op if species_idx0 is out of range.
        """
    def set_species_ode_live_volume(self, species_idx0: typing.SupportsInt | typing.SupportsIndex, live_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        GH #144 (case 4): set the cross-compartment ODE live-volume divide on a species. compute_derivs divides this species's per-species accumulation by conc[live_idx0] (the promoted compartment species = V_live) instead of its static volume_factor. No-op if species_idx0 is out of range.
        """
    def set_species_rateof_amount(self, species_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        GH #231 (rateOf): mark a hasOnlySubstanceUnits=true species so its rateOf csymbol reports the amount-rate (volume_factor * stored-rate) instead of the stored d(conc)/dt. Correct for constant- and variable-volume compartments alike (the integrator stores amount/V_static). No-op if species_idx0 is out of range.
        """
    def set_species_ssa_live_volume(self, species_idx0: typing.SupportsInt | typing.SupportsIndex, live_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Issue #741: under SSA/PSA, an event assignment of a concentration to this species is stored as value * conc[live_idx0] / volume_factor (V_live / V_static). No-op if species_idx0 is out of range.
        """
    def set_species_ssa_live_volume_param(self, species_idx0: typing.SupportsInt | typing.SupportsIndex, param_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Issues #1464/#1659: as set_species_ssa_live_volume, for a species in a compartment an assignment rule sizes, whose size is the value of parameter param_idx0. No-op if species_idx0 is out of range.
        """
    def set_species_volume_param(self, species_idx0: typing.SupportsInt | typing.SupportsIndex, param_idx0: typing.SupportsInt | typing.SupportsIndex, initial_amount: typing.SupportsFloat | typing.SupportsIndex = ...) -> None:
        """
        Issue #170: bind a species' storage convention to the compartment-size PARAMETER it came from, so set_param re-derives volume_factor (and, when initial_amount is given, the stored IC = amount/V) instead of leaving them at their load-time values. No-op if species_idx0 is out of range.
        """
class NetworkModel:
    @staticmethod
    def from_net(path: str, table_dir: str = '') -> NetworkModel:
        """
        Load a model from a BNG .net file. A relative tfun('file') path is read from table_dir where it is given, else from the .net's own directory (issue #1674).
        """
    def __repr__(self) -> str:
        ...
    def _compiled_expressions(self) -> list[str]:
        """
        Every text the model's evaluator has compiled, in the order it compiled them: what ExprTk read (issue #1921). For the oracle and tests.
        """
    def _copy_param_pins_from(self, src: NetworkModel) -> bool:
        """
        Hold each derived parameter's pin as src holds it, for a model and its held copy: which follow their expressions, which keep the value they hold, and which have dropped their expressions for good. A parameter made to follow its expression again is derived again, from this model's own. Returns whether any pin moved.
        """
    def _dense_analytical_jacobian(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> list[float]:
        """
        Assemble the dense analytical Jacobian at (t, conc), flat column-major. Test/diagnostic hook for the FD cross-check. GH #76.
        """
    def _eval_functions(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> dict:
        """
        Evaluate functions at (t, conc) → {name: value}. Test/diagnostic hook.
        """
    def _eval_rhs(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> list[float]:
        """
        Evaluate dy/dt at (t, conc), leaving the model as it was. Test/diagnostic hook.
        """
    def _evaluate_at(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        Evaluate the observables and functions at (t, conc), and leave them so.
        """
    def _evaluate_probes(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> list[float]:
        """
        The probes' values at (t, conc), leaving the model as it was.
        """
    def _held_copy(self, branches: collections.abc.Sequence[str], functions: collections.abc.Sequence[tuple[str, str]], parameters: collections.abc.Sequence[tuple[str, str]], triggers: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, str]] = []) -> NetworkModel:
        """
        A copy whose named functions and derived parameters compute the given texts, with one internal parameter per name in branches, each 0 until set (issue #2051), and whose events by index have the given trigger texts (issue #2375).
        """
    def _holds_the_params_of(self, src: NetworkModel) -> bool:
        """
        Whether each of src's parameters that is not internal has its value here, NaN for NaN, and each derived one its pin: whether a carry of src's parameters into this copy of it would write nothing.
        """
    def _set_branch_values(self, values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        Set the branch slots of a held copy, in their order.
        """
    def _set_probes(self, texts: collections.abc.Sequence[str]) -> None:
        """
        Compile texts for _evaluate_probes, in place of any before.
        """
    def _state_switch_residual_program(self, condition_src: str) -> tuple[str, str]:
        """
        Testing hook (issue #1669): (residual_source, program) for a condition that state_switch_residual resolves, where program is what was compiled for the residual with its repeated subexpressions computed once, '' where it was compiled as written; ('', '') where the condition is no state switch.
        """
    def _state_switch_residual_values(self, condition_src: str, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> tuple[float, float]:
        """
        Testing hook (issue #1669): (compiled, as written) values of a state switch's residual at time t and species concentrations conc, the model synced there whole: what the run reads, and the residual's text compiled as it is. It leaves the model's species at conc, and compiles a new expression on each call.
        """
    def _trigger_read_plan(self) -> dict:
        """
        The observables and functions the read-ahead refreshes to read the event triggers, or full=True where it syncs the model whole (issue #1278).
        """
    def _trigger_read_plan_values(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> tuple[list[float], list[float]]:
        """
        Function values after the read-ahead's refresh at (t, conc), and after a whole evaluation there; the model is left as it was (issue #1278).
        """
    def add_table_function_arrays(self, name: str, xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], index_name: str = 'time', method: str = '') -> None:
        """
        Add a table function from arrays
        """
    def add_table_function_file(self, name: str, filepath: str, index_name: str = 'time', method: str = '') -> None:
        """
        Add a table function from a .tfun file
        """
    def assign_state(self, state: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
        """
        set_state() as a caller assigns the state (Model.set_state): each species the write changes is marked superseded (ic_superseded_species) exactly where its new value is not its declared initial condition's, and one it leaves as it is keeps its mark (issue #2120). set_state() itself marks nothing: the solvers write and put back states through it.
        """
    def clone(self) -> NetworkModel:
        """
        Deep copy the model (for parallel workers)
        """
    def codegen_data(self) -> dict:
        """
        Return model data for code generation
        """
    def codegen_data_key_stream(self) -> bytes:
        """
        The first part of codegen_key_stream() alone, the bytes for codegen_data(): what a library that reads no Jacobian is keyed on (issue #2371).
        """
    def codegen_jacobian_plan(self) -> dict:
        """
        Dense analytical-Jacobian scatter plan (Elementary + MM, rows resolved) for the codegen .so. GH #76 Task 4.
        """
    def codegen_key_stream(self) -> bytes:
        """
        The bytes the structural codegen cache key hashes for codegen_data() (less each parameter's value and species' initial_amount), codegen_jacobian_plan() and functional_jacobian_context(), in that order: what bngsim._codegen._canon_update writes for them, made from the same walk (issue #820).
        """
    def compute_derivs(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> numpy.typing.NDArray[numpy.float64]:
        """
        dy/dt at (t, conc) as a float64 ndarray (n_species,): the interpreted RHS the CVODE callback evaluates, with the same observable/function refresh (rhs_evaluates_observables) against the live parameters. Leaves the stored concentrations untouched. Issue #523.
        """
    def compute_propensities(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> numpy.typing.NDArray[numpy.float64]:
        """
        Every reaction's SSA propensity at (t, conc) as a float64 ndarray (n_reactions,): the SSA loop's observable/function refresh followed by compute_propensity per reaction. SSA volume convention (amount/time), not the ODE rate. Issue #523.
        """
    def compute_propensity(self, rxn_index: typing.SupportsInt | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> float:
        """
        One reaction's SSA propensity at conc (0-based rxn_index), reading the observable totals and function-bound parameters the model currently holds — the per-reaction body of the SSA propensity pass, without its refresh. Use compute_propensities for the refreshed vector. Issue #523.
        """
    def conservation_law_drift(self) -> tuple[int, float, float]:
        """
        (law, drift, size): the first conservation law whose total the right-hand side does not keep, asked at two states off the model's own, with the rate at which the total moves there and the size of the fluxes through the species it holds. law is -1 where every law is kept. Issue #758.
        """
    def conservation_law_members(self) -> list[list[int]]:
        """
        For each conservation law, the 0-based indices of the species it holds: those whose coefficient, over the species' volume, is not rounding beside the law's largest. Issue #758.
        """
    def copy_run_state_from(self, src: NetworkModel) -> None:
        """
        Stand where src stands, as clone() copies it: the species, the clock, the initial-condition baseline save_concentrations() set, and the flags and dx/dθ seeds that go with them. For a model and its held copy, which hold the same species in the same order (issue #2052).
        """
    def dual_lead_evaluations(self) -> int:
        """
        How many evaluations the dual-number fills have run on duals that hold a leading term since the model's dual evaluation was last built: one for each column or parameter at which a leading term begins (a pole or a fold at a species at 0), and none for any other (issue #2279). For tests.
        """
    def dual_unsupported_reason(self) -> str:
        """
        Empty where the model's right-hand side and functions can be evaluated on dual numbers (issue #1330); else what it lacks.
        """
    def evaluate_over_times(self, expression: str, times: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], shift: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> numpy.typing.NDArray[numpy.float64]:
        """
        The value of an expression at each of `times`, with the clock set to that time and everything else as it stands, in the evaluator's own arithmetic. For a text that reads the clock, parameters and builtins only (a rate law's condition on time): a function slot, an observable or a species is read at its present value, not at the time asked. The clock is put back before returning. `shift` is the value of the variable `bngsim_scan_shift_` meanwhile, for a text written over a counter as `time() + bngsim_scan_shift_`. Raises if the expression does not compile.
        """
    def event_carry(self) -> typing.Any:
        """
        The event state the last run left for a run that continues it (issue #693): None, or (t, trigger truth per event, [(event index, apply time, frozen values)] for the delayed executions not yet applied). After a held run that slid along a switch's threshold there is a fourth, what it leaves of that. A run starting at t continues it; any other run is a fresh start.
        """
    def event_carry_state(self) -> typing.Any:
        """
        The carry together with the trajectory's leg ends a rollback can return to (issue #693), opaque, for set_event_carry_state: what a protocol primitive that rewinds the state and the clock saves and puts back. With it, whether the state is an SSA run's counts (ssa_counts_stored, issue #1463), which goes with the state as the events do.
        """
    def event_sensitivity_unsupported_reason(self, sens_param_names: collections.abc.Sequence[str], event_time_compensated: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = []) -> str | None:
        """
        Return a reason string if any event blocks forward sensitivity for the given sensitivity-parameter names, else None (GH #212, issue #49, issue #144). event_time_compensated lists the 0-based indices of events whose ∂t*/∂p the caller supplies via SolverOptions.set_event_time_sens, which lifts the parameter-dependent-trigger refusal for exactly those.
        """
    def event_trigger_sources(self) -> list[str]:
        """
        Each event's trigger expression as the loader wrote it, in events() order (issue #49). The event-time sensitivity detector differentiates the trigger's threshold symbolically, so it needs the model's own spelling rather than the evaluator's preprocessed form.
        """
    def events_as_written(self) -> list:
        """
        Each event as the run reads it, in events() order (issue #1244): {id, trigger (as written), assignments [(0-based species index, value text)], delay, delay_expr, priority, priority_expr, persistent, initial_value, use_values_from_trigger_time, size_jump_compartment}. The texts are the evaluator's, '' where none is compiled. A schedule that reads a species only events write has its stops placed from when those events set it.
        """
    def events_with_runtime_event_time_sens(self) -> list[int]:
        """
        0-based indices of the events whose ∂t*/∂p the solver differentiates at each fire, by the implicit function theorem on the trigger's residual (issue #144). These are the state-dependent triggers — `v > 30` and friends — that reduce to a single relational comparison. The Python guard subtracts them from its own blocked set, so the core stays the one authority on which crossings are differentiable.
        """
    def fill_dense_analytical_jacobian(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> numpy.typing.NDArray[numpy.float64]:
        """
        The analytical Jacobian at (t, conc) as a float64 ndarray (n_species, n_species), J[i, j] = ∂f_i/∂x_j. Only the closed-form terms the model carries: check analytical_jacobian_complete first, or the matrix is partial. Issue #523.
        """
    def fill_dense_dual_jacobian(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], side: typing.SupportsInt | typing.SupportsIndex = 0) -> typing.Any:
        """
        The Jacobian at (t, conc), exact, by dual numbers through the interpreter (issue #1330), as a (float64 ndarray (n_species, n_species), tied, jumped) triple; None where the model has no dual evaluation (dual_unsupported_reason) or its values are not the right-hand side's. `tied` is whether the state sits where a law changes branch; `side` (0, 1, -1) decides such a point as the interpreter does, or from above or below along each column's direction, and `jumped` whether a law's value jumps there from that side.
        """
    def fill_dense_fd_jacobian(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> numpy.typing.NDArray[numpy.float64]:
        """
        The one-sided finite-difference Jacobian of compute_derivs at (t, conc) as a float64 ndarray (n_species, n_species), J[i, j] = ∂f_i/∂x_j, stepped by the steady-state solver's own rule. Issue #523.
        """
    def fill_dense_fd_jacobian_half_step(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], floored: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> tuple[numpy.typing.NDArray[numpy.float64], list[int]]:
        """
        The finite-difference Jacobian `floored` (fill_dense_fd_jacobian at the same point) with the columns of species far below the state's scale, and of species at 0, taken whole at half the floored step (fd_half_step_columns), and the species (0-based) whose columns were taken. Issue #1002.
        """
    def fill_dense_fd_jacobian_own_step(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], floored: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> tuple[numpy.typing.NDArray[numpy.float64], list[int]]:
        """
        The finite-difference Jacobian `floored` (fill_dense_fd_jacobian at the same point) with the columns of species far below the state's scale taken at their own step where the rules of fd_own_step_columns allow, and the species (0-based) whose columns that changed. Issue #1002.
        """
    def fill_sparse_analytical_jacobian(self, t: typing.SupportsFloat | typing.SupportsIndex, conc: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> numpy.typing.NDArray[numpy.float64]:
        """
        The analytical Jacobian at (t, conc) as the float64 value array (nnz,) of the CSC pattern jacobian_sparsity describes. Same completeness caveat as fill_dense_analytical_jacobian. Issue #523.
        """
    def functional_jacobian_context(self) -> dict:
        """
        Read-only context for the Python analytical-Jacobian differentiator (GH #76).
        """
    def get_concentration(self, name: str) -> float:
        """
        Get a single species concentration by name
        """
    def get_initial_state(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Bulk-copy the IC baseline (species[].initial_conc) into a new float64 ndarray, ordered like species_names(). This is what reset() restores the live state to, so get_state() != get_initial_state() marks species whose initial condition an assignment has superseded — the rows whose parameter-graph ∂x_i(0)/∂p seed no longer applies (GH #113) — with ic_superseded_species, which holds those a set_param has moved the condition onto since (issue #2120).
        """
    def get_param(self, name: str) -> float:
        """
        Get a parameter value by name
        """
    def get_param_values(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Bulk-copy every parameter's value into a new float64 ndarray, ordered like param_names: what get_param returns for each, in one call (issue #1703).
        """
    def get_state(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Bulk-copy all species concentrations into a new float64 ndarray, ordered like species_names(). O(n_species), one Python call (GH #102).
        """
    def last_functional_jacobian_decline(self) -> typing.Any:
        """
        Why the last set_functional_jacobian call returned False, or None after one that returned True (issue #534). A dict: 'kind' ('fd_mismatch', 'nonfinite_entry', 'term_outside_pattern', 'compile_failed', 'bad_reaction_index', 'bad_observable_index', 'baked_volume', 'no_sparsity'); 'rxn_idx', 'per_observable' and 'target_idx' for the term the decline came from; 'row' and 'col' (0-based species indices) for the entry; 'probe' (0 is the seed state), 'analytical' and 'finite_difference' for the self-check's verdicts; 'n_nonfinite' for how many entries were non-finite; 'detail' for a compiler's message.
        """
    def note_ssa_rates_declined(self) -> None:
        """
        Record that the writer of compiled SSA rates declined this model (issue #2371).
        """
    def pending_sensitivity_seed(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        The pending carry-over forward-sensitivity seed dx/dθ as an (n_species, n_params) ndarray, or shape (0, 0) when none is pending. Columns are pending_sensitivity_seed_param_names() (GH #210).
        """
    def pure_sink_species(self) -> list[int]:
        """
        0-based indices of write-only accumulator (pure sink) species
        """
    def rateof_ring_refusal(self) -> str:
        """
        Why the model's right-hand side cannot be evaluated, where the reason is a ring of derivatives that read each other's rateOf (an algebraic loop, lanl/bngsim#991): the text names the species. Empty for every other model.
        """
    def reported_volume_factors(self) -> list[float]:
        """
        Per-reported-species volume_factor (V_c), in reported-species order.
        """
    def reset(self) -> None:
        """
        Reset species to initial concentrations
        """
    def reset_rhs_counters(self) -> None:
        """
        Reset the RHS instrumentation counters to zero.
        """
    def rewind_event_carry(self, t: typing.SupportsFloat | typing.SupportsIndex) -> int:
        """
        Move the events to the trajectory's leg end at time t, for a caller that rolls the clock there (issue #693): 1 when there is one, -1 when t is older than the retained leg ends and some were dropped, 0 otherwise. Nothing changes unless 1.
        """
    def save_concentrations(self) -> None:
        """
        Snapshot current concentrations as new initial state
        """
    def set_concentration(self, name: str, value: typing.SupportsFloat | typing.SupportsIndex, rule_value: bool = False) -> None:
        """
        Set a single species concentration by name. Raises ValueError for a value-changing write to a species an assignment rule defines, unless `rule_value=True`: the write a run makes of the rule's own value.
        """
    def set_event_carry(self, carry: typing.Any) -> None:
        """
        Install a carry in event_carry()'s form (None: a fresh start). Checked against this model's events.
        """
    def set_event_carry_state(self, state: typing.Any) -> None:
        """
        Put back what event_carry_state() returned (None clears).
        """
    def set_function_eval_expression(self, name: str, expression: str) -> bool:
        """
        Point a function's VALUE at a different expression and recompile its evaluator (issue #333), leaving the declared expression — the one that gets differentiated — untouched. Returns False if no function by that name exists; raises if the replacement does not compile, leaving the original in place. The one caller is the zero-base logarithm guard, which rewrites S^n*ln(S) to its limit at S == 0: the rewrite is symbolic and so lives in Python, while .net models are built entirely in C++, leaving no build-time seam to apply it at. The two expressions stay separate because the guarded form carries a state-dependent condition (S == 0) that the forward-sensitivity path reads as a moving state switch and refuses (the #52 / #150 machinery), so overwriting the declared law would trade a NaN at one point for a declined analytic sensitivity RHS over the whole run.
        """
    def set_functional_jacobian(self, terms: list) -> bool:
        """
        Compile and attach symbolically-derived Functional Jacobian terms (GH #76). Returns True if the analytical Jacobian was populated; last_functional_jacobian_decline() says why it was not.
        """
    def set_param(self, name: str, value: typing.SupportsFloat | typing.SupportsIndex, force_override: bool = False) -> None:
        """
        Set a parameter value by name. `force_override=True` pins a derived (expression-backed) parameter to the literal regardless of its value, permanently for this model object (issue #188); an ordinary write overrides only while the value differs from the expression's, so it round-trips.
        """
    def set_params(self, params: dict) -> None:
        """
        Set multiple parameters from a dict
        """
    def set_pending_sensitivity_seed(self, seed: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], param_names: collections.abc.Sequence[str], end: SensitivitySeedEnd | None = None) -> None:
        """
        Install a carry-over forward-sensitivity seed dx/dθ from an (n_species, n_params) ndarray whose columns are ``param_names``, as a subsequent carry_sensitivities=True run would consume. This is the write half of pending_sensitivity_seed(): it lets a protocol primitive restore a species state TOGETHER WITH its θ-derivative — set_state()/restore_concentrations() alone drop the derivative, which is what blocked carrying sensitivities from a pre-equilibration into a parameter scan (GH #81). ``end`` is how the run that left the seed ended, by default that of the seed already pending. An empty array with empty param_names clears the pending seed.
        """
    def set_pole_guards(self, guards: collections.abc.Sequence[tuple[collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], str, str, str, collections.abc.Sequence[collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]]]]) -> None:
        """
        Set the quotients an ODE run watches for a step across a pole (issue #1339): one (numerator program, denominator program, owner, text, denominator text, rate programs) per quotient, each program a list of (kind, index, value) operations and each rate one of a reaction that reads the quotient, empty for one that is no program (bngsim._pole_guards). Replaces any set before.
        """
    def set_species_continuous(self, species_idx0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Issue #1510: mark a loaded species slot a continuous quantity rather than a molecule count, so SSA/PSA do not round it to a whole number (as ModelBuilder.set_species_continuous does while a model is built). Model.from_net marks an sbml_to_net network's assignment-rule targets. No-op if species_idx0 is out of range.
        """
    def set_state(self, state: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
        """
        Bulk-assign all species concentrations from a 1-D float64 ndarray, ordered like species_names(). O(n_species), one Python call (GH #102).
        """
    def species_is_reactant(self, name: str) -> bool:
        """
        Whether some reaction's rate is taken times the species' slot: it lists the species among its reactants and multiplies its rate by them.
        """
    def ssa_start_amounts(self, t: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        The amount of each species an SSA run starting at t counts, before it rounds them, ordered like species_names(): the stored value times volume_factor, but for a concentration species in a compartment whose size moves, the stored value times the size at t unless the state is an SSA run's counts already (issue #1754). Leaves the model as it was.
        """
    def state_switch_residual(self, condition_src: str) -> tuple[str, str]:
        """
        Resolve one rate-law condition atom as a state switch (issue #150), returning (residual_source, why_not). A non-empty residual means the solver can locate this crossing as a root and differentiate dt*/dθ there, so the saltation jump (f⁻−f⁺)·dt*/dθ WILL be applied and the condition needs no refusal; an empty one comes with the reason it is not one — a conjunction, a negation, a comparison one of whose sides is itself a comparison (its residual would be a difference of two booleans, a step with no gradient), or a comparison that reads no live model state. The residual identifies the CROSSING rather than its spelling, so `X<1`, `X<=1` and `X==1` all return the same string and callers dedupe on it. An equality is admitted here and refused by the event-trigger path, which needs a rising edge rather than a surface (issue #381). This is the one authority: the codegen gate and the run-time detector both ask it, so neither can classify a condition the other would not.
        """
    def stoichiometry(self) -> dict:
        """
        The StoichEntry list as three parallel arrays — species_index and reaction_index (int64, 1-BASED, as the C++ struct holds them) and coefficient (float64, the NET coefficient: products positive, reactants negative, one entry per (species, reaction) pair). Issue #523.
        """
    @property
    def _branch_values(self) -> list[float]:
        """
        The branch slots of a held copy, in their order (empty on any other model).
        """
    @property
    def advanced_since_baseline(self) -> bool:
        """
        True iff a run() has advanced the species state since it was last at the IC baseline: set at each run's state write-back, cleared by reset() and save_concentrations(), left as it is by set_concentration() / set_state(), copied by clone(). Where ic_state_dirty is about θ, this is about the initial-condition axis: sensitivity_ic seeds e_k from the baseline plus literal changes, as on a fresh model, and raises from a state a run moved off the baseline (issue #1528). Writable so a protocol primitive that puts a captured state back can put the flag back with it.
        """
    @advanced_since_baseline.setter
    def advanced_since_baseline(self, arg1: bool) -> None:
        ...
    @property
    def analytical_jacobian_complete(self) -> bool:
        """
        True iff the analytical Jacobian covers every reaction (Elementary + attached Functional terms). GH #76.
        """
    @property
    def compartment_ic_sens_seeds(self) -> list:
        """
        List of (species_idx0, volume_param_idx0, d_ic_d_volume) triples for the species whose stored initial condition is an amount over a writable compartment size, so that x(0) = A/V and ∂x(0)/∂V = −x(0)/V (issue #170 stage 3). Empty for .net, for a model with no writable size, and after save_concentrations().
        """
    @property
    def conservation_laws(self) -> dict:
        """
        Conservation laws detected from stoichiometry matrix
        """
    @property
    def current_time(self) -> float:
        """
        The model's clock: the time its stored state is at, which a run's write-back sets and reset() puts at 0. get_concentration and set_concentration read the size of a compartment an assignment rule sets at it, over an SSA run's state (issue #1754). Writable so a primitive that puts a state back can put its time back with it.
        """
    @current_time.setter
    def current_time(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def event_assigned_species(self) -> list[int]:
        """
        Sorted 0-based indices of every species some event assigns (issue #733): such a species is reset by the event, so its value is not time plus a constant even where its right-hand side is 1.
        """
    @property
    def event_size_jump_compartments(self) -> list[str]:
        """
        Per event, the compartment whose piecewise assignment-rule size jumps where the event rescales its concentrations (issue #1054), or '' for an event of the model's own. n_events counts both.
        """
    @property
    def events_draw(self) -> bool:
        ...
    @property
    def function_eval_expressions(self) -> list[str]:
        """
        Per-function evaluation expression, parallel to ``function_names``. Empty where the value is computed from the declared expression, which is every function the issue #333 zero-base logarithm guard did not rewrite.
        """
    @property
    def function_expressions(self) -> list[str]:
        """
        Defining expression of each function, parallel to ``function_names``. Exists so the issue #333 zero-base logarithm guard can test every rate law for a logarithm without building the whole ``functional_jacobian_context()``, whose function_map runs to tens of thousands of entries on a genome-scale model and would be paid on every Model construction.
        """
    @property
    def function_names(self) -> list[str]:
        """
        Names of the model's functions, in declaration order. Each also names a parameter slot holding its evaluated value, which ``param_is_internal`` flags and ``primary_param_names`` omits (issue #227).
        """
    @property
    def function_pass_count(self) -> int:
        """
        Number of evaluate_functions passes so far, from the RHS or elsewhere; passes over part of the functions (a read plan, the deferred ones) are not counted. Recording a row's functions is one on the interpreter and none with the compiled output evaluator, on either path (issue #2162); a check the run makes at the row counts its own, as a state switch's rest check does where it reads the flow near the switch's surface. Not reset by reset_rhs_counters.
        """
    @property
    def function_species_reads(self) -> dict:
        """
        The species each function reads, by function name: 0-based species indices, sorted, through the observables, functions and table-function indexes it names and the rates it reads, as the Jacobian's pattern reads them (issue #2034).
        """
    @property
    def functions_reading_clock(self) -> list[str]:
        """
        The functions whose value moves with the clock (issue #961), by name: a steady state reports each as NaN.
        """
    @property
    def functions_use_time(self) -> bool:
        """
        Whether any function's value can move with simulation time alone (issue #654). Gates the SSA's time-dependent sub-stepping.
        """
    @property
    def has_baseline_sensitivity_seed(self) -> bool:
        """
        True iff the IC baseline itself carries a dx/dθ — i.e. save_concentrations() redefined the baseline to a pre-equilibrated state, so reset() returns to a θ-dependent initial condition and restores its derivative with it (GH #81).
        """
    @property
    def has_pending_sensitivity_seed(self) -> bool:
        """
        True iff a forward-sensitivity carry-over seed (dx/dθ) from a prior phase is pending, ready to seed a carry_sensitivities=True run (GH #210).
        """
    @property
    def ic_baseline_saved(self) -> bool:
        """
        True once save_concentrations() has redefined the IC baseline (species[].initial_conc) to a captured state, so it is no longer the initial condition the .net / SBML input declares. From that point set_param() stops re-resolving parameter-named species ICs (issue #79) rather than overwrite a pre-equilibrated baseline; use set_concentration() to dose such a protocol. Latching — there is no un-save — and carried by clone().
        """
    @property
    def ic_state_dirty(self) -> bool:
        """
        True iff the current species state is carried-over dynamics from a previous run() (not a fresh initial condition). Forward sensitivities requested on a dirty state require carry_sensitivities=True (else they raise). reset() sets it to the IC baseline's own: clear for the declared ICs and for a baseline saved from a state no run advanced, set for one that carries its own dx/dθ (GH #81) or was saved from an advanced state (issue #1528). save_concentrations() leaves it as it is. Writable so a protocol primitive that restores a snapshot together with its dx/dθ (Simulator.parameter_scan) can put the flag back as it found it; setting it by hand otherwise just re-arms (or defeats) the raise.
        """
    @ic_state_dirty.setter
    def ic_state_dirty(self, arg1: bool) -> None:
        ...
    @property
    def ic_superseded_species(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        The 0-based species (int64 ndarray) whose declared initial condition an assignment has superseded: set_concentration() or Model.set_state() gave each a value its initial condition did not give it then. Its parameter-graph sensitivity seed is dropped and set_param() does not re-dose it, even where a later set_param() moves the condition onto the same value (issue #2120). Cleared by reset() and save_concentrations(), and for a species by an assignment that changes it to the value its condition gives; left as it is by an assignment that does not change the species, and by set_state(), which the solvers write through; copied by clone(). Writable so a protocol primitive that puts a captured state back can put the marks back with it.
        """
    @ic_superseded_species.setter
    def ic_superseded_species(self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.int64]) -> None:
        ...
    @property
    def jacobian_sparsity(self) -> dict:
        """
        The structural Jacobian sparsity pattern in CSC form: n, nnz, density, col_ptrs (n+1, int64) and row_indices (nnz, int64), copied. Conservative for a model with Functional rate laws. Issue #523. Also lu_fill_estimate: nnz(L+U)/n^2 KLU's symbolic analysis predicts for the Newton matrix, which the linear-solver routing consults (-1 on a build without KLU).
        """
    @property
    def load_warnings(self) -> list[str]:
        ...
    @property
    def n_discontinuity_triggers(self) -> int:
        ...
    @property
    def n_events(self) -> int:
        ...
    @property
    def n_functions(self) -> int:
        ...
    @property
    def n_observables(self) -> int:
        ...
    @property
    def n_parameters(self) -> int:
        ...
    @property
    def n_reactions(self) -> int:
        ...
    @property
    def n_species(self) -> int:
        ...
    @property
    def n_table_functions(self) -> int:
        ...
    @property
    def observable_names(self) -> list[str]:
        ...
    @property
    def param_expressions(self) -> list[str]:
        """
        Per-parameter defining expression string, parallel to ``param_names`` (empty for primary/constant parameters). Used by the codegen sensitivity layer to chain-rule ∂(derived IC)/∂primary for derived-parameter species initial conditions (issue #43).
        """
    @property
    def param_is_compartment_size(self) -> list[bool]:
        """
        Per-parameter flag, parallel to ``param_names``: True for an SBML compartment size. Issue #170 made such a parameter writable (the storage convention is re-derived from it), but it is not yet DIFFERENTIABLE, so forward sensitivity still refuses the column. All False for .net models and for every compartment promoted to a species (rate-rule / event-resized), which is not a parameter at all.
        """
    @property
    def param_is_expression(self) -> list[bool]:
        """
        Per-parameter ``is_expression`` flag (True for derived ConstantExpression parameters such as BNG2.pl-emitted ``_rateLaw{N}``). Derived means the expression references another of the model's symbols, which is what makes the chain rule necessary; a constant written as arithmetic (``gamma 1/7``) is folded at build and reports False (issue #227).
        """
    @property
    def param_is_internal(self) -> list[bool]:
        """
        Per-parameter flag, parallel to ``param_names``: True for a slot bngsim synthesized, which is not a knob of the model. Two kinds — issue #170's ``_V0_<comp>``, a load-time constant other expressions are normalised against, and issue #227's backing slot for a function's evaluated value, which every model with a ``functions`` block carries one of per function. Excluded from ``primary_param_names``; ``set_param`` refuses a value-changing write.
        """
    @property
    def param_names(self) -> list[str]:
        """
        List of all parameter names
        """
    @property
    def param_volume_write_refused(self) -> list[bool]:
        """
        Per-parameter flag, parallel to ``param_names``: True for the residue of compartment sizes issue #170 could NOT make live, whose value-changing write ``set_param`` still refuses — an assignment-rule compartment, or one whose storage divide a mass-action reaction shares across two compartments. A subset of ``param_is_compartment_size``; all False for .net models.
        """
    @property
    def pending_sensitivity_seed_end(self) -> SensitivitySeedEnd:
        """
        How the run that left pending_sensitivity_seed() ended: a copy, to hand back to set_pending_sensitivity_seed() with the seed.
        """
    @property
    def pending_sensitivity_seed_param_names(self) -> list[str]:
        """
        Parameter names labeling the columns of pending_sensitivity_seed() (GH #210).
        """
    @property
    def pole_guards(self) -> list:
        """
        The quotients set_pole_guards set, as (owner, text, denominator text).
        """
    @property
    def public_observable_indices(self) -> list[int]:
        """
        Issue #2018: the 0-based observables a result reports, in their order (the internal __bngsim_ ones left out).
        """
    @property
    def rate_laws_read_clock(self) -> bool:
        """
        Whether a reaction's rate reads the clock, through time, a time-indexed table, or a function or derived parameter that does; a rate accessor is not the clock (issue #961). A model whose rates read none has a steady state to solve for.
        """
    @property
    def read_walk_count(self) -> int:
        """
        Number of times this model walked its function bodies for what the SSA's rates and function groups read (issue #2349). The answers are kept until a body changes and shared with clones made before then, so an engine per batch row walks once in all.
        """
    @property
    def reported_species_indices(self) -> list[int]:
        """
        Issue #2018: the 0-based state entries a result reports as its species columns, in their order.
        """
    @property
    def rhs_eval_count(self) -> int:
        """
        Number of RHS (compute_derivs_core) evaluations so far.
        """
    @property
    def rhs_evaluates_observables(self) -> bool:
        """
        Whether compute_derivs_core refreshes observables/functions on the RHS (true iff the model has functions; false for pure mass-action).
        """
    @property
    def rhs_observable_eval_count(self) -> int:
        """
        Number of RHS evaluations that ran update_observables + evaluate_functions.
        """
    @property
    def species_ic_param_ref_divisors(self) -> list[float]:
        """
        The divisor resolve_ic_from_param applies to each ``species_ic_param_refs`` entry, in the same order: the compartment volume for an amount_valued species (whose IC parameter names an amount over a stored amount/V), else 1.0. The IC-seed chain rule scales each ∂(IC parameter)/∂primary by its reciprocal (issue #170 stage 3).
        """
    @property
    def species_ic_param_refs(self) -> list:
        """
        List of (species_idx0, param_idx0) pairs recording each species whose initial concentration is set by a parameter reference in the .net ``begin species`` block. Consumed by the forward-sensitivity IC-seed chain rule (issue #43).
        """
    @property
    def species_is_fixed(self) -> list[bool]:
        """
        Per-species flag, in species order: True for a $-prefixed boundary species, whose derivative the RHS zeroes and which the SSA step never updates. Issue #523.
        """
    @property
    def species_names(self) -> list[str]:
        ...
    @property
    def ssa_counts_stored(self) -> bool:
        """
        True iff the species state is one an SSA/PSA run wrote back, which holds a concentration species in a compartment whose size moves as its count over the load-time size; otherwise such a species holds its concentration, and a run turns it into a count at the size the compartment has at its start (issue #1463). Set by an SSA run, cleared by an ODE run, put back by reset() from the baseline save_concentrations() took. Writable so a snapshot of the state can carry it.
        """
    @ssa_counts_stored.setter
    def ssa_counts_stored(self, arg1: bool) -> None:
        ...
    @property
    def ssa_rates_declined(self) -> bool:
        """
        Whether the writer of compiled SSA rates declined this model, or the one it was cloned from, since its definitions last changed (issue #2371).
        """
    @property
    def ssa_reads_clock(self) -> bool:
        """
        Whether a reaction rate or an event trigger reads the clock, or the model has a rate rule (whose target may be a clock): the SSA then needs the model's breakpoints (issue #719). Decided from the model's text.
        """
    @property
    def state_reads_clock(self) -> bool:
        """
        Whether the clock reaches what a steady state solves for or reports as the state (issues #710, #961): a rate law, a species an assignment rule reports, or a compartment size. find_steady_state refuses such a model, and a time course's early stop is held off for it; a function that only reports is none of these.
        """
    @property
    def table_function_names(self) -> list[str]:
        ...
    @property
    def table_function_tables(self) -> list:
        """
        Every table function with its table: [{name, index_kind ('time', 'parameter', 'function' or 'observable'), index_param_idx, index_obs_idx, index_func_idx, method ('linear' or 'step'), xs, ys, read}], in dispatch-id order. A 'parameter' is a slot no function owns; a table over a model function is 'function' (issue #965). The knots of a table read on the clock are where its value (step) or slope (linear) breaks, and Simulator.run stops the integration on each (issue #709). 'read' is whether an expression of the model calls the table: true for one its source declares, false for one added after load (issue #772).
        """
    @property
    def uses_rateof(self) -> bool:
        """
        Whether the model uses the SBML rateOf csymbol (GH #106).
        """
class NfsimSimulator:
    def __init__(self, xml_path: str) -> None:
        """
        Create an NFsim simulator from a BNG XML file path
        """
    def _set_traversal_limit_unchecked(self, limit: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        For tests: set_traversal_limit(limit) with no refusal, to show what a refused limit does to a run. set_traversal_limit() restores the check.
        """
    def add_molecules(self, molecule_type_name: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Add count molecules of named type in default (unbound) state
        """
    def add_species(self, pattern: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Add count exact single-molecule BNGL species instances
        """
    def automatic_traversal_limit(self) -> int | None:
        """
        The traversal limit NFsim's command line sets for this model without -utl: one more than the molecules in its largest pattern, or None (no limit) where a rule or Molecules observable joins molecules with '.' and no bond, a rule moves a whole complex, or the model has no pattern. Such a '.' or move in a rule whose rate parameter is 0 at the load counts here, where the command line drops the rule, since set_param can switch it on. Loads the XML the first time unless a run or session has.
        """
    def check_traversal_limit(self) -> None:
        """
        Raise UsageError if a load of the model refuses the limit set_traversal_limit() set: a limit below automatic_traversal_limit(), or any where NFsim looks at whole complexes. Loads the XML as automatic_traversal_limit() does.
        """
    def clear_param_overrides(self) -> None:
        """
        Clear all parameter overrides
        """
    def destroy_session(self) -> None:
        """
        Destroy the current session, freeing the NFsim System
        """
    def evaluate_expression(self, expr: str, extra: collections.abc.Mapping[str, typing.SupportsFloat | typing.SupportsIndex] = {}) -> float:
        """
        Evaluate a BNG expression with current overrides (and optional extra bindings)
        """
    def get_molecule_count(self, molecule_type_name: str) -> int:
        """
        Get current molecule count for named type
        """
    def get_observable_names(self) -> list[str]:
        """
        Get observable names (session must be active)
        """
    def get_observable_values(self) -> list[float]:
        """
        Get current observable values (session must be active)
        """
    def get_parameter(self, name: str) -> float:
        """
        Get a parameter value by name (session must be active)
        """
    def get_species_count(self, pattern: str) -> int:
        """
        Get current count for an exact single-molecule BNGL species pattern
        """
    def has_saved_concentrations(self, label: str = '') -> bool:
        """
        Whether a save_concentrations() snapshot is available to restore under 'label'
        """
    def has_session(self) -> bool:
        """
        Whether a session is currently active
        """
    def initialize(self, seed: typing.SupportsInt | typing.SupportsIndex = 42) -> None:
        """
        Initialize a simulation session (parse XML, seed RNG, prepare)
        """
    def remove_species(self, pattern: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Remove count exact single-molecule BNGL species instances
        """
    def restore_concentrations(self, label: str = '') -> None:
        """
        Restore the molecular state captured by save_concentrations() into slot 'label' (BNG resetConcentrations()). Raises if none saved under 'label'.
        """
    def rounded_seed_amounts(self) -> list:
        """
        The seed species the last run() or initialize() started at a whole count because their amounts were not whole numbers, as (species, amount, count, set_by_caller) in the XML's order; empty before the first of either (issue #1954).
        """
    def run(self, times: TimeSpec, seed: typing.SupportsInt | typing.SupportsIndex = 42, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> ResultCore:
        """
        Run NFsim simulation with deterministic seed (releases GIL). timeout_seconds > 0 enables a wall-clock budget checked between output points; on overrun, raises bngsim.SimulationTimeout.
        """
    def save_concentrations(self, label: str = '') -> None:
        """
        Snapshot the live System's molecular state into the named slot 'label' for later in-process restore (BNG saveConcentrations()). Each label owns its own snapshot; '' is the default/unlabeled slot.
        """
    def save_species(self, path: str) -> None:
        """
        Write the live System's molecular species to a BNG-format .species file
        """
    def saved_concentration_labels(self) -> list[str]:
        """
        Sorted names of currently-held save_concentrations() slots ('' = default)
        """
    def set_block_same_complex_binding(self, enabled: bool) -> None:
        """
        Block same-complex binding (NFsim CLI -bscb). Default: false.
        """
    def set_connectivity(self, enabled: bool) -> None:
        """
        Enable or disable NFsim connectivity inference at XML initialization
        """
    def set_molecule_limit(self, limit: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set global molecule limit (default: INT_MAX, no artificial limit)
        """
    def set_nfsim_v1143_compat(self, enabled: bool) -> None:
        """
        Enable or disable NFsim v1.14.3 selector compatibility mode
        """
    def set_param(self, name: str, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set a parameter override (applied before each run)
        """
    def set_species_amounts(self, amounts: collections.abc.Mapping[str, typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        Seed amounts for the next run by <Species id=>, replacing any set before
        """
    def set_species_count(self, pattern: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set count for an exact single-molecule BNGL species pattern
        """
    def set_traversal_limit(self, limit: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the universal traversal limit (NFsim CLI -utl N). Negative = the limit NFsim's command line sets without -utl (automatic_traversal_limit()).
        """
    def simulate(self, t_start: typing.SupportsFloat | typing.SupportsIndex, t_end: typing.SupportsFloat | typing.SupportsIndex, n_points: typing.SupportsInt | typing.SupportsIndex, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0, relative_time: bool = False, sample_times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = []) -> ResultCore:
        """
        Simulate from t_start to t_end, capturing n_points snapshots. timeout_seconds > 0 enables a wall-clock budget checked between output points; on overrun, raises bngsim.SimulationTimeout and the session must be destroyed before reuse. relative_time=true offsets the returned time axis to start at 0 (matching BNG2.pl simulate_nf convention) without changing the internal NFsim clock. sample_times (non-empty) overrides the uniform grid: the result is labelled with exactly those sorted absolute times and the live clock advances by their span from the current session time.
        """
    def step_to(self, time: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance simulation to target time (no output, state preserved)
        """
    @property
    def xml_path(self) -> str:
        """
        Path to the XML file
        """
class ResultCore:
    def __init__(self) -> None:
        ...
    def _take_sensitivity_block(self, name: str) -> numpy.typing.NDArray[numpy.float64]:
        """
        The sensitivity block the property `name` copies, moved out of this result (issue #2553): the property raises from then on. Internal.
        """
    def drop_outputs(self) -> None:
        """
        Drop the observables and the functions, with their names and output sensitivities, in place (issue #2164): a run asked for its species alone, run(record='species'), keeps the time, the species and their sensitivities.
        """
    def keep_rows(self, begin: typing.SupportsInt | typing.SupportsIndex, end: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Keep only rows [begin, end) of every recorded block, in place (issue #2012): the rows a run walked to integrate its whole interval and was not asked to report.
        """
    def to_cdat(self, path: str) -> None:
        """
        Export species in BNG .cdat format
        """
    def to_gdat(self, path: str, print_functions: bool = False, print_rate_laws: bool = False) -> None:
        """
        Export observables in BNG .gdat format. Function headers are bare (no '()') and identical across methods. With print_functions=True, append user-named function columns; with print_rate_laws=True, also append the auto-generated _rateLawN columns (still bare).
        """
    @property
    def expression_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def expression_names(self) -> list[str]:
        ...
    @property
    def expression_sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def expression_sensitivity_ic_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def gdat_expression_names(self) -> list[str]:
        ...
    @property
    def n_expressions(self) -> int:
        ...
    @property
    def n_observables(self) -> int:
        ...
    @property
    def n_reaction_stats(self) -> int:
        ...
    @property
    def n_sens_ic_species(self) -> int:
        ...
    @property
    def n_sens_params(self) -> int:
        ...
    @property
    def n_species(self) -> int:
        ...
    @property
    def n_times(self) -> int:
        ...
    @property
    def observable_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def observable_names(self) -> list[str]:
        ...
    @property
    def observable_sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def observable_sensitivity_ic_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def one_sided_switches(self) -> list[tuple[float, list[int], list[int]]]:
        """
        Switch times whose columns are one-sided derivatives, as (t, [param column], [direction]) with direction +1 for the parameter increased and -1 for it decreased (issue #1822).
        """
    @property
    def raw_expression_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def raw_expression_names(self) -> list[str]:
        ...
    @property
    def raw_n_expressions(self) -> int:
        ...
    @property
    def reaction_firing_counts(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def reaction_labels(self) -> list[str]:
        ...
    @property
    def reaction_propensity_integrals(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def sens_ic_species_names(self) -> list[str]:
        ...
    @property
    def sens_param_names(self) -> list[str]:
        ...
    @property
    def sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def sensitivity_ic_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def solver_stats(self) -> SolverStats:
        ...
    @property
    def species_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def species_names(self) -> list[str]:
        ...
    @property
    def ssa_diagnostics(self) -> SsaDiagnostics:
        ...
    @property
    def state_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def state_names(self) -> list[str]:
        ...
    @property
    def time(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
class RuleMonkeySimulator:
    def __init__(self, xml_path: str) -> None:
        """
        Create a RuleMonkey simulator from a BNG XML file path
        """
    def add_molecules(self, molecule_type_name: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Add count molecules of named type in default (unbound) state
        """
    def add_species(self, pattern: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Add count exact BNGL species instances
        """
    def clear_param_overrides(self) -> None:
        """
        Clear all parameter overrides
        """
    def current_time(self) -> float:
        """
        Get the active session current time
        """
    def destroy_session(self) -> None:
        """
        Destroy the current session
        """
    def evaluate_expression(self, expr: str, extra: collections.abc.Mapping[str, typing.SupportsFloat | typing.SupportsIndex] = {}) -> float:
        """
        Evaluate a BNG expression against the active session (optional extra bindings)
        """
    def get_molecule_count(self, molecule_type_name: str) -> int:
        """
        Get current molecule count for named type
        """
    def get_observable_names(self) -> list[str]:
        """
        Get observable names
        """
    def get_observable_values(self) -> list[float]:
        """
        Get current observable values
        """
    def get_parameter(self, name: str) -> float:
        """
        Get a parameter value by name
        """
    def get_species_count(self, pattern: str) -> int:
        """
        Get current count for an exact, fully-specified BNGL species pattern
        """
    def has_session(self) -> bool:
        """
        Whether a session is currently active
        """
    def initialize(self, seed: typing.SupportsInt | typing.SupportsIndex = 42, t_start: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Initialize a simulation session with the seed state at t_start on the model's clock
        """
    def load_state(self, path: str) -> None:
        """
        Load a session state
        """
    def remove_species(self, pattern: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Remove count exact BNGL species instances
        """
    def rounded_seed_amounts(self) -> list:
        """
        The seed species the next run() or initialize() starts at a whole count because their amounts are not whole numbers, as (species, amount, count, set_by_caller) in the XML's order, under the parameters and amounts set so far (issue #1954).
        """
    def run(self, times: TimeSpec, seed: typing.SupportsInt | typing.SupportsIndex = 42, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> ResultCore:
        """
        Run RuleMonkey simulation with deterministic seed (releases GIL). timeout_seconds > 0 enables a wall-clock budget polled by upstream every ~1024 SSA events; on overrun, raises bngsim.SimulationTimeout.
        """
    def save_species(self, path: str) -> None:
        """
        Write the live pool to a BNG-format .species file (readNFspecies-compatible)
        """
    def save_state(self, path: str) -> None:
        """
        Save the active session state
        """
    def seed_amounts(self) -> dict:
        """
        The amount each seed species starts the next run() or initialize() at, by <Species id=>, in the XML's order, under the parameters and amounts set so far: a whole count where it was rounded. A fixed ($) species is held at the same amount (issue #2193).
        """
    def set_molecule_limit(self, limit: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set global molecule limit
        """
    def set_param(self, name: str, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set a parameter override
        """
    def set_params(self, values: collections.abc.Mapping[str, typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        Set several parameter overrides as one change: the derived parameters are checked once, on the result, and a refusal sets nothing
        """
    def set_reads_clock(self, enabled: bool) -> None:
        """
        Whether the model reads the clock (default true): one-shot runs then run on the model's clock, else on time elapsed since t_start
        """
    def set_species_amounts(self, amounts: collections.abc.Mapping[str, typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        Seed amounts for the next run by <Species id=>, replacing any set before
        """
    def set_species_count(self, pattern: str, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set count for an exact BNGL species pattern (adds/removes the diff)
        """
    def simulate(self, t_start: typing.SupportsFloat | typing.SupportsIndex, t_end: typing.SupportsFloat | typing.SupportsIndex, n_points: typing.SupportsInt | typing.SupportsIndex, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0, sample_times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = []) -> ResultCore:
        """
        Simulate from t_start to t_end, capturing n_points snapshots. timeout_seconds > 0 enables a wall-clock budget polled by upstream every ~1024 SSA events; on overrun, raises bngsim.SimulationTimeout and the session must be destroyed before reuse. sample_times (non-empty) overrides the uniform grid: the result is labelled with exactly those sorted absolute times and the live session advances by their span from the current session time.
        """
    def step_to(self, time: typing.SupportsFloat | typing.SupportsIndex, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Advance simulation to target time without returning output. timeout_seconds > 0 enables a wall-clock budget; on overrun, raises bngsim.SimulationTimeout.
        """
    def unsupported_warnings(self) -> list[str]:
        """
        RuleMonkey's warning-level load diagnostics, each 'element: feature'
        """
    @property
    def xml_path(self) -> str:
        """
        Path to the XML file
        """
class SensitivitySeedEnd:
    """
    How the run that left a carry-over sensitivity seed ended.
    """
    @property
    def knows_jump(self) -> bool:
        """
        Whether it says what its switches did to the columns at that time.
        """
    @property
    def time(self) -> float:
        """
        The time it ended at, or NaN where that is not known.
        """
class SolverOptions:
    carry_sensitivities: bool
    codegen_c_source: str
    codegen_so_path: str
    continues_trajectory: bool
    force_dense_linear_solver: bool
    force_sparse_linear_solver: bool
    jacobian: str
    klu_ordering: str
    output_sens_functions: bool
    output_sens_observables: bool
    quiet_solver_errors: bool
    record_functions: bool
    record_observables: bool
    steady_state: bool
    def __init__(self) -> None:
        ...
    def set_crossing_probes(self, stops: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        """
        Set every fixed crossing of the run, one entry per (time, clock_species_index, threshold), without the merge that leaves set_crossing_stops one stop per instant. Stepping does not read it. The event sensitivity jump asks each fixed switch on an event's instant for its own jump (issue #767), and two conditions that cross together are two switches. Resolved by bngsim._switch_sensitivity.all_fixed_crossings.
        """
    def set_crossing_stops(self, stops: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], restarts: collections.abc.Sequence[bool] = []) -> None:
        """
        Set the model times a fixed time-dependent `piecewise`/`if()` branch flips at, so the integrator lands ON each crossing instead of trying to step over it (issue #305). A GH #72 discontinuity root cannot do this by itself: CVODE tests for a root only on a step it ACCEPTS, and where the jump is large enough that the error test rejects every step containing the crossing, t creeps to the last double below it and wedges at t + h == t without the root ever firing. Each entry is (time, clock_species_index, threshold); the clock index is -1 for a condition on literal simulation time, and otherwise names the counter species the condition thresholds, which run() lands on `threshold` at the stop so the restart reads the after-branch (issue #443). `restarts`, one bool per stop when given, says whether the integrator is restarted there (the default) or only made to end a step on it, for a time the right-hand side bends at without jumping (issue #709). Resolved by bngsim._switch_sensitivity.fixed_crossing_stops; empty (the default) leaves the integration loop untouched.
        """
    def set_event_time_sens(self, records: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]]]) -> None:
        """
        Set the event-time sensitivities ∂t*/∂p as (event_idx0, [∂t*/∂p per param column]) records (issue #49). An event whose trigger thresholds a fitted constant — `time >= T0` with T0 requested — fires at a time that moves with the parameter, so its forward-sensitivity jump carries two extra terms beyond the GH #212 state jump: s⁺ = ∂h/∂x·(s⁻ + f⁻·∂t*/∂p) + ∂h/∂p − f⁺·∂t*/∂p. Detection and the chain rule to fitted primaries are done by bngsim._switch_sensitivity; empty (the default) collapses the jump to the GH #212 form — except for a state-dependent trigger, whose ∂t*/∂p the solver differentiates at the fire instead (issue #144).
        """
    def set_held_equality_conditions(self, conditions: collections.abc.Sequence[str]) -> None:
        """
        Issue #1279: rate-law equalities over model state, as source text (`Bobs==0`), that a sensitivity run roots where the state leaves their surface. The run is refused there with SensitivityUnsupportedError where the rate laws reading one change and no jump at that instant covers it (issue #1228). Empty (the default) watches none.
        """
    def set_held_equality_inner(self, inner: collections.abc.Sequence[collections.abc.Sequence[str]]) -> None:
        """
        Parallel to set_held_equality_conditions (issue #1279): the state-switch conditions written inside each equality, whose crossing covers a leaving at the same instant.
        """
    def set_held_equality_reactions(self, reactions: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]]) -> None:
        """
        Parallel to set_held_equality_conditions (issue #1279): the 0-based reactions whose rate law reads each equality.
        """
    def set_ic_param_sens(self, triples: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        """
        Set the initial-condition sensitivity seeds ∂x_i(0)/∂p as (species_idx0, primary_param_idx0, ∂IC/∂primary) triples (issue #43). Computed by the Python codegen layer via the sympy derived-parameter chain rule so a species IC named by a derived (ConstantExpression) parameter — e.g. Rtot = R0 — seeds the forward sensitivity w.r.t. the underlying primary. When set, these replace the model's species_ic_param_refs() identity seeding entirely (they already cover direct-parameter ICs with coefficient 1).
        """
    def set_jax_jac_fn(self, fn: typing.Any) -> None:
        """
        Set JAX AD Jacobian callback. fn(t, y_array) -> flat_jac_array (col-major)
        """
    def set_sensitivity_error_control(self, error_control: bool) -> None:
        """
        Include sensitivities in error test (default: true)
        """
    def set_sensitivity_ic(self, species: collections.abc.Sequence[str]) -> None:
        """
        Set species names for forward initial-condition sensitivity. Each named species's IC contributes a sensitivity column dY(t)/dY_k(0); the variational ODE has zero source term and is integrated by the codegen sens RHS, so codegen must be enabled for IC-sens workflows.
        """
    def set_sensitivity_method(self, method: str) -> None:
        """
        Set the CVODES corrector strategy for the coupled state + sensitivity ODE system. Both modes integrate state and all sensitivity equations as one extended ODE in a single CVODES pass; they differ only in how each step's nonlinear solve is structured.
        
          'staggered' (default, CV_STAGGERED): state first, then sensitivities as a separate solve. Two smaller nonlinear solves per step. Often more robust for stiff or large systems; CVODES' default.
          'simultaneous' (CV_SIMULTANEOUS): state and all sensitivities solved together as one coupled nonlinear system at every step. Often a touch faster per step on small / well-conditioned problems. AMICI's default.
        """
    def set_sensitivity_params(self, params: collections.abc.Sequence[str]) -> None:
        """
        Set parameter names for forward sensitivity analysis
        """
    def set_stall_watch_conditions(self, conditions: collections.abc.Sequence[str]) -> None:
        """
        Issue #959: conditions over model state, as source text, that a run without sensitivities watches for a state pinned on their surface (issue #928) and puts across, without registering them as roots. For thresholds rooted another way, an SBML model's discontinuity triggers.
        """
    def set_state_switch_conditions(self, conditions: collections.abc.Sequence[str]) -> None:
        """
        Set the rate-law conditions that read model state, as source text — one relational atom per entry, `Virus<1` (issue #150). Such a condition flips a branch of f at a crossing whose time moves with every parameter through the trajectory, so dx/dθ is DISCONTINUOUS there by the saltation term (f⁻−f⁺)·dt*/dθ — a term neither the analytic sensitivity RHS nor CVODES' difference quotient carries. run() resolves each through NetworkModel.state_switch_residual, registers that residual as a CVODE root so the crossing is located, and applies the jump there. A run without sensitivities roots the residuals it is given and applies no jump; it restarts at a crossing only where the flow clearly carries the state across (issue #897). Empty (the default) leaves the root set untouched.
        """
    def set_state_switch_guards(self, guards: collections.abc.Sequence[str]) -> None:
        """
        Parallel to set_state_switch_conditions (issue #1147): for each, the if() branches its step or bend calls switch a rate law in, as an expression that reads 1 where one of them is on, or an empty string where one of its readings stands in no branch. A plain run steps on through a crossing whose every branch is off rather than restart.
        """
    def set_state_switch_reactions(self, reactions: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]]) -> None:
        """
        Parallel to set_state_switch_conditions: the 0-based reactions whose rate law reads each condition. The sensitivity jump reads what a crossing changes from these reactions' flux alone, so no other species can hide or fake a jump (issue #763). A condition with no entry is judged over the whole right-hand side, as before; an empty entry means no listed rate law reads it, so the crossing is continuous. A jump the listed reactions do not account for is judged as before.
        """
    def set_stop_check(self, fn: typing.Any, species_columns: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], observable_columns: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        """
        Issue #2018: fn(row, t, state, observables, at_root) -> bool, asked at each row the run records, and at each stop root, with copies of the state entries and observables at the columns named. True ends the run on that row. None clears it.
        """
    def set_stop_roots(self, roots: collections.abc.Sequence[tuple[collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        """
        Issue #2018: the stop conditions' root functions, each (program, side, holds): the program a list of (kind, index, value) operations on a stack (bngsim._stop_in_run), the side (+1, -1 or 0) a value of exactly 0 reads as, and the sign (+1 or -1) of a value the condition holds at. CVODE finds where each changes sign, and the held loop asks along its steps where one has that sign; the stop check decides there. Needs a stop check.
        """
    def set_switch_pinned_params(self, param_idx0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        """
        Hold these parameters (0-based indices) at their nominal value against CVODES' internal finite-difference sensitivity probe (issue #48). A switch-time parameter enters the RHS only through an `if()` condition, so ∂f/∂p is 0 in every branch interior — but an FD probe of it MOVES the switch, dragging the kink into the approach to the crossing and stalling the solver at mxstep. Pinning returns the correct (zero) source term and leaves the switch where the model puts it. Set only for parameters bngsim._switch_sensitivity has verified appear solely in conditions.
        """
    def set_switch_time_sens(self, records: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], bool, collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], typing.SupportsInt | typing.SupportsIndex]]) -> None:
        """
        Set the switch-time crossings to stop at and jump across, as (t_star, clock_species_idx0, threshold, [∂t*/∂p per param column], [isolate_param_idx0], [isolate_delta], fixed_on_instant, [instant_clocks], [instant_other_clocks], instant_role) records (issue #48). A switch time is a fitted parameter that sets WHEN a step in the dynamics occurs — an `if(t>=sigma, ...)` onset time. Its whole gradient is the jump s⁺ = s⁻ + (f⁻−f⁺)·∂t*/∂p at the crossing, since ∂f/∂p is a clean 0 inside each smooth branch. clock_species_idx0 is the unit-rate counter species whose crossing of `threshold` flips the branch (-1 for literal simulation time). isolate_param_idx0/isolate_delta are the parameter bumps applied only while f⁻ is read, so that a crossing sharing its instant with another falls back to its before-branch alone and is charged only its own jump (issue #375); both empty — every model with distinct switch times — reads the plain f⁻ − f⁺. fixed_on_instant says a crossing no requested column moves shares this one's clock and instant (issue #767). instant_clocks lists the other crossings on this instant that a rate law reads together with this one, as (clock_species_idx0, value) pairs, -1 for the time (issue #951), and instant_other_clocks every crossing on the instant that is on another clock. instant_role is bits: 1, the crossing is read as coming after the one it shares its instant with, and where a rate law composes the two its column is a one-sided derivative, reported in ResultCore.one_sided_switches; 2, it is isolated beside a crossing with no parameter of its own, and its ∂t*/∂p here is its own less that one's; 4, it is that crossing, emitted with the instant's merged jump (issue #1822). Detection and the chain rule to fitted primaries are done by bngsim._switch_sensitivity; empty records (the default) leave the integration loop untouched.
        """
    @property
    def atol(self) -> float:
        ...
    @atol.setter
    def atol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def atol_track_decades(self) -> float:
        ...
    @atol_track_decades.setter
    def atol_track_decades(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def atol_vec(self) -> list[float]:
        ...
    @atol_vec.setter
    def atol_vec(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def event_seed(self) -> int:
        ...
    @event_seed.setter
    def event_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def has_stop_check(self) -> bool:
        """
        Whether the run asks a stop check (set_stop_check).
        """
    @property
    def max_step_size(self) -> float:
        ...
    @max_step_size.setter
    def max_step_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_steps(self) -> int:
        ...
    @max_steps.setter
    def max_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def rtol(self) -> float:
        ...
    @rtol.setter
    def rtol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def steady_state_tol(self) -> float:
        ...
    @steady_state_tol.setter
    def steady_state_tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def timeout_seconds(self) -> float:
        ...
    @timeout_seconds.setter
    def timeout_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SolverStats:
    steady_state_reached: bool
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def to_dict(self) -> dict:
        ...
    @property
    def klu_ordering(self) -> int:
        ...
    @klu_ordering.setter
    def klu_ordering(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def linear_solver(self) -> int:
        ...
    @linear_solver.setter
    def linear_solver(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_dense_blas_factorizations(self) -> int:
        ...
    @n_dense_blas_factorizations.setter
    def n_dense_blas_factorizations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_err_test_fails(self) -> int:
        ...
    @n_err_test_fails.setter
    def n_err_test_fails(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_jac_evals(self) -> int:
        ...
    @n_jac_evals.setter
    def n_jac_evals(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_jac_formations(self) -> int:
        ...
    @n_jac_formations.setter
    def n_jac_formations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_jac_rhs_evals(self) -> int:
        ...
    @n_jac_rhs_evals.setter
    def n_jac_rhs_evals(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_nonlin_conv_fails(self) -> int:
        ...
    @n_nonlin_conv_fails.setter
    def n_nonlin_conv_fails(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_nonlin_iters(self) -> int:
        ...
    @n_nonlin_iters.setter
    def n_nonlin_iters(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_rhs_evals(self) -> int:
        ...
    @n_rhs_evals.setter
    def n_rhs_evals(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_roundoff_steps(self) -> int:
        ...
    @n_roundoff_steps.setter
    def n_roundoff_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_sens_err_test_fails(self) -> int:
        ...
    @n_sens_err_test_fails.setter
    def n_sens_err_test_fails(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_sens_nonlin_conv_fails(self) -> int:
        ...
    @n_sens_nonlin_conv_fails.setter
    def n_sens_nonlin_conv_fails(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_steps(self) -> int:
        ...
    @n_steps.setter
    def n_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def roundoff_first_row(self) -> int:
        ...
    @roundoff_first_row.setter
    def roundoff_first_row(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def roundoff_spacing(self) -> float:
        ...
    @roundoff_spacing.setter
    def roundoff_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def steady_state_residual(self) -> float:
        ...
    @steady_state_residual.setter
    def steady_state_residual(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SsaDiagnostics:
    ended_by: str
    first_negative_species: str
    first_reverse_reaction: str
    first_rounded_species: str
    propensity_backend: str
    psa_activation_crossed: bool
    psa_active: bool
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def to_dict(self) -> dict:
        ...
    @property
    def n_negative_crossings(self) -> int:
        ...
    @n_negative_crossings.setter
    def n_negative_crossings(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_output_step_rows(self) -> int:
        ...
    @n_output_step_rows.setter
    def n_output_step_rows(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_reverse_fires(self) -> int:
        ...
    @n_reverse_fires.setter
    def n_reverse_fires(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_rounded_populations(self) -> int:
        ...
    @n_rounded_populations.setter
    def n_rounded_populations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def psa_exact_event_integral(self) -> float:
        ...
    @psa_exact_event_integral.setter
    def psa_exact_event_integral(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def psa_mbar_integral(self) -> list[float]:
        ...
    @psa_mbar_integral.setter
    def psa_mbar_integral(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def psa_peak_population(self) -> float:
        ...
    @psa_peak_population.setter
    def psa_peak_population(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def psa_qexc_integral(self) -> list[float]:
        ...
    @psa_qexc_integral.setter
    def psa_qexc_integral(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def psa_reaction_index(self) -> list[int]:
        ...
    @psa_reaction_index.setter
    def psa_reaction_index(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def psa_scaled_event_integral(self) -> float:
        ...
    @psa_scaled_event_integral.setter
    def psa_scaled_event_integral(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def psa_time(self) -> float:
        ...
    @psa_time.setter
    def psa_time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SsaSimulator:
    def __init__(self, model: NetworkModel) -> None:
        """
        Create a stochastic simulator (SSA/PSA) for the given model
        """
    def check_stop_if(self, stop_if: str) -> None:
        """
        Issue #2352: raise ValueError for a stop_if that run() would refuse for its text (blank, or not an expression of the model), and compile it otherwise.
        """
    def held_trigger_reads(self) -> int:
        """
        How many times the last run read those triggers ahead of the loop.
        """
    def held_triggers(self) -> list[int]:
        """
        The events whose trigger the last run read ahead of the loop, if it passed any window on that reading; none otherwise.
        """
    def rate_table_size(self) -> int:
        """
        How many reactions the last run took from its table of plain mass-action rates, and not from their records; 0 for a run that used none.
        """
    def run(self, times: TimeSpec, seed: typing.SupportsInt | typing.SupportsIndex = 42, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0, stop: typing.Any = None, stop_species_columns: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = [], stop_observable_columns: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = [], max_sim_steps: typing.SupportsInt | typing.SupportsIndex | None = None, stop_if: str | None = None, output_step_interval: typing.SupportsInt | typing.SupportsIndex | None = None) -> ResultCore:
        """
        Run exact SSA simulation with deterministic seed (releases GIL). timeout_seconds > 0 enables a wall-clock budget; on overrun, raises bngsim.SimulationTimeout. stop (issue #2018), when given, is called as stop(row, t, species, observables, at_root) at each row recorded, with the stop_species_columns of the state and the stop_observable_columns of the observables; where it returns True the run ends at that row. max_sim_steps (issue #2352), when given, caps the reactions the run fires: the run that reaches it ends at that firing, with one more row at the firing's time, and ssa_diagnostics.ended_by reads 'max_sim_steps'. It must be 1 or more, and cannot be given with stop. stop_if (issue #2352), when given, is an expression over the model's observables, parameters, functions and time(), asked once before the first firing and then after each firing: where it holds (a value that is not zero, a NaN included) the run ends there, at its start with the first row alone or at the firing with one more row at its time, and ssa_diagnostics.ended_by reads 'stop_if'. It cannot be given with stop. output_step_interval (issue #2352), when given as N, has the run write a row every N firings, counted from its start, at that firing's time with the state after it, among the rows at the grid's times; the firing a cap or a stop_if ends the run at has that end's row alone, and ssa_diagnostics.n_output_step_rows counts the rows. It must be 1 or more, and cannot be given with stop.
        """
    def run_psa(self, times: TimeSpec, seed: typing.SupportsInt | typing.SupportsIndex = 42, poplevel: typing.SupportsFloat | typing.SupportsIndex = 100.0, timeout_seconds: typing.SupportsFloat | typing.SupportsIndex = 0.0, stop: typing.Any = None, stop_species_columns: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = [], stop_observable_columns: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = [], max_sim_steps: typing.SupportsInt | typing.SupportsIndex | None = None, stop_if: str | None = None, output_step_interval: typing.SupportsInt | typing.SupportsIndex | None = None) -> ResultCore:
        """
        Run PSA (Partial Scaling Algorithm) simulation.
        Lin, Feng, Hlavacek, J. Chem. Phys. 150, 244101 (2019).
        poplevel = N_c (critical population size, must be > 1). Releases GIL. timeout_seconds > 0 enables a wall-clock budget; on overrun, raises bngsim.SimulationTimeout. stop, stop_species_columns, stop_observable_columns, max_sim_steps, stop_if and output_step_interval as for run(); a firing is a scaled firing.
        """
    def set_breakpoints(self, times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        Issue #719: times at which a time-dependent rate may jump. The continuous (time-dependent) loop never steps across one. Applies to every later run; [] clears it.
        """
    def set_codegen(self, enabled: bool) -> None:
        """
        Issue #1213: whether compiled propensities are allowed. False is the caller's codegen=False and acts as BNGSIM_SSA_NO_CODEGEN: the run takes the interpreted path, a MIR build's in-process JIT included.
        """
    def set_piecewise_constant_functions(self, names: collections.abc.Sequence[str]) -> None:
        """
        Functions, by name, constant in time between the breakpoints: a rate that reads the clock only through them is held constant and re-read at each breakpoint. Applies to every later run; [] clears it.
        """
    def set_piecewise_constant_triggers(self, events: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], stops: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [], placed: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = []) -> None:
        """
        Events, by index, whose trigger's own text reads the clock only inside comparisons of the clock with a threshold that reads none. One that also reads no state is read ahead of the loop and not before every firing. stops: every time one of their conditions changes, before two a few doubles apart are folded into one breakpoint. placed: those of the events whose every threshold is itself one of the stops; where every trigger read ahead is one, the reading goes as far as the next stop, and elsewhere no further than a thousandth of the run. Applies to every later run; [] clears it.
        """
    def set_propensity_library(self, so_path: str) -> None:
        """
        GH #190: supply a cc-compiled value-specialized propensity .so (symbol bngsim_ssa_propensities). When set and the model is recompute-all eligible (pure mass-action exact SSA, no events, small nr), the run takes the RR-style recompute-all + flat-scan loop by default. No-op for ineligible models; '' clears it.
        """
    def set_record_reaction_stats(self, enabled: bool) -> None:
        """
        GH #616: record each reaction's cumulative firing count and integrated propensity at every output time (Result.reaction_firing_counts / reaction_propensity_integrals). Exact SSA only; run_psa ignores it. Off by default, and enabling it changes no trajectory.
        """
class SteadyStateOptions:
    certify_root: bool
    certify_start: bool
    codegen_c_source: str
    codegen_library: _LoadedLibrary | None
    codegen_so_path: str
    criterion: str
    force_dense_linear_solver: bool
    force_sparse_linear_solver: bool
    jacobian: str
    klu_ordering: str
    method: str
    newton_burst: bool
    def __init__(self) -> None:
        ...
    def set_ic_param_sens(self, triples: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        """
        Set the initial-condition seeds dx_i(0)/dp as (species_idx0, param_idx0, coefficient) triples, as SolverOptions.set_ic_param_sens does for a time course. A conserved total moves with them (issue #704).
        """
    @property
    def atol(self) -> float:
        ...
    @atol.setter
    def atol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def atol_track_decades(self) -> float:
        ...
    @atol_track_decades.setter
    def atol_track_decades(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def atol_vec(self) -> list[float]:
        ...
    @atol_vec.setter
    def atol_vec(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def max_steps(self) -> int:
        ...
    @max_steps.setter
    def max_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_time(self) -> float:
        ...
    @max_time.setter
    def max_time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rtol(self) -> float:
        ...
    @rtol.setter
    def rtol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sensitivity_params(self) -> list[str]:
        ...
    @sensitivity_params.setter
    def sensitivity_params(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def state_switch_conditions(self) -> list[str]:
        """
        Rate-law conditions over model state the march roots, so a window on the approach is not stepped over (issue #904).
        """
    @state_switch_conditions.setter
    def state_switch_conditions(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def steady_state_mask(self) -> list[int]:
        ...
    @steady_state_mask.setter
    def steady_state_mask(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def tol(self) -> float:
        ...
    @tol.setter
    def tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SteadyStateResultCore:
    def __init__(self) -> None:
        ...
    @property
    def concentrations(self) -> list[float]:
        ...
    @property
    def continued_run_distance(self) -> float:
        ...
    @property
    def converged(self) -> bool:
        ...
    @property
    def criterion(self) -> str:
        ...
    @property
    def eigenvalues(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        Eigenvalues of the Jacobian restricted to the species the Newton polish solved for, sorted by descending real part (issue #523). Empty when the certificate did not compute a spectrum: an integration result, or a root it declined on (more than 512 unknowns, a solver failure).
        """
    @property
    def excluded_species(self) -> list[int]:
        ...
    @property
    def expression_names(self) -> list[str]:
        ...
    @property
    def expression_sens_missing_species(self) -> list[int]:
        ...
    @property
    def expression_sens_tied(self) -> list[bool]:
        ...
    @property
    def expression_sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def expression_values(self) -> list[float]:
        ...
    @property
    def integrator_failed(self) -> bool:
        ...
    @property
    def klu_ordering(self) -> str:
        ...
    @property
    def linear_solver(self) -> str:
        ...
    @property
    def method_used(self) -> str:
        ...
    @property
    def n_residual_species(self) -> int:
        ...
    @property
    def n_rhs_evals(self) -> int:
        ...
    @property
    def n_sens_params(self) -> int:
        ...
    @property
    def n_state_switch_roots(self) -> int:
        ...
    @property
    def n_steps(self) -> int:
        ...
    @property
    def n_unstable_roots_rejected(self) -> int:
        ...
    @property
    def newton_distance(self) -> float:
        ...
    @property
    def observable_names(self) -> list[str]:
        ...
    @property
    def observable_sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def observable_values(self) -> list[float]:
        ...
    @property
    def raw_expression_names(self) -> list[str]:
        ...
    @property
    def raw_expression_sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def raw_expression_values(self) -> list[float]:
        ...
    @property
    def residual(self) -> float:
        ...
    @property
    def rhs_backend(self) -> str:
        ...
    @property
    def root_stability(self) -> str:
        ...
    @property
    def sens_dfdp_source(self) -> str:
        ...
    @property
    def sens_fd_disagree_param(self) -> int:
        ...
    @property
    def sens_fd_disagree_species(self) -> int:
        ...
    @property
    def sens_fd_floored(self) -> float:
        ...
    @property
    def sens_fd_half_step(self) -> float:
        ...
    @property
    def sens_fd_half_step_species(self) -> list[int]:
        ...
    @property
    def sens_fd_own_step(self) -> float:
        ...
    @property
    def sens_fd_own_step_species(self) -> list[int]:
        ...
    @property
    def sens_held_after(self) -> float:
        ...
    @property
    def sens_held_before(self) -> float:
        ...
    @property
    def sens_held_species(self) -> int:
        ...
    @property
    def sens_jacobian_rcond(self) -> float:
        ...
    @property
    def sens_jacobian_source(self) -> str:
        ...
    @property
    def sens_mask_held_species(self) -> int:
        ...
    @property
    def sens_mask_reader_species(self) -> int:
        ...
    @property
    def sens_output_evaluated(self) -> bool:
        ...
    @property
    def sens_output_source(self) -> str:
        ...
    @property
    def sens_param_names(self) -> list[str]:
        ...
    @property
    def sens_root_column_param(self) -> int:
        ...
    @property
    def sens_root_column_shift(self) -> float:
        ...
    @property
    def sens_root_condition(self) -> float:
        ...
    @property
    def sens_root_condition_species(self) -> int:
        ...
    @property
    def sens_root_determinant_ratio(self) -> float:
        ...
    @property
    def sens_root_determinant_species(self) -> int:
        ...
    @property
    def sens_root_growth_rate(self) -> float:
        ...
    @property
    def sens_root_hold_drift(self) -> float:
        ...
    @property
    def sens_root_hold_param(self) -> int:
        ...
    @property
    def sens_root_hold_shift(self) -> float:
        ...
    @property
    def sens_root_hold_species(self) -> int:
        ...
    @property
    def sens_root_hold_steps(self) -> int:
        ...
    @property
    def sens_root_hold_time(self) -> float:
        ...
    @property
    def sens_root_newton_steps(self) -> int:
        ...
    @property
    def sens_root_pivot_share(self) -> float:
        ...
    @property
    def sens_root_pivot_species(self) -> int:
        ...
    @property
    def sens_root_relaxation(self) -> float:
        ...
    @property
    def sens_root_relaxation_param(self) -> int:
        ...
    @property
    def sens_root_spectral_radius(self) -> float:
        ...
    @property
    def sens_root_state_shift(self) -> float:
        ...
    @property
    def sens_root_state_species(self) -> int:
        ...
    @property
    def sens_species_scale(self) -> list[float]:
        ...
    @property
    def sens_tie_above(self) -> float:
        ...
    @property
    def sens_tie_below(self) -> float:
        ...
    @property
    def sens_tie_jump(self) -> bool:
        ...
    @property
    def sens_tie_param(self) -> int:
        ...
    @property
    def sens_tie_species(self) -> int:
        ...
    @property
    def sens_tie_value(self) -> float:
        ...
    @property
    def sensitivity_data(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def solver_jacobian_retried(self) -> bool:
        ...
    @property
    def solver_jacobian_source(self) -> str:
        ...
    @property
    def species_names(self) -> list[str]:
        ...
    @property
    def state_switch_roots_dropped(self) -> bool:
        ...
    @property
    def unconverged_pure_sinks(self) -> list[str]:
        ...
class TimeSpec:
    def __init__(self) -> None:
        ...
    @property
    def n_points(self) -> int:
        ...
    @n_points.setter
    def n_points(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def sample_times(self) -> list[float]:
        ...
    @sample_times.setter
    def sample_times(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def t_end(self) -> float:
        ...
    @t_end.setter
    def t_end(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def t_start(self) -> float:
        ...
    @t_start.setter
    def t_start(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class _CNumericLocale:
    """
    Context manager: numbers read and written in the "C" locale on this thread for the length of the block (#1235)
    """
    def __enter__(self) -> None:
        ...
    def __exit__(self, *args) -> None:
        ...
    def __init__(self) -> None:
        ...
class _ExpressionNames:
    """
    The names an evaluator holds, as the printer sees them while it prints one text: `name in names` is whether the model has a scalar so named; names.key(name) is the symbol-table key the name is registered under; names.is_function(name) whether a function is registered so named. Valid only during the call.
    """
    def __contains__(self, name: str) -> bool:
        ...
    def is_function(self, name: str) -> bool:
        ...
    def key(self, name: str) -> str:
        ...
class _LoadedLibrary:
    """
    A compiled model library loaded from a path and kept loaded while this object lives, for SteadyStateOptions.codegen_library (issue #2225). Internal.
    """
    @staticmethod
    def loads() -> int:
        """
        How many libraries this process has loaded this way, for the tests.
        """
    @staticmethod
    def releases() -> int:
        """
        How many of those it has let go of, for the tests.
        """
    def __init__(self, path: str) -> None:
        """
        Load the library at path. Raises RuntimeError when it does not load.
        """
    @property
    def path(self) -> str:
        ...
class _MirJit:
    def __init__(self, source: str, opt_level: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        """
        MIR-compile a C source at MIR optimization level opt_level (0-3; -1 picks it by source size, as the codegen path does). A failure raises MirJit's RuntimeError. Internal.
        """
    def address(self, name: str) -> int:
        """
        The address of the compiled function `name`, or 0 if the source defines none. It stays valid while this object lives. Internal.
        """
class _SmoothTerm:
    """
    A smooth function of the time, read over whole stretches of it at once. Internal.
    """
    @staticmethod
    def functions() -> list[str]:
        """
        The names of the functions a term can hold.
        """
    def __init__(self, ops: collections.abc.Sequence[tuple[str, typing.SupportsFloat | typing.SupportsIndex, collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]]]) -> None:
        """
        Each operation as (what, value, reads) after those it reads, the term last: the time ('t'), a constant ('value'), or a function of the operations at the places reads.
        """
    def at(self, t: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        The term's value at a time.
        """
    def constants(self) -> list[float]:
        """
        The value of each operation that does not read the time, and NaN for one that does.
        """
    def off(self, lo: typing.SupportsFloat | typing.SupportsIndex, hi: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        How far the term can be, at most, from the line between its values at the ends of a stretch.
        """
    def read(self, a: typing.SupportsFloat | typing.SupportsIndex, b: typing.SupportsFloat | typing.SupportsIndex, repeats: bool) -> tuple[list[tuple[float, float]], int, int]:
        """
        The term's moves from a to b, each as when it left and when it was half way; in how many stretches the term was read; and how many were left unread. repeats: b - a is a period, and the moves are those of the next one.
        """
def _exprtk_literal(literal: str) -> str:
    """
    A spelling of the number literal `literal` that ExprTk reads as the double strtod gives: the literal itself where ExprTk reads it so, otherwise an exact form.
    """
def _mir_jit_cache_clear() -> int:
    """
    Free the MIR builds in the process-wide cache that no simulator holds, and return how many (issue #2190). Internal.
    """
def _mir_jit_cache_info() -> dict:
    """
    The process-wide cache of MIR builds (issue #2190): hits (lookups answered without a compile), compiles (MIR compiles this process has started, through the cache or not), modules (compiled modules kept), unused (those no simulator holds), unused_bytes (what those hold: MIR's heap, their code's address space and the source) and budget_bytes (BNGSIM_MIR_CACHE_MB in bytes, 0 when the cache is off). Internal.
    """
def _mir_jit_cached(source: str, fail_allocation: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
    """
    MIR-compile a generated C source into the process-wide cache of MIR builds, or find it there, and keep it there for the runs that follow (issue #2190). fail_allocation fails that allocation of the compile, counted from 0 (-1 fails none). A failure raises MirJit's RuntimeError. Internal.
    """
def _mir_jit_compile(source: str, fail_allocation: typing.SupportsInt | typing.SupportsIndex = -1, fail_mapping: typing.SupportsInt | typing.SupportsIndex = -1, fail_mapping_errno: typing.SupportsInt | typing.SupportsIndex = 12) -> tuple[int, int]:
    """
    MIR-compile a generated C source as if the C heap ran out at MIR's allocation number fail_allocation, or its code mapping number fail_mapping were refused with errno fail_mapping_errno (both counted from 0; -1 fails none), and return how many allocations and code mappings MIR made. A failure raises MirJit's RuntimeError (issue #1215). Internal.
    """
def _on_own_clock(times: TimeSpec) -> typing.Any:
    ...
def _on_the_runs_clock(message: str, origin: typing.SupportsFloat | typing.SupportsIndex) -> str:
    ...
def _print_through_tree(on: bool) -> bool:
    """
    For the oracle and tests that compare the two readings: with False, ExprTkEvaluator::compile() reads text with the engine's own reading, as a program without Python does, in place of the tree's print; with True, through the tree again. Returns whether it was printing through the tree. Not synchronized with compiles on other threads.
    """
def _read_local_time(seconds: typing.SupportsFloat | typing.SupportsIndex) -> int:
    """
    Read the local time over and over for `seconds`, without Python's lock, and return how many times: a thread for a test to fork beside (issue #2319). Internal.
    """
def _read_numbers(seconds: typing.SupportsFloat | typing.SupportsIndex) -> int:
    """
    Read a number in the "C" locale over and over for `seconds`, without Python's lock, and return how many times: a thread for a test to fork beside (issue #2319). Internal.
    """
def _refuse_nonfinite_sensitivities(data: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], col_names: collections.abc.Sequence[str], axis: str = 'parameter column') -> None:
    """
    Raise RuntimeError if any cell of a (n_times, n_species, n_cols) sensitivity tensor is non-finite, naming the first affected output point, every column implicated there, and how those cells split between inf and nan (GH #394); return None otherwise. The guard CvodeSimulator applies to every forward-sensitivity run (GH #384), exposed so it can be tested on a synthesized tensor rather than on a model that happens to blow up (GH #389). Internal.
    """
def _route_to_sparse_linear_solver(n: typing.SupportsInt | typing.SupportsIndex, nnz: typing.SupportsInt | typing.SupportsIndex, density: typing.SupportsFloat | typing.SupportsIndex, jacobian: str = 'auto', force_dense: bool = False, force_sparse: bool = False, lu_fill: typing.SupportsFloat | typing.SupportsIndex = -1.0) -> bool:
    """
    Whether the ODE solver's automatic rule factors a Jacobian of this size, count, density and LU fill estimate with KLU.
    """
def _write_cdat(path: str, time: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], species: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], names: collections.abc.Sequence[str]) -> None:
    """
    Write a BNG .cdat file from arrays, in Result::to_cdat's layout.
    """
def bench_ssa_propensity_jit(model: NetworkModel, n_iters: typing.SupportsInt | typing.SupportsIndex = 200000) -> dict:
    """
    GH #190: benchmark the structure-specialized SSA propensity kernel (cc -O3 and MIR) vs the per-reaction compute_propensity loop.
    """
def emit_ssa_propensity_source_structure(model: NetworkModel) -> tuple[str, int]:
    """
    Emit STRUCTURE-specialized C for the full SSA propensity vector — rate constants read from a runtime params[] argument, signature bngsim_ssa_propensities(const double* x, const double* p, double* a); the source/.so cache key depends only on model structure. Returns (source, n_unsupported).
    """
def find_steady_state(model: NetworkModel, opts: SteadyStateOptions = ...) -> SteadyStateResultCore:
    """
    Find steady state of the ODE system (releases GIL)
    """
def net_file_structure(path: str) -> dict:
    """
    Read a .net file the way Model.from_net does, and return the reading as parse_net_file's dict: {'parameters': [(name, value, expression, is_expression), ...], 'species': [(name, init_conc, is_fixed), ...], 'species_ic_params': [(species_idx0, param_name), ...], 'observables': [(name, [(species_idx0, factor), ...]), ...], 'functions': [(name, expression), ...], 'reactions': [{reactants, products, type, rate_law, legacy_constants, stat_factor}, ...], 'net_file_dir', 'load_warnings'}. The records are the ones the loader hands ModelBuilder; each parameter's value, each species' concentration and each reaction's type are taken from the model it builds from them. The build runs here too, so a file Model.from_net refuses is refused, with ValueError. An expression-valued initial concentration is a lifted _InitialConc<N> parameter; Sat/Hill rate laws come back rewritten as functional ones.
    """
def net_function_tables(func_name: str, expression: str) -> dict:
    """
    Read the tfun(...) calls out of one .net functions line. Returns {'expression': the expression to hand ModelBuilder.add_function, 'tables': [{name, header_name, filepath, xs, ys, index_name, method, is_inline}, ...]} — each entry an argument pack for add_table_function_spec (is_inline False) or add_inline_table_function_spec (True). A line naming no table comes back with its expression unchanged and no tables.
    """
def net_refuse_parameters_that_read_state(parameters: collections.abc.Sequence[tuple[str, typing.SupportsFloat | typing.SupportsIndex, str, bool]], functions: collections.abc.Sequence[tuple[str, str]], observable_names: collections.abc.Sequence[str]) -> None:
    """
    Raise if a parameter expression reads an observable or a function, as the .net loader refuses one (issue #844): a parameter is evaluated once at build, before either has a value, so it would silently be 0. A name that is also a parameter is not state.
    """
def reserved_names() -> dict:
    """
    Return dict of reserved constant and function names
    """
def ssa_propensity_plan(model: NetworkModel) -> dict:
    """
    Per reaction its rate parameter, reactant multiplicities (in the order the SSA multiplies them) and read plan; per function group, in evaluation order, its functions, the parameters they write, and whether it reads a species and the clock; per function, the parameter it writes (issue #2349).
    """
COUNTS_ROUNDOFF_STEPS: bool = ...
HAS_KLU: bool = ...
HAS_LAPACK_DENSE: bool = ...
HAS_MIR: bool = ...
HAS_NFSIM: bool = ...
HAS_RULEMONKEY: bool = ...
__build_commit__: str = 'unknown'
__pybind11_version__: str = 'unknown'
__version__: str = 'unknown'
