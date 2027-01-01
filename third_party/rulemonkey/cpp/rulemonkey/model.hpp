#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "energy_match.hpp"
#include "table_function.hpp"

namespace rulemonkey {

// ---- Molecule types --------------------------------------------------------

struct MoleculeTypeComponent {
  std::string name;
  std::vector<std::string> allowed_states;
};

struct MoleculeType {
  std::string id;
  std::string name;
  std::vector<MoleculeTypeComponent> components;

  int comp_index_by_name(const std::string& cname) const {
    for (int i = 0; i < static_cast<int>(components.size()); ++i)
      if (components[i].name == cname)
        return i;
    return -1;
  }

  // The component a pattern names `cname`, or -1: the first component of
  // that exact name, or, only when the type has none, the first named
  // `cname` without its trailing digits.  Older XML numbered repeated
  // components (`r1`, `r2` for `r`).  The exact name must win: a type
  // `C(s,s1)` has both, and a pattern's `s1` is not its `s` (issue #193).
  int pattern_component_index(const std::string& cname) const {
    int const exact = comp_index_by_name(cname);
    if (exact >= 0)
      return exact;
    std::string base = cname;
    while (!base.empty() && std::isdigit(static_cast<unsigned char>(base.back())))
      base.pop_back();
    return comp_index_by_name(base);
  }

  int state_index(int comp_idx, const std::string& state) const {
    auto& allowed = components[comp_idx].allowed_states;
    for (int i = 0; i < static_cast<int>(allowed.size()); ++i)
      if (allowed[i] == state)
        return i;
    return -1;
  }

  // True iff two or more components share a name (e.g., `P(s,s)`).  A
  // pattern component `s` then maps non-uniquely onto the molecule — a
  // single pat match produces multiple embeddings — so the 2-mol-1-bond
  // fast path cannot assume a 1:1 pat→mol component mapping.
  bool has_symmetric_components() const {
    for (int i = 0; i < static_cast<int>(components.size()); ++i)
      for (int j = i + 1; j < static_cast<int>(components.size()); ++j)
        if (components[i].name == components[j].name)
          return true;
    return false;
  }
};

// ---- Pattern matching ------------------------------------------------------

enum class BondConstraint { Free, Bound, BoundTo, Wildcard };

struct PatternComponent {
  std::string name;
  // Index in MoleculeType::components, resolved from `name` at load by
  // MoleculeType::pattern_component_index; -1 if the type has no such
  // component.  The rule and observable matcher reads this, not `name`
  // (pattern_component_fits); the eBNGL expansion's analysis and the exact
  // Arrhenius path key sites by `name`.  That is the first component of the
  // name, except on a product molecule an <Add> makes, where it is the one
  // the Add makes: the k-th of a name the product lists is the type's k-th
  // of that name (issue #223).
  int comp_type_index = -1;
  std::string required_state;    // "" = don't care
  int required_state_index = -1; // resolved index, -1 = don't care
  BondConstraint bond_constraint = BondConstraint::Wildcard;
  int bond_label = -1; // for BondTo: label to match with partner
};

// Whether pattern component `pc`, of a pattern molecule of type `mt`, can map
// to the type's component `ci`: the component it names, or one of the same
// name (`P(s,s)` has two `s`).  The name test of count_embeddings_single,
// the two-molecule fast match, the per-rule relevant masks and the
// TotalRate refusal's slot count.
inline bool pattern_component_fits(const MoleculeType& mt, const PatternComponent& pc, int ci) {
  int const t = pc.comp_type_index;
  if (t < 0 || t >= static_cast<int>(mt.components.size()))
    return false;
  return ci == t || mt.components[ci].name == mt.components[t].name;
}

// What count_embeddings_single tests for one pattern component, worked out
// once at load (issue #130).  Bit ci of `type_comps` is set where
// pattern_component_fits accepts the type's component ci; the other two are
// the component's own `required_state_index` and `bond_constraint`, kept
// beside it so that a match reads one small array.
struct CompiledComponent {
  std::uint64_t type_comps = 0;
  int required_state_index = -1;
  BondConstraint bond_constraint = BondConstraint::Wildcard;
};

// The most components a pattern molecule, and its type, may have to be
// compiled: one bit each in CompiledComponent::type_comps.
inline constexpr int kMaxCompiledComponents = 64;

struct PatternMolecule {
  std::string type_name;
  int type_index = -1; // index into Model::molecule_types
  std::vector<PatternComponent> components;
  std::string xml_id; // for Map/Operation resolution

  // `components` as count_embeddings_single reads them, one entry each, in
  // the same order.  Filled by compile_components when load_model finishes a
  // pattern the engine matches, and never during a run.  Empty in any other
  // pattern (a species parse_species_pattern built, a product pattern) and
  // where the molecule or its type has more than kMaxCompiledComponents: the
  // matcher then works from `components`.  An edit to `components` must be
  // followed by another compile_components.
  std::vector<CompiledComponent> compiled;
};

inline bool can_compile_components(const MoleculeType& mt, const PatternMolecule& pm) {
  return static_cast<int>(mt.components.size()) <= kMaxCompiledComponents &&
         static_cast<int>(pm.components.size()) <= kMaxCompiledComponents;
}

// Fill `pm.compiled` from `pm.components`; `mt` is the molecule's type.
inline void compile_components(const MoleculeType& mt, PatternMolecule& pm) {
  pm.compiled.clear();
  if (!can_compile_components(mt, pm))
    return;
  pm.compiled.reserve(pm.components.size());
  for (const auto& pc : pm.components) {
    CompiledComponent cc;
    for (int ci = 0; ci < static_cast<int>(mt.components.size()); ++ci)
      if (pattern_component_fits(mt, pc, ci))
        cc.type_comps |= std::uint64_t{1} << ci;
    cc.required_state_index = pc.required_state_index;
    cc.bond_constraint = pc.bond_constraint;
    pm.compiled.push_back(cc);
  }
}

// Bond pair within a pattern: two flat component indices connected by a bond.
// Flat index = sum of components in earlier PatternMolecules + local comp idx.
struct PatternBond {
  int comp_flat_a = -1;
  int comp_flat_b = -1;
};

// Which molecules of a pattern its bonds join, and by which components.
struct PatternAdj {
  struct Entry {
    int other_mol, my_local, other_local;
  };
  std::vector<std::vector<Entry>> adj; // indexed by pattern molecule
};

struct Pattern {
  std::vector<PatternMolecule> molecules;
  std::vector<PatternBond> bonds;

  // `bonds` by molecule, filled at load by compile_patterns for the patterns
  // the engine matches whole, and empty in any other (see
  // PatternMolecule::compiled).
  PatternAdj bonded;

  // For Species observables: optional stoichiometric constraint
  std::string relation; // "", "==", ">=", "<="
  int quantity = -1;

  // An observable pattern's `matchOnce="1"` (issue #165): the pattern adds
  // at most 1 per species, however many ways it matches there.  BNG2 sets it
  // on every Species pattern without a quantity, and on a Molecules pattern
  // written `{MatchOnce}A(...)`.  Read for observable patterns only.
  bool match_once = false;

  int flat_comp_count() const {
    int n = 0;
    for (auto& m : molecules)
      n += static_cast<int>(m.components.size());
    return n;
  }

  // Get the flat component index for molecule mol_idx, local component
  // comp_idx.
  int flat_index(int mol_idx, int comp_idx) const {
    int base = 0;
    for (int i = 0; i < mol_idx; ++i)
      base += static_cast<int>(molecules[i].components.size());
    return base + comp_idx;
  }

  // The molecule that holds flat component `flat`, or -1 if none does.
  int mol_of_flat(int flat) const {
    int base = 0;
    for (int mi = 0; mi < static_cast<int>(molecules.size()); ++mi) {
      int const nc = static_cast<int>(molecules[mi].components.size());
      if (flat >= base && flat < base + nc)
        return mi;
      base += nc;
    }
    return -1;
  }
};

// Build pre-computed adjacency for a sub-range of a pattern.
inline PatternAdj build_pattern_adjacency(const Pattern& pat, int pat_start, int pat_end) {
  int const n_pat_mols = static_cast<int>(pat.molecules.size());
  PatternAdj result;
  result.adj.resize(n_pat_mols);

  for (auto& bond : pat.bonds) {
    int mol_a = -1, local_a = -1, mol_b = -1, local_b = -1;
    int base = 0;
    for (int mi = 0; mi < n_pat_mols; ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (bond.comp_flat_a >= base && bond.comp_flat_a < base + nc) {
        mol_a = mi;
        local_a = bond.comp_flat_a - base;
      }
      if (bond.comp_flat_b >= base && bond.comp_flat_b < base + nc) {
        mol_b = mi;
        local_b = bond.comp_flat_b - base;
      }
      base += nc;
    }
    if (mol_a >= pat_start && mol_a < pat_end && mol_b >= pat_start && mol_b < pat_end) {
      result.adj[mol_a].push_back({mol_b, local_a, local_b});
      result.adj[mol_b].push_back({mol_a, local_b, local_a});
    }
  }
  return result;
}

// ---- Graph rewrite operations ----------------------------------------------

enum class OpType { AddBond, DeleteBond, StateChange, AddMolecule, DeleteMolecule };

struct AddMoleculeSpec {
  int type_index = -1;
  std::vector<std::pair<int, int>> comp_states; // (comp_idx, state_index)
};

struct RuleOp {
  OpType type{};

  // For AddBond / DeleteBond: flat reactant-pattern component indices
  int comp_flat_a = -1;
  int comp_flat_b = -1;

  // For AddBond to a newly added molecule: product-pattern molecule index
  // and local component index within that product molecule.  When >= 0,
  // fire_rule resolves the component from the corresponding added_mol_ids
  // entry instead of from match.comp_ids.
  int product_mol_a = -1;
  int product_comp_a = -1;
  int product_mol_b = -1;
  int product_comp_b = -1;

  // For StateChange: which flat component, new state index
  int comp_flat = -1;
  int new_state_index = -1;
  std::string new_state;     // raw string before resolution
  bool is_increment = false; // PLUS
  bool is_decrement = false; // MINUS

  // For AddMolecule
  AddMoleculeSpec add_spec;
  int add_product_mol_idx = -1; // product-pattern molecule index of the added mol

  // For DeleteBond: if true, the bond deletion may only fire when the
  // two molecules remain connected through another path (ring bond).
  // Encodes the XML attribute ensureConnected="1" from BNG, which
  // enforces the `.` (same-complex) constraint on the product side.
  bool ensure_connected = false;

  // For DeleteBond: true when the rule's map sends the bond's two molecules
  // into different product patterns.  The `+` between them then requires
  // the bond break to leave them in different complexes, once every
  // operation of the rule applies (issue #102).  Set by load_model from
  // reactant_to_product_map and product_pattern_starts.
  bool separates_products = false;

  // For DeleteMolecule: which reactant-pattern molecule to delete
  int delete_pattern_mol_idx = -1;
  // True for a whole-species delete: BNG2 names the ReactantPattern, not a
  // molecule, when the rule drops every molecule of the pattern without the
  // DeleteMolecules keyword (`A() -> 0`), and the matched molecule's whole
  // complex goes.  delete_pattern_mol_idx is then the pattern's first
  // molecule, which only anchors the complex.
  bool delete_connected = false;
  // A molecule delete without the keyword (BNG2 writes DeleteMolecules="0"
  // on a molecule id when the rule keeps the rest of the pattern,
  // `C(x!1).D(x!1) -> D(x)`).  Only that molecule goes, and BNG2 lets the
  // reaction happen only if what is left forms exactly the rule's product
  // patterns.  The keyword allows extra pieces holding none of the
  // molecules the rule names, but the `+` and `.` between the ones it does
  // name still hold (issue #104).
  bool delete_requires_product_count = false;
};

// ---- Rate law --------------------------------------------------------------

enum class RateLawType { Ele, Function, MM, FunctionProduct };

enum class TfunCounterSource { None, Time, Parameter, Observable, Function };

// CONTRACT for symbolic-source fields below (`rate_expr`, `mm_kcat_expr`,
// `mm_Km_expr`, and `SpeciesInit::concentration_expr`): any `*_expr`
// capturing the un-resolved BNGL source for a parameter-derived numeric
// MUST be re-resolved in RuleMonkeySimulator::Impl::apply_overrides
// (simulator.cpp).  Otherwise set_param overrides silently fail to reach
// the engine for that field — exactly the regression that the 3.1.x
// fix-pass on apply_overrides was designed to close.

struct RateLaw {
  RateLawType type = RateLawType::Ele;
  double rate_value = 0.0;
  std::string rate_expr; // symbolic source — re-resolved in apply_overrides
  // An Arrhenius rule the load-time expansion wrote: rate_expr is worked out
  // from Model::function_parameters.
  bool from_energies = false;
  bool is_total_rate = false;

  // For Function rate law
  bool is_dynamic = false;
  std::string function_name;          // if referencing a global function
  bool is_local = false;              // has local molecule/species arguments
  bool local_arg_is_molecule = false; // true = arg bound to molecule (per-mol eval)
                                      // false = arg bound to pattern (complex-wide eval)

  // For FunctionProduct (NFsim's DOR2): the rate is the product of two
  // per-reactant local-function factors, each evaluated in the context of
  // a different tagged reactant.  `function_name`/`is_local`/
  // `local_arg_is_molecule` above describe the factor bound to reactant
  // pattern A (seed index 0); the `_b` fields below describe the factor
  // bound to reactant pattern B (seed index 1).  Realized propensity is
  // `(Σ_a w_a·f1(a)) · (Σ_b w_b·f2(b))` — see Engine::Impl DOR2 handling.
  std::string function_name_b; // second factor's local function
  bool is_local_b = false;
  bool local_arg_is_molecule_b = false;

  // Reactant-pattern molecule a per-molecule factor is evaluated at — the
  // molecule the BNGL tag sits on (`A(b!1).B(a!1)%x`) — for the A-side and
  // B-side factor respectively.  -1 when that factor is complex-wide, the
  // DOR1 unity constant, or absent.  `local_arg_is_molecule` cannot answer
  // this: the DOR1 normalization below sets it on the unity side too.  The
  // engine seeds the tagged slot here, because it evaluates a per-molecule
  // factor at the seed (issue #88).
  int local_tag_mol = -1;
  int local_tag_mol_b = -1;

  // NFsim's DOR1: a *bimolecular* rule carrying a single local function, with
  // only one of the two reactants tagged (`S(s~0) + E()%x -> ...  lf(x)`).
  // Its propensity is `(Σ_t w_t·f(t)) · (Σ_u w_u)` over the tagged and
  // untagged reactants — i.e. a FunctionProduct whose untagged factor is the
  // constant 1.  The loader normalizes such a rule to
  // RateLawType::FunctionProduct and sets exactly one of these flags to mark
  // which side is that constant; both stay false for a genuine two-factor
  // FunctionProduct and for a unimolecular local-function rule.
  bool unity_factor_a = false;
  bool unity_factor_b = false;

  // Set when this rule's local-function chain reads something global that
  // moves during a run — a bare observable, `time`, a global function
  // built on either (issue #38).  Such a rule's per-instance rates all
  // change when nothing in any instance's own neighbourhood did, so the
  // engine's affected-molecule delta path cannot see it and the rule has
  // to be rescanned after every event.  False for a local rate built only
  // from tagged observables and constants — the shape every corpus model
  // uses — which keeps the delta path in charge there.
  bool local_rate_tracks_global = false;

  // What that chain actually reads, resolved (issue #40).  The flag above
  // answers "could this rule read a moving global?"; gating an O(N)
  // rescan needs "did one of them move?", and that needs the list, not
  // the verdict.  A bare observable is typically a volume proxy, a total
  // or a clock and is constant for the whole run, so on most models the
  // honest answer is "no" at every event and the rescan is pure waste.
  //
  // `global_dep_observables` are the observable slots the chain reads at
  // system scope, sorted and de-duplicated; comparing their values
  // against the last rescan's is exact, since a per-instance rate can
  // only move if something the rate reads moved.  The two flags below are
  // the cases with no value to compare: `time` advances every event, and
  // `global_dep_opaque` marks a dependency the §8b walk could not
  // enumerate.  Either one means "always dirty" — the unconditional
  // rescan, i.e. the pre-#40 behaviour.  All three are meaningful only
  // when `local_rate_tracks_global` is set.
  std::vector<int> global_dep_observables;
  bool global_dep_time = false;
  bool global_dep_opaque = false;

  // Set when the propensity can move with the clock alone, with no event in
  // between (issue #86): the rate law's function chain reads `time` —
  // directly, through another function, or as a TFUN counter — or reads
  // something the walk could not name.  Resolved for every Function and
  // FunctionProduct rate law, global or local, unlike the three fields
  // above.  The engine integrates such a propensity over time to place the
  // next event, where holding it at its value at the last event would be
  // exact only for a rate that does not move between events.
  bool rate_tracks_time = false;
  // Set when all it does with the clock is move along a line: `k*time()`, or
  // `k*(time() - t0)*Obs(x)` (issue #222).  Two values of such a rate say what
  // it is between them, so the engine integrates it in steps of any length.
  bool rate_affine_in_time = false;

  // Largest N for which this rate law's function chain reads the
  // `reactant_N()` placeholder described on GlobalFunction, and 0 when it
  // reads none — which is every rate law that does not use the construct.
  // The engine binds the rule's own reactant-pattern match counts into
  // those slots before evaluating the rate, so the rate function sees the
  // counts NFsim's CompositeFunction would see.
  int max_reactant_count_index = 0;

  // Arrhenius on the exact path (issue #109): a rule whose energy patterns or
  // reactant context the load-time expansion cannot price exactly runs as
  // itself, with BioNetGen's rate exp(-(Ea0 + phi*dG)) counted at each
  // firing.  It rides the local-rate machinery: `arrhenius` set, a Function
  // (unbinding) or FunctionProduct (binding) rate law with per-molecule
  // factors, which are the weights ArrheniusExact describes.  phi and Ea0
  // keep their sources so set_param re-resolves them.
  std::shared_ptr<const ArrheniusExact> arrhenius;
  double arr_phi = 0.0;
  double arr_ea0 = 0.0;
  std::string arr_phi_expr; // symbolic source — re-resolved in apply_overrides
  std::string arr_ea0_expr; // symbolic source — re-resolved in apply_overrides

  // For MM
  double mm_Km = 0.0;
  double mm_kcat = 0.0;
  std::string mm_kcat_expr; // symbolic source — re-resolved in apply_overrides
  std::string mm_Km_expr;   // symbolic source — re-resolved in apply_overrides

  // TFUN backing (if rate depends on a table function)
  bool uses_tfun = false;
  std::shared_ptr<TableFunction> tfun;
  TfunCounterSource tfun_counter_source = TfunCounterSource::None;
  std::string tfun_counter_name;
};

// ---- Rule ------------------------------------------------------------------

struct Rule {
  std::string id;
  std::string name;
  int molecularity = 0; // 0 (synthesis from nothing), 1, or 2
  double symmetry_factor = 1.0;
  RateLaw rate_law;

  Pattern reactant_pattern;
  Pattern product_pattern;
  std::vector<RuleOp> operations;

  // Per-ReactantPattern start indices into reactant_pattern.molecules
  // e.g., for 2 ReactantPatterns with 1 molecule each: {0, 1}
  std::vector<int> reactant_pattern_starts;

  // Reactant-to-product component map:
  // reactant flat comp index -> product flat comp index (-1 if deleted)
  std::vector<int> reactant_to_product_map;
  // The same map for molecules: reactant-pattern molecule -> product-pattern
  // molecule, -1 if the rule deletes it.
  std::vector<int> reactant_mol_to_product_mol;

  // True if both reactant patterns bind the same molecule type on the same
  // component type (e.g., A(a) + A(a) → A(a!1).A(a!1)).
  bool same_components = false;

  // Number of separate ProductPatterns in the XML.  A DeleteBond whose two
  // molecules the map sends into different product patterns
  // (RuleOp::separates_products) must actually separate them: the `+`
  // between product patterns requires distinct products.  The engine checks
  // this at fire time, whatever the rule's molecularity, and rejects an
  // event that leaves the molecules still connected (e.g., breaking one bond
  // in a ring).  Shapes that bond-by-bond check cannot decide are listed under
  // checks_product_split below.
  int n_product_patterns = 0;
  std::vector<int> product_pattern_starts; // analogous to reactant_pattern_starts

  // The product pattern that product-pattern molecule `product_mol` is in.
  int product_pattern_of_mol(int product_mol) const {
    int pattern = -1;
    if (product_mol < 0)
      return pattern;
    for (int pi = 0; pi < static_cast<int>(product_pattern_starts.size()); ++pi)
      if (product_pattern_starts[pi] <= product_mol)
        pattern = pi;
    return pattern;
  }

  // What the `+` and `.` between product patterns can do to this rule,
  // settled at load from the map and the operations (classify_product_split
  // in simulator.cpp, issues #104 and #105).  BNG2 applies every operation,
  // then splits the result into connected components and rejects the
  // reaction if one component holds molecules of two product patterns (the
  // `+`) or one product pattern lies in two components (the `.`).
  //
  // A product pattern whose molecules nothing can bring into one complex:
  // they start in different reactant patterns, or the rule creates one,
  // and no bond the rule adds joins them (`A(s~0) + B(a) -> A(s~1).B(a)`).
  // BNG2 generates no reaction for it, and the rule never fires.
  bool products_never_join = false;
  // Molecules the rule writes into different product patterns that start
  // in one complex, where the rule deletes no bond and no molecule that
  // could part them (`A(s~0).B(t~0) -> A(s~1) + B(t~1)`).  BNG2 generates
  // no reaction for it, and the rule never fires.
  bool products_never_split = false;
  // The checks made bond by bond (RuleOp::separates_products and
  // ensure_connected) cannot decide this rule's `+` and `.`, so the engine
  // splits the post-reaction graph the way BNG2 does.  Set for a molecule
  // deleted out of a complex, for a reactant pattern its own bonds do not
  // hold together, and for one the rule's deleted bonds cut into three or
  // more pieces, whenever a `+` or `.` could then fail.
  bool checks_product_split = false;

  // exclude_reactants / include_reactants / exclude_products / include_products
  // Each constraint is one of BNG2's lists: it applies to one reactant or
  // product pattern (by index) and holds every pattern the list names.  A
  // pattern is tested against the whole species (the reactant's complex, or
  // the product's complex after the event), and the patterns of a list are
  // OR'd, as BNG2 does (RxnRule::find_embeddings, RxnRule::build_reaction):
  //   exclude: reject if the species matches ANY of the patterns
  //   include: reject if the species matches NONE of the patterns
  struct Constraint {
    int pattern_idx{};             // which reactant/product pattern (0-based)
    std::vector<Pattern> patterns; // the list's patterns, each one embedding
    bool is_exclude{};             // true = exclude, false = include
    bool is_product{};             // true = product constraint, false = reactant
  };
  std::vector<Constraint> constraints;
};

// Which of a rule's reactant patterns does it TRANSFORM?
//
// A reactant pattern that no operation touches is pure context, and two
// separate results follow from that one fact:
//
//   * every embedding of it yields the identical reaction, so it is counted
//     once per matching COMPLEX rather than once per matching molecule
//     (issue #33);
//   * all of its automorphisms stabilize the reaction center, so it
//     contributes 1 to BNG2's symmetry_factor — which is what makes the
//     factor attributable to the transformed slot on an MM rule (issue #37).
//
// Both readers derive it from the flat reactant-pattern component indices the
// operations already carry (RM stores no per-reactant transformation list,
// but the mapping op -> pattern is exact), so the derivation lives here
// rather than being written twice.
//
// The classification must be conservative: an operation whose reactant
// endpoint failed to resolve at load leaves no trace on any pattern, and
// silently reading that as "context" would halve a real rule's rate.  An
// unresolved endpoint therefore clears `resolvable`, and callers must then
// treat every pattern as transformed.
struct ReactantTransforms {
  std::vector<char> transformed; // one entry per reactant pattern, 1 = touched
  // One entry per reactant pattern, 1 = the rule deletes its whole species
  // (RuleOp::delete_connected).  Such a pattern is transformed, but BNG2
  // makes the SPECIES its reaction center (RxnRule::find_reaction_center), so
  // every match of the pattern into one species is the same reaction: it is
  // counted once per matching complex, like context, and like context it
  // contributes 1 to the symmetry factor, all of its automorphisms fixing the
  // species.
  std::vector<char> species_deleted;
  bool resolvable = false;

  // Convenience for the two-slot callers.  Answers "transformed" for any
  // slot the derivation could not resolve or that does not exist.
  bool is_context(size_t slot) const {
    return resolvable && slot < transformed.size() && transformed[slot] == 0;
  }
  bool deletes_species(size_t slot) const {
    return resolvable && slot < species_deleted.size() && species_deleted[slot] != 0;
  }
};

inline ReactantTransforms reactant_pattern_transforms(const Rule& rule) {
  ReactantTransforms out;
  int const n_rp = static_cast<int>(rule.reactant_pattern_starts.size());
  int const n_rp_mols = static_cast<int>(rule.reactant_pattern.molecules.size());
  if (n_rp <= 0)
    return out;
  out.transformed.assign(static_cast<size_t>(n_rp), 0);
  out.species_deleted.assign(static_cast<size_t>(n_rp), 0);
  out.resolvable = true;

  // pattern molecule index -> reactant pattern index
  auto rp_of_mol = [&](int mi) -> int {
    int p = -1;
    for (int i = 0; i < n_rp; ++i)
      if (rule.reactant_pattern_starts[i] <= mi)
        p = i;
    return p;
  };
  // flat reactant component index -> pattern molecule index
  auto mol_of_flat = [&](int flat) -> int {
    int base = 0;
    for (int mi = 0; mi < n_rp_mols; ++mi) {
      int const nc = static_cast<int>(rule.reactant_pattern.molecules[mi].components.size());
      if (flat >= base && flat < base + nc)
        return mi;
      base += nc;
    }
    return -1;
  };
  auto touch_flat = [&](int flat) {
    int const mi = mol_of_flat(flat);
    int const p = (mi >= 0) ? rp_of_mol(mi) : -1;
    if (p < 0)
      out.resolvable = false;
    else
      out.transformed[static_cast<size_t>(p)] = 1;
  };

  for (const auto& op : rule.operations) {
    switch (op.type) {
    case OpType::StateChange:
      if (op.comp_flat >= 0)
        touch_flat(op.comp_flat);
      else
        out.resolvable = false;
      break;
    case OpType::AddBond:
    case OpType::DeleteBond:
      // Each endpoint is either a reactant component (transforms that
      // pattern) or a component of a molecule the rule synthesizes
      // (product-side only, transforms no reactant pattern).  Anything else
      // is unresolved.
      if (op.comp_flat_a >= 0)
        touch_flat(op.comp_flat_a);
      else if (op.product_mol_a < 0)
        out.resolvable = false;
      if (op.comp_flat_b >= 0)
        touch_flat(op.comp_flat_b);
      else if (op.product_mol_b < 0)
        out.resolvable = false;
      break;
    case OpType::DeleteMolecule: {
      int const mi = op.delete_pattern_mol_idx;
      int const p = (mi >= 0) ? rp_of_mol(mi) : -1;
      if (p < 0) {
        out.resolvable = false;
      } else {
        out.transformed[static_cast<size_t>(p)] = 1;
        if (op.delete_connected)
          out.species_deleted[static_cast<size_t>(p)] = 1;
      }
      break;
    }
    case OpType::AddMolecule:
      break; // product side only
    }
  }
  return out;
}

// ---- Observable ------------------------------------------------------------

struct Observable {
  std::string id;
  std::string name;
  std::string type; // "Molecules" or "Species"
  std::vector<Pattern> patterns;
  bool rate_dependent = false; // true if referenced by a rate law or function
};

// ---- Global function -------------------------------------------------------

struct GlobalFunction {
  std::string name;
  // Raw BNGL expression source.  Compiled into the engine's ExprTk
  // evaluator at engine init (see Engine::Impl::init_eval_layout).  An
  // empty string marks a pure-TFUN function with no wrapper expression.
  std::string expression_text;

  // Local function support
  std::vector<std::string> argument_names; // e.g. {"z"}

  // Observables this function references, split by scope (issue #38).  An
  // observable is LOCAL iff the expression applies it to one of this
  // function's own argument names — `NbrUp(z)` — and GLOBAL when written
  // bare — `Obs_Vol`.  BNG2's `<ListOfReferences>` marks both `Observable`
  // with nothing to tell them apart, so the split comes from parsing
  // `expression_text` (expr::classify_by_tag_application).  Both lists are
  // empty for a non-local function, where every observable is global by
  // construction.
  std::vector<std::string> local_observable_names;  // evaluated at the tagged molecule
  std::vector<std::string> global_observable_names; // read at system scope

  bool is_local() const { return !argument_names.empty(); }

  // BNGL's `reactant_N()` placeholder.  A model that wants the match count
  // of a rule's Nth reactant pattern inside a rate law declares an empty
  // function by that name (`reactant_1()` on its own line in the functions
  // block) and writes `reactant_1()*...` in the rate law.  BNG2 emits it as
  // an ordinary Function with an empty <Expression>, so nothing in the XML
  // says what it means; the name is the whole convention, and NFsim reads it
  // the same way.  Holds N (1-based) for such a placeholder and 0 for every
  // ordinary function.  The value is per rule, so the placeholder has no
  // global value of its own — see Engine::Impl::bind_reactant_counts.
  int reactant_count_index = 0;

  // TFUN backing
  bool is_tfun = false;
  std::shared_ptr<TableFunction> tfun;
  TfunCounterSource tfun_counter_source = TfunCounterSource::None;
  std::string tfun_counter_name;
};

// ---- Initial species -------------------------------------------------------

struct SpeciesInitMol {
  std::string type_name;
  int type_index = -1;
  std::vector<std::pair<std::string, std::string>> comp_states; // (name, state)
};

struct SpeciesInitBond {
  // Indices are (mol_local_idx, comp_name) pairs resolved to flat form
  int mol_a = -1;
  int comp_a = -1; // local component index within mol_a
  int mol_b = -1;
  int comp_b = -1;
};

struct SpeciesInit {
  std::string id;
  std::string name;
  double concentration = 0.0;
  std::string concentration_expr; // symbolic source — re-resolved in apply_overrides
  std::vector<SpeciesInitMol> molecules;
  std::vector<SpeciesInitBond> bonds;
};

// The copies a seed amount instantiates: truncated toward zero, as NFsim's
// `(int)` cast does (NFinput.cpp).  A NaN or negative amount is refused
// (issue #146), as set_initial_amount already refuses one.  NFsim 2.0.1
// refuses a negative amount ("I cannot, in good conscience, make a
// negative number ... of species"), and run_network's SSA refuses it as a
// negative rate; at a NaN amount that SSA never returns.  RuleMonkey seeded
// none, through a cast that was undefined behaviour for NaN.  An amount
// past INT_MAX is refused too: the cast saturated to INT_MAX on arm64 and
// gave INT_MIN on x86-64, so the same model ran at about 2^31 copies on one
// and none on the other.
// `v` for a message, as %g, except that NaN is "NaN" whatever its sign:
// printf spells a NaN "nan", "-nan" or "-nan(ind)" by platform and by the
// sign bit it carries (sqrt(-1) sets it on x86-64).
inline std::string format_number(double v) {
  if (std::isnan(v))
    return "NaN";
  std::array<char, 32> num{};
  std::snprintf(num.data(), num.size(), "%g", v);
  return num.data();
}

inline int seed_copies(double amount, const std::string& species_name) {
  if (!(amount >= 0.0))
    throw std::runtime_error("seed species '" + species_name + "': amount " +
                             format_number(amount) +
                             " is not a molecule count (it must be a finite, non-negative "
                             "number)");
  if (amount >= 2147483648.0)
    throw std::runtime_error("seed species '" + species_name + "': amount " +
                             format_number(amount) + " is more copies than can be seeded (" +
                             std::to_string(std::numeric_limits<int>::max()) + " at most)");
  return static_cast<int>(amount);
}

// A seed species marked `Fixed="1"` in XML (BNGL `$` prefix).  Per
// BNG2 ODE semantics, such a species has d/dt = 0: its population is
// held at the initial value regardless of which reactions fire on it.
// Currently-implemented scope is restricted to single-molecule fixed
// species (no bonds within the pattern, so a copy carries no bond at
// all, not even one between two of its own components); multi-molecule
// complex-fixed is Tier-0 refused.  Multiple Fixed species of the same MoleculeType
// are also refused to avoid overlap/precedence ambiguity during
// replenishment.
struct FixedSpecies {
  int source_init_idx = -1; // index into Model::initial_species
  int mol_type_idx = -1;    // the single molecule's type
  int target_count = 0;     // clamped population (truncated from concentration)
  // The state a copy holds on each component, in the order the seed
  // writes them.  Vector length = MoleculeType::components size.  Each
  // entry is the state index the seed puts on that component (its first
  // state if the seed names none, as seeding leaves it), or -1 for a
  // component with no states.  The clamp synthesizes new copies with
  // exactly these states.
  std::vector<int> required_comp_state;

  // One set of equivalent components: the type's components that share a
  // name (`s` and `s` in `C(s~0~1,s~0~1)`).  BioNetGen treats them as
  // interchangeable, so `C(s~1,s~0)` is the species `C(s~0,s~1)`, and a
  // molecule is a copy of the Fixed species when each set holds the
  // seed's states in some order: sorted, the states the set's components
  // hold equal `states`.  The loader gives every component of a set one
  // state list (unify_equivalent_state_lists), so a state index means the
  // same state on each of them.  Sets of components with no states are
  // not kept, and sets of one component come first.
  struct EquivalentComponents {
    std::vector<int> comps;  // component indices into MoleculeType::components
    std::vector<int> states; // required_comp_state over `comps`, sorted ascending
  };
  std::vector<EquivalentComponents> match_sets;
};

// ---- MatchOnce on a transformed reactant (issue #153) ----------------------

// A reactant pattern marked MatchOnce (`{MatchOnce}A(s~0) -> A(s~1)`,
// matchOnce="1" in the XML) that its rule transforms, short of deleting its
// whole species.
//
// BioNetGen gives such a pattern ONE reaction per matching species: its
// subgraph search stops at the first embedding (SpeciesGraph.pm), and the
// rule acts on that one.  RuleMonkey counts a transformed reactant once per
// placement of its reaction center (issue #88), so it agrees with BioNetGen
// only where a complex can hold at most one placement.  Elsewhere it would
// run the rule up to as many times too fast as a complex holds matches, so
// such a slot is refused at load.  Matching BioNetGen there would take
// more than a per-complex count: which match it acts on follows its own
// ordering of the species' molecules (a sort on each molecule's own type,
// components, states and bond counts, ties left in the order the network
// generator built the species in), and that choice decides the products.
//
// A pattern the rule does not transform, and one whose whole species the
// rule deletes, are already counted once per complex (issues #33, #97), so
// neither is recorded here.
struct MatchOnceSlot {
  std::string rule_id;
  std::string rule_name;
  std::string pattern_text; // the reactant pattern, as BNGL, for messages
  int pattern_index = -1;   // which of the rule's reactant patterns
  // Why a complex can hold two placements whatever the model's bonds, or ""
  // when that turns on which molecules can bond to which (below).
  std::string always;
  // A pattern molecule holding part of the rule's reaction center: a
  // component whose state or bond the rule changes, or the molecule itself
  // when the rule deletes it.
  struct CenterMolecule {
    int type_index = -1;
    // Its components listed free (BNGL `A(b)`), one entry per listing, by
    // the molecule type's component name.
    std::vector<std::string> free_names;
    // Its index in the rule's reactant pattern.
    int pattern_molecule = -1;
    // In the center only because the rate law's local function is tagged
    // on it: RM counts one instance per tagged molecule a placement
    // reaches (docs/model_semantics.md), so a second molecule of its type
    // in the complex is a second instance.
    bool rate_tag = false;
  };
  std::vector<CenterMolecule> centers;
};

// A component of a molecule type, by the type's own name for it: (type
// index, component name).  A type that declares a name twice has one site
// for both copies.
using BondSite = std::pair<int, std::string>;

// Which sites a bond between two molecules can join: a seed species' bond, a
// rule's AddBond, or a bond a session brought in.  Each bond is listed both
// ways.  A bond within one molecule is left out; it does not bring a second
// molecule into the complex.
struct BondGraph {
  std::map<BondSite, std::set<BondSite>> edges;
  // A bond RM could not place on two sites, for the message, or "".  The
  // walk cannot follow it, so it refuses every slot it would decide.
  std::string unresolved;
};

// The molecule type's own name for a component a pattern names `name`
// (MoleculeType::pattern_component_index), or `name` if it has none.
inline std::string type_component_name(const MoleculeType& mt, const std::string& name) {
  int const ci = mt.pattern_component_index(name);
  return ci >= 0 ? mt.components[ci].name : name;
}

inline int declared_components(const MoleculeType& mt, const std::string& name) {
  int n = 0;
  for (const auto& c : mt.components)
    if (c.name == name)
      ++n;
  return n;
}

// Species-XML component index -> molecule-type component index, for one
// molecule of a seed species, -1 where the type has no such component.
// Repeated names match in order: the N-th `b` of the species is the N-th
// `b` of the type.
inline std::vector<int> seed_component_mapping(const SpeciesInitMol& sim,
                                               const MoleculeType& mtype) {
  std::vector<int> mapping(sim.comp_states.size(), -1);
  std::unordered_map<std::string, int> name_count;
  for (int ci = 0; ci < static_cast<int>(sim.comp_states.size()); ++ci) {
    const auto& cname = sim.comp_states[ci].first;
    int const occurrence = name_count[cname]++;
    int found = 0;
    for (int mi = 0; mi < static_cast<int>(mtype.components.size()); ++mi) {
      if (mtype.components[mi].name == cname) {
        if (found == occurrence) {
          mapping[ci] = mi;
          break;
        }
        ++found;
      }
    }
  }
  return mapping;
}

// Why one complex can hold two placements of `slot`'s reaction center,
// given the bonds `graph` allows, or "" when it cannot.
//
// The rule changes no component a center molecule's type declares twice, so
// one placement maps each center molecule to one molecule of the complex.
// Two placements differ in at least one of them, so the complex holds a
// second molecule of that one's type, T: a chain of bonds from the first,
// leaving it through a component the pattern does not list free, across
// molecules each entered through one component and left through another
// (or through a second copy of the same name), to the second.  Every such
// chain follows a walk in `graph` from T back to T, so when no walk does,
// for any center molecule, no complex holds two placements.
inline std::string match_once_reason(const std::vector<MoleculeType>& types,
                                     const MatchOnceSlot& slot, const BondGraph& graph) {
  if (!slot.always.empty())
    return slot.always;
  if (!graph.unresolved.empty())
    return graph.unresolved;
  if (slot.centers.empty())
    return "the rule's reaction center did not resolve";
  auto valid = [&](int type) { return type >= 0 && type < static_cast<int>(types.size()); };
  auto declared = [&](int type, const std::string& name) {
    return valid(type) ? declared_components(types[type], name) : 1;
  };
  auto site_text = [&](const BondSite& s) {
    return (valid(s.first) ? types[s.first].name : std::string("?")) + "(" + s.second + ")";
  };
  auto names_of = [&](int type) {
    std::set<std::string> names;
    if (valid(type))
      for (const auto& c : types[type].components)
        names.insert(c.name);
    return names;
  };
  for (const auto& center : slot.centers) {
    int const t = center.type_index;
    if (!valid(t))
      return "the pattern's molecule type did not resolve";
    const MoleculeType& mt = types[t];
    // Breadth-first over (molecule type, the component it was entered by),
    // remembering how each was reached, for the message.
    BondSite const origin{t, std::string()};
    std::map<BondSite, std::pair<BondSite, BondSite>> came_from; // state -> (left by, previous)
    std::deque<BondSite> queue;
    // The bonds from the center molecule to the second T: ... `left_by` of
    // `state` to `to`.
    auto found = [&](BondSite state, const BondSite& left_by, const BondSite& to) {
      std::vector<std::pair<BondSite, BondSite>> links{{left_by, to}};
      while (state != origin) {
        auto const& [by, prev] = came_from.at(state);
        links.emplace_back(by, state);
        state = prev;
      }
      const std::string& first = links.back().first.second;
      std::string out = center.rate_tag ? "the rate law tags " + mt.name + " per molecule, " : "";
      out += "the pattern does not list " +
             std::string(declared_components(mt, first) > 1 ? "every " : "") + mt.name + "(" +
             first + ") free, and a complex may hold a second " + mt.name + " through the " +
             (links.size() > 1 ? "bonds " : "bond ");
      for (auto it = links.rbegin(); it != links.rend(); ++it)
        out +=
            (it == links.rbegin() ? "" : ", ") + site_text(it->first) + "-" + site_text(it->second);
      return out;
    };
    auto step = [&](const BondSite& state, const BondSite& left_by) -> std::string {
      auto const edges = graph.edges.find(left_by);
      if (edges == graph.edges.end())
        return {};
      for (const BondSite& to : edges->second) {
        if (to.first == t)
          return found(state, left_by, to);
        if (came_from.emplace(to, std::pair{left_by, state}).second)
          queue.push_back(to);
      }
      return {};
    };
    // Leave the center molecule through a component the pattern leaves free
    // to be bound: one it does not list free, or lists free fewer times than
    // T declares it.
    for (const auto& name : names_of(t)) {
      int const listed =
          static_cast<int>(std::count(center.free_names.begin(), center.free_names.end(), name));
      if (listed < declared_components(mt, name))
        if (std::string why = step(origin, {t, name}); !why.empty())
          return why;
    }
    while (!queue.empty()) {
      BondSite const state = std::move(queue.front());
      queue.pop_front();
      for (const auto& name : names_of(state.first)) {
        if (name == state.second && declared(state.first, name) < 2)
          continue; // its one copy holds the bond the walk came in by
        if (std::string why = step(state, {state.first, name}); !why.empty())
          return why;
      }
    }
  }
  return {};
}

// ---- Complete model --------------------------------------------------------

struct Model {
  std::vector<MoleculeType> molecule_types;
  std::unordered_map<std::string, int> molecule_type_index;

  // Energy patterns compiled for the Arrhenius rules on the exact path
  // (RateLaw::arrhenius, issue #109); each pattern's energy is re-resolved in
  // apply_overrides.
  ArrheniusModel arrhenius;

  std::vector<Rule> rules;
  std::vector<Observable> observables;

  std::unordered_map<std::string, double> parameters;
  std::vector<std::string> parameter_names_ordered;

  // The same parameters as functions, energy patterns and Arrhenius rates read
  // them: in full, as BNG2.pl's simulators do.  `parameters` has the eight
  // digits of `<Parameter value=>`, from which `100+(third-2*sixth)*big` is 90
  // at big = 1e9, for 100 (issue #269).  Set by the simulator, with the
  // overrides in force; has every name in `parameters`.
  std::unordered_map<std::string, double> function_parameters;

  // The `<Parameter value=>` attribute verbatim, keyed by parameter id.
  // This is what `parameters` holds after load: it is what NFsim reads, so
  // resolving it (rather than `expr=`) keeps RM's cold-start numbers in
  // NFsim parity even where BNG2's writer rounds `value` to fewer digits
  // than `expr` carries (e.g. `value="6.0221408e+23" expr="6.02214076e23"`).
  //
  // For BNG2-emitted XML this is a plain numeric literal.  Hand-authored
  // XML may put a symbolic expression here instead, which is why it is
  // resolved through the evaluator rather than parsed as a double.
  std::unordered_map<std::string, std::string> parameter_value_attrs;

  // The `<Parameter expr=>` attribute verbatim, keyed by parameter id —
  // the SYMBOLIC source (`LT = ((AT_nM*1e-9)*NA)*V_sim`) that BNG2 emits
  // alongside the resolved `value`.  This is what makes a `set_param`
  // override reach a *derived* parameter: `value` is already collapsed to
  // a number, so re-resolving it can never propagate an override, while
  // re-resolving `expr` can (issue #23).
  //
  // `parameters` takes a value from here only where the active overrides
  // actually move it — see the symbolic-baseline gate in
  // RuleMonkeySimulator::Impl, which keeps the rest bit-identical to
  // `value`.  `function_parameters` takes it wherever it agrees with the
  // eight digits of `value`.  Entries are absent for
  // parameters that declare no `expr` (hand-authored XML), and those keep
  // the `parameter_value_attrs` behaviour.
  std::unordered_map<std::string, std::string> parameter_expr_attrs;

  // Whether the XML says it is from BNG2 2.9.4 or 2.9.5, where `a && b` in a
  // parameter is the value of b, and not 1 (issue #270).
  bool and_gives_last = false;

  std::vector<std::string> observable_names_ordered;

  std::vector<GlobalFunction> functions;
  std::unordered_map<std::string, int> function_index;

  std::unordered_map<std::string, int> observable_index;

  std::vector<SpeciesInit> initial_species;
  std::vector<FixedSpecies> fixed_species; // forward-declared; defined below

  // Every MatchOnce reactant pattern a rule transforms (issue #153; see
  // MatchOnceSlot), read off the rules as written, before an Arrhenius rule
  // is expanded at load.
  std::vector<MatchOnceSlot> match_once_slots;

  std::string xml_path;

  int mol_type_index(const std::string& name) const {
    auto it = molecule_type_index.find(name);
    return (it != molecule_type_index.end()) ? it->second : -1;
  }
};

} // namespace rulemonkey
