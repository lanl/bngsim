#include "engine.hpp"

#include "agent_pool.hpp"
#include "canonical.hpp"
#include "engine_profile.hpp"
#include "event_trace.hpp"
#include "expr_eval.hpp"
#include "model.hpp"
#include "mol_set.hpp"
#include "table_function.hpp"

#include "bngsim/expression.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

// For the two functions that recount one (rule, molecule) row, which run
// about 100 times per event on a rule-rich model.  Left to itself Clang
// calls them, for 3% more instructions on `machine` and `e9` (issue #128).
#ifdef _MSC_VER
#define RM_ALWAYS_INLINE __forceinline
#else
#define RM_ALWAYS_INLINE [[gnu::always_inline]] inline
#endif

// Dev-time profiler infrastructure (gates, profile struct definitions,
// end-of-run report bodies) lives in engine_profile.hpp; the eight
// profile struct *instances* are per-Engine members on Engine::Impl
// below and AgentPool in agent_pool.hpp.  Every `if constexpr
// (k*Profile)` site dead-strips in default builds (master gate off);
// turn it on with cmake -DRULEMONKEY_ENABLE_DEV_PROFILES=ON.

namespace rulemonkey {

// All TU-local helpers, structs, classes, and constants live in this
// anonymous namespace.  Anything outside it (Engine::Impl and the
// out-of-class Engine member definitions) is part of the engine's
// implementation surface; everything inside is private to this TU and
// has internal linkage by default.

namespace {

// ---------------------------------------------------------------------------
// Schema fingerprint — gates load_state on XML mismatch.
//
// The pool serialization (write_state / read_state) stores molecule
// instances and components by integer indices into Model::molecule_types
// and MoleculeType::components.  A state file written against one XML
// can be read against a different XML without runtime errors, but every
// index then refers to a different schema slot — silently corrupt
// trajectories.
//
// We compute an FNV-1a 64-bit hash over the canonical schema text
// (molecule type names, ordered component names, ordered allowed
// states) at save_state and re-compute on load_state; mismatch throws
// loudly with the saved-vs-current digests so the caller can see they
// passed the wrong XML.  Parameter values, rate constants, and seed
// species do NOT participate — those are run-time inputs that legally
// vary between save and load (e.g., resuming a checkpoint with
// modified set_param overrides).
// ---------------------------------------------------------------------------
uint64_t compute_schema_fingerprint(const Model& model) {
  // FNV-1a 64-bit.
  constexpr uint64_t kOffset = 14695981039346656037ULL;
  constexpr uint64_t kPrime = 1099511628211ULL;
  uint64_t h = kOffset;
  auto absorb = [&](std::string_view s) {
    for (unsigned char const c : s) {
      h ^= c;
      h *= kPrime;
    }
    h ^= '\0';
    h *= kPrime; // record-separator
  };
  for (const auto& mt : model.molecule_types) {
    absorb(mt.name);
    for (const auto& comp : mt.components) {
      absorb(comp.name);
      for (const auto& st : comp.allowed_states)
        absorb(st);
      absorb("/c"); // component terminator
    }
    absorb("/m"); // molecule-type terminator
  }
  return h;
}

// ---------------------------------------------------------------------------
// Helper: check that all assigned pattern molecules map to distinct actual
// molecules.  BNGL semantics require each molecule node in a pattern to
// correspond to a different actual molecule; without this check, a self-bonded
// molecule (e.g. A(x!1,y!1)) could satisfy a two-molecule ring pattern
// (e.g. A(x!1,y!2).A(x!2,y!1)) by mapping both pattern molecules to
// the same actual molecule.
// ---------------------------------------------------------------------------
bool all_distinct_molecules(const std::vector<int>& mol_assignments, int start, int end) {
  for (int i = start; i < end; ++i) {
    if (mol_assignments[i] < 0)
      continue;
    for (int j = i + 1; j < end; ++j) {
      if (mol_assignments[j] == mol_assignments[i])
        return false;
    }
  }
  return true;
}

// The molecule pool lives in agent_pool.hpp.
using engine_detail::AgentPool;
using engine_detail::ClassicStreamScope;
using engine_detail::ComponentInstance;
using engine_detail::MoleculeInstance;
using engine_detail::MolSet;
using engine_detail::StateFileReader;

// The molecule pool as the energy-pattern matcher reads it (energy_match.hpp):
// a component's name is its molecule type's slot name, interned.
class PoolView {
public:
  PoolView(const AgentPool& pool, const std::vector<std::vector<int>>& slot_names)
      : pool_(pool), slot_names_(slot_names) {}
  int type_of(int mol) const { return pool_.molecule(mol).type_index; }
  int mol_of(int comp) const { return pool_.mol_of_comp(comp); }
  int name_of(int comp) const {
    const MoleculeInstance& m = pool_.molecule(pool_.mol_of_comp(comp));
    for (std::size_t k = 0; k < m.comp_ids.size(); ++k)
      if (m.comp_ids[k] == comp)
        return slot_names_[m.type_index][k];
    return -1;
  }
  int state_of(int comp) const { return pool_.component(comp).state_index; }
  int partner_of(int comp) const { return pool_.component(comp).bond_partner; }
  void comps_named(int mol, int name, std::vector<int>& out) const {
    const MoleculeInstance& m = pool_.molecule(mol);
    const auto& names = slot_names_[m.type_index];
    for (std::size_t k = 0; k < m.comp_ids.size(); ++k)
      if (names[k] == name)
        out.push_back(m.comp_ids[k]);
  }

private:
  // Not owned: a view lives for one weight or one firing.
  const AgentPool& pool_; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  const std::vector<std::vector<int>>&
      slot_names_; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
};

// ===========================================================================
// PostGraph — the complexes an event will leave, before it fires
// ===========================================================================
// What a product constraint is tested on (Engine::product_constraints_hold):
// a copy of the molecules an event's complexes keep, with the rule's
// operations applied to the copy.  It answers the accessors the embedding
// code reads from an AgentPool -- molecule, component, mol_of_comp,
// complex_of, molecules_in_complex -- so the same matcher runs on it.  Flat
// arrays and nothing else: no free lists, no type index, no label cache.  Its
// complexes are found once, by find_complexes(), after the last edit, rather
// than kept up to date bond by bond.  One graph serves every event: clear()
// empties it but keeps its buffers, so a copy allocates only when it is the
// largest yet.
class PostGraph {
public:
  explicit PostGraph(const Model& model) : model_(model) {}

  void clear() {
    n_mols_ = 0;
    n_cx_ = 0;
    comps_.clear();
    comp_to_mol_.clear();
  }

  // A molecule of the given type, its components in their default states:
  // the first state if the component has any, as AgentPool::add_molecule.
  int add_molecule(int type_index) {
    int const m = n_mols_++;
    if (m == static_cast<int>(mols_.size()))
      mols_.emplace_back();
    auto& mol = mols_[m];
    mol.type_index = type_index;
    mol.active = true;
    mol.complex_id = -1;
    mol.comp_ids.clear();
    const auto& mtype = model_.molecule_types[type_index];
    for (const auto& ct : mtype.components) {
      mol.comp_ids.push_back(static_cast<int>(comps_.size()));
      comps_.push_back({ct.allowed_states.empty() ? -1 : 0, -1});
      comp_to_mol_.push_back(m);
    }
    return m;
  }

  void set_state(int comp, int state) { comps_[comp].state_index = state; }
  // As AgentPool::increment_state and decrement_state: stop at the ends.
  void increment_state(int comp) {
    const auto& mol = mols_[comp_to_mol_[comp]];
    const auto& mtype = model_.molecule_types[mol.type_index];
    for (size_t i = 0; i < mol.comp_ids.size(); ++i) {
      if (mol.comp_ids[i] != comp)
        continue;
      if (comps_[comp].state_index <
          static_cast<int>(mtype.components[i].allowed_states.size()) - 1)
        ++comps_[comp].state_index;
      return;
    }
  }
  void decrement_state(int comp) {
    if (comps_[comp].state_index > 0)
      --comps_[comp].state_index;
  }
  void set_partner(int comp, int partner) { comps_[comp].bond_partner = partner; }
  bool bound(int comp) const { return comps_[comp].bond_partner >= 0; }
  void add_bond(int a, int b) {
    comps_[a].bond_partner = b;
    comps_[b].bond_partner = a;
  }

  // Label every molecule with its connected complex.  Call after the last
  // edit and before any complex is read.
  void find_complexes() {
    for (int m0 = 0; m0 < n_mols_; ++m0) {
      if (mols_[m0].complex_id >= 0)
        continue;
      int const cx = n_cx_++;
      if (cx == static_cast<int>(members_.size()))
        members_.emplace_back();
      members_[cx].clear();
      mols_[m0].complex_id = cx;
      stack_.assign(1, m0);
      while (!stack_.empty()) {
        int const m = stack_.back();
        stack_.pop_back();
        members_[cx].push_back(m);
        for (int const c : mols_[m].comp_ids) {
          int const p = comps_[c].bond_partner;
          if (p < 0)
            continue;
          int const pm = comp_to_mol_[p];
          if (mols_[pm].complex_id < 0) {
            mols_[pm].complex_id = cx;
            stack_.push_back(pm);
          }
        }
      }
    }
  }

  const MoleculeInstance& molecule(int m) const { return mols_[m]; }
  const ComponentInstance& component(int c) const { return comps_[c]; }
  int mol_of_comp(int c) const { return comp_to_mol_[c]; }
  int complex_of(int m) const { return mols_[m].complex_id; }
  const std::vector<int>& molecules_in_complex(int cx) const { return members_[cx]; }

private:
  const Model& model_; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  // mols_ and members_ hold n_mols_ and n_cx_ live entries; the rest are
  // kept for their buffers.
  std::vector<MoleculeInstance> mols_;
  int n_mols_ = 0;
  std::vector<ComponentInstance> comps_;
  std::vector<int> comp_to_mol_;
  std::vector<std::vector<int>> members_;
  int n_cx_ = 0;
  std::vector<int> stack_;
};

// ===========================================================================
// Pattern matching — embedding counting
// ===========================================================================

// Count the number of valid embeddings of a PatternMolecule into a molecule
// instance. Optionally enumerate all valid component assignments.
//
// When `reacting_local` is non-null, the returned count (and the list of
// assignments, if requested) is deduplicated by reacting-component targets:
// two injective mappings that send the SAME local pattern component indices
// listed in `reacting_local` to the SAME molecule components are collapsed
// to a single embedding.  This matches NFsim's convention of treating
// multiple ways to fill in non-reacting pattern components on the same
// molecule as one physical reaction (see NFsim's checkForEquality in
// NFreactions/reactions/reaction.cpp and MappingSet::checkForEquality in
// NFreactions/mappings/mappingSet.cpp).  Without dedup, a 2-component
// shorthand pattern like L(s!+,s) on a 3-site L with one free site over-
// counts each ligand by the number of ways to assign the non-reacting
// `!+` component to the ligand's bonded sites.
//
// An EMPTY list collapses every embedding into one: the molecule itself is
// the reaction center — a rule that deletes it and touches none of its
// components — so every embedding is the same reaction (issue #88; `A(b)
// -> 0 DeleteMolecules` on an A(b,b) fired 2x).  Pass null for no collapse.
//
// This is the matcher as it was before issue #130, kept word for word.  It
// runs for a pattern molecule with no compiled components, and it is the
// oracle of kSingleMatchInvariant.  Everything else goes through
// count_embeddings_single below, which must return what this returns.
template <class Pool>
int count_embeddings_single_reference(const Pool& pool, int mol_id, const PatternMolecule& pm,
                                      const Model& model,
                                      std::vector<std::vector<int>>* all_assignments,
                                      const std::vector<int>* reacting_local) {

  auto& mol = pool.molecule(mol_id);
  if (!mol.active || mol.type_index != pm.type_index)
    return 0;

  auto& mtype = model.molecule_types[pm.type_index];
  int const n_pat = static_cast<int>(pm.components.size());
  if (n_pat == 0) {
    // Pattern with no component constraints: 1 embedding
    if (all_assignments)
      all_assignments->emplace_back();
    return 1;
  }

  // For each pattern component, find candidate actual components
  std::vector<std::vector<int>> candidates(n_pat);
  for (int pi = 0; pi < n_pat; ++pi) {
    auto& pc = pm.components[pi];
    for (int ci = 0; ci < static_cast<int>(mol.comp_ids.size()); ++ci) {
      // The molecule's component ci is the type's component ci.
      if (!pattern_component_fits(mtype, pc, ci))
        continue;

      int const comp_id = mol.comp_ids[ci];
      auto& comp = pool.component(comp_id);

      // Check state constraint
      if (pc.required_state_index >= 0 && comp.state_index != pc.required_state_index)
        continue;

      // Check bond constraint.  Bound and BoundTo share the
      // "bond_partner must exist" gate, but BoundTo also has a
      // partner-identity check that runs in a later phase, so the
      // cases stay textually parallel rather than collapsed into
      // fall-through.  NOLINT(bugprone-branch-clone)
      switch (pc.bond_constraint) {
      case BondConstraint::Free:
        if (comp.bond_partner >= 0)
          continue;
        break;
      // NOLINTNEXTLINE(bugprone-branch-clone)
      case BondConstraint::Bound:
        if (comp.bond_partner < 0)
          continue;
        break;
      case BondConstraint::BoundTo:
        if (comp.bond_partner < 0)
          continue;
        // BoundTo validation deferred to bond-pair check
        break;
      case BondConstraint::Wildcard:
        break;
      }

      candidates[pi].push_back(ci);
    }
  }

  // Check all candidates non-empty
  for (int pi = 0; pi < n_pat; ++pi)
    if (candidates[pi].empty())
      return 0;

  // Enumerate valid assignments (backtracking, no duplicate components)
  int count = 0;
  std::vector<int> assignment(n_pat, -1);
  std::vector<bool> used(mol.comp_ids.size(), false);

  // Lambda recursion via explicit self-pass — avoids the std::function vtable
  // dispatch + heap alloc on every recursive call.  This routine is on the
  // hot path of propensity update and observable evaluation.
  auto enumerate = [&](auto& self, int pi) -> void {
    if (pi == n_pat) {
      // Valid assignment found
      if (all_assignments)
        all_assignments->push_back(assignment);
      ++count;
      return;
    }
    for (int const ci : candidates[pi]) {
      if (used[ci])
        continue;
      assignment[pi] = ci;
      used[ci] = true;
      self(self, pi + 1);
      used[ci] = false;
    }
  };

  enumerate(enumerate, 0);

  // Deduplicate by reacting-component targets if requested.
  // Two embeddings that send all `reacting_local` pattern components to the
  // same molecule-side component indices are the same physical reaction.
  if (reacting_local && all_assignments && count > 1) {
    std::set<std::vector<int>> seen;
    std::vector<std::vector<int>> deduped;
    deduped.reserve(all_assignments->size());
    for (auto& emb : *all_assignments) {
      std::vector<int> key;
      key.reserve(reacting_local->size());
      for (int const rci : *reacting_local) {
        if (rci >= 0 && rci < static_cast<int>(emb.size()))
          key.push_back(emb[rci]);
      }
      if (seen.insert(key).second)
        deduped.push_back(std::move(emb));
    }
    *all_assignments = std::move(deduped);
    count = static_cast<int>(all_assignments->size());
  } else if (reacting_local && count > 1) {
    // Count-only path: recompute count via explicit enumeration with dedup.
    std::set<std::vector<int>> seen;
    std::vector<int> tmp(n_pat, -1);
    std::vector<bool> tmp_used(mol.comp_ids.size(), false);
    int deduped_count = 0;
    auto enumerate2 = [&](auto& self, int pi) -> void {
      if (pi == n_pat) {
        std::vector<int> key;
        key.reserve(reacting_local->size());
        for (int const rci : *reacting_local) {
          if (rci >= 0 && rci < n_pat)
            key.push_back(tmp[rci]);
        }
        if (seen.insert(key).second)
          ++deduped_count;
        return;
      }
      for (int const ci : candidates[pi]) {
        if (tmp_used[ci])
          continue;
        tmp[pi] = ci;
        tmp_used[ci] = true;
        self(self, pi + 1);
        tmp_used[ci] = false;
      }
    };
    enumerate2(enumerate2, 0);
    count = deduped_count;
  }

  return count;
}

// Index of the lowest set bit of `v`, which must not be zero.  Portable
// std::countr_zero (C++20; we target C++17).
inline int lowest_bit(std::uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(v);
#elif defined(_MSC_VER) && defined(_WIN64)
  unsigned long idx;
  _BitScanForward64(&idx, v);
  return static_cast<int>(idx);
#else
  int idx = 0;
  while ((v & 1) == 0) {
    v >>= 1;
    ++idx;
  }
  return idx;
#endif
}

// Whether component instance `comp` has the state and the bond `cc` asks for.
// BoundTo asks here only for some bond; the caller checks which one.
inline bool component_admits(const CompiledComponent& cc, const ComponentInstance& comp) {
  if (cc.required_state_index >= 0 && comp.state_index != cc.required_state_index)
    return false;
  switch (cc.bond_constraint) {
  case BondConstraint::Free:
    return comp.bond_partner < 0;
  case BondConstraint::Bound:
  case BondConstraint::BoundTo:
    return comp.bond_partner >= 0;
  case BondConstraint::Wildcard:
    break;
  }
  return true;
}

// Call `leaf()` for every way to send pattern components pi..n_pat-1 to
// distinct molecule components, each to one of its `candidates` bits and none
// to one in `used`, with the choice in `assignment`.  Lowest bit first, so
// the order is the ascending one count_embeddings_single_reference tries.
template <class Leaf>
void for_each_assignment(const std::uint64_t* candidates, int n_pat, int* assignment, int pi,
                         std::uint64_t used, Leaf& leaf) {
  if (pi == n_pat) {
    leaf();
    return;
  }
  for (std::uint64_t left = candidates[pi] & ~used; left != 0; left &= left - 1) {
    int const ci = lowest_bit(left);
    assignment[pi] = ci;
    for_each_assignment(candidates, n_pat, assignment, pi + 1, used | (std::uint64_t{1} << ci),
                        leaf);
  }
}

// The components of molecule `mol_id` each component of `pm`, which is
// compiled, can go to, as bits in `candidates`.  Returns how many components
// that is, or -1 if one of them, or `pm` itself, has no match.  `one_way` says
// that every component has one candidate, all of them different.
template <class Pool>
int find_candidates(const Pool& pool, int mol_id, const PatternMolecule& pm,
                    std::uint64_t* candidates, bool& one_way) {
  const auto& mol = pool.molecule(mol_id);
  if (!mol.active || mol.type_index != pm.type_index)
    return -1;
  int const n_pat = static_cast<int>(pm.compiled.size());
  int const* const comp_ids = mol.comp_ids.data();
  std::uint64_t seen = 0;
  one_way = true;
  for (int pi = 0; pi < n_pat; ++pi) {
    const CompiledComponent& cc = pm.compiled[pi];
    std::uint64_t found = 0;
    for (std::uint64_t left = cc.type_comps; left != 0; left &= left - 1) {
      int const ci = lowest_bit(left);
      if (component_admits(cc, pool.component(comp_ids[ci])))
        found |= std::uint64_t{1} << ci;
    }
    if (found == 0)
      return -1;
    one_way = one_way && (found & (found - 1)) == 0 && (found & seen) == 0;
    seen |= found;
    candidates[pi] = found;
  }
  return n_pat;
}

// count_embeddings_single for a pattern molecule with compiled components.
// Nothing on the heap except the assignments asked for and the keys of the
// reacting-component collapse, which runs only where there is something to
// collapse.
template <class Pool>
int count_embeddings_single_compiled(const Pool& pool, int mol_id, const PatternMolecule& pm,
                                     std::vector<std::vector<int>>* all_assignments,
                                     const std::vector<int>* reacting_local) {
  // Written up to n_pat and read no further.  NOLINTNEXTLINE(*-member-init)
  std::uint64_t candidates[kMaxCompiledComponents];
  bool one_way = true;
  int const n_pat = find_candidates(pool, mol_id, pm, candidates, one_way);
  if (n_pat < 0)
    return 0;

  if (one_way) {
    if (all_assignments) {
      auto& only = all_assignments->emplace_back(n_pat);
      for (int pi = 0; pi < n_pat; ++pi)
        only[pi] = lowest_bit(candidates[pi]);
    }
    return 1;
  }

  int count = 0;
  int assignment[kMaxCompiledComponents]; // NOLINT(*-member-init): as `candidates`
  auto on_assignment = [&]() {
    if (all_assignments)
      all_assignments->emplace_back(assignment, assignment + n_pat);
    ++count;
  };
  for_each_assignment(candidates, n_pat, assignment, 0, 0, on_assignment);

  // Collapse the assignments that agree on the reacting components, as
  // count_embeddings_single_reference does.
  if (reacting_local && all_assignments && count > 1) {
    std::set<std::vector<int>> seen_keys;
    std::vector<std::vector<int>> deduped;
    deduped.reserve(all_assignments->size());
    for (auto& emb : *all_assignments) {
      std::vector<int> key;
      key.reserve(reacting_local->size());
      for (int const rci : *reacting_local) {
        if (rci >= 0 && rci < static_cast<int>(emb.size()))
          key.push_back(emb[rci]);
      }
      if (seen_keys.insert(key).second)
        deduped.push_back(std::move(emb));
    }
    *all_assignments = std::move(deduped);
    count = static_cast<int>(all_assignments->size());
  } else if (reacting_local && count > 1) {
    std::set<std::vector<int>> seen_keys;
    int deduped_count = 0;
    auto on_key = [&]() {
      std::vector<int> key;
      key.reserve(reacting_local->size());
      for (int const rci : *reacting_local) {
        if (rci >= 0 && rci < n_pat)
          key.push_back(assignment[rci]);
      }
      if (seen_keys.insert(key).second)
        ++deduped_count;
    };
    for_each_assignment(candidates, n_pat, assignment, 0, 0, on_key);
    count = deduped_count;
  }

  return count;
}

// The two matchers side by side (kSingleMatchInvariant).
template <class Pool>
int count_embeddings_single_checked(const Pool& pool, int mol_id, const PatternMolecule& pm,
                                    const Model& model,
                                    std::vector<std::vector<int>>* all_assignments,
                                    const std::vector<int>* reacting_local) {
  auto fail = [&](const char* what, int compiled, int reference) {
    std::fprintf(stderr, "[single_match_invariant] type %s molecule %d: %s (%d, reference %d)\n",
                 pm.type_name.c_str(), mol_id, what, compiled, reference);
    std::abort();
  };
  std::vector<std::vector<int>> ref_assignments;
  if (all_assignments)
    ref_assignments = *all_assignments;
  int const ref = count_embeddings_single_reference(
      pool, mol_id, pm, model, all_assignments ? &ref_assignments : nullptr, reacting_local);
  if (pm.compiled.size() != pm.components.size()) {
    if (pm.type_index >= 0 && can_compile_components(model.molecule_types[pm.type_index], pm))
      fail("pattern was not compiled at load", static_cast<int>(pm.compiled.size()),
           static_cast<int>(pm.components.size()));
    if (all_assignments)
      *all_assignments = std::move(ref_assignments);
    return ref;
  }
  int const count =
      count_embeddings_single_compiled(pool, mol_id, pm, all_assignments, reacting_local);
  if (count != ref)
    fail("counts differ", count, ref);
  if (all_assignments && *all_assignments != ref_assignments)
    fail("assignments differ", static_cast<int>(all_assignments->size()),
         static_cast<int>(ref_assignments.size()));
  return count;
}

// The embeddings of pattern molecule `pm` in molecule `mol_id`: how many, and
// in `all_assignments`, if given, which, appended in ascending order of
// component index.  Samplers index that list with a random draw, so its order
// is part of the result.  `reacting_local` is described above
// count_embeddings_single_reference.
template <class Pool>
int count_embeddings_single(const Pool& pool, int mol_id, const PatternMolecule& pm,
                            const Model& model,
                            std::vector<std::vector<int>>* all_assignments = nullptr,
                            const std::vector<int>* reacting_local = nullptr) {
  if constexpr (kSingleMatchInvariant)
    return count_embeddings_single_checked(pool, mol_id, pm, model, all_assignments,
                                           reacting_local);
  else if (pm.compiled.size() == pm.components.size())
    return count_embeddings_single_compiled(pool, mol_id, pm, all_assignments, reacting_local);
  else
    return count_embeddings_single_reference(pool, mol_id, pm, model, all_assignments,
                                             reacting_local);
}

// For multi-molecule pattern matching with bond constraints:
// Given a set of molecule-to-instance assignments, verify that bond pairs
// in the pattern are satisfied.
template <class Pool>
bool check_pattern_bonds(
    const Pool& pool, const Pattern& pat,
    const std::vector<int>& mol_assignments, // pattern mol idx -> actual mol_id
    const std::vector<std::vector<int>>&
        comp_maps) { // per-mol: pattern comp idx -> actual comp local idx

  for (auto& bond : pat.bonds) {
    // Find which pattern molecule and local comp each flat index belongs to
    int const flat_a = bond.comp_flat_a, flat_b = bond.comp_flat_b;
    int base = 0;
    int mol_idx_a = -1, local_a = -1, mol_idx_b = -1, local_b = -1;
    for (int mi = 0; mi < static_cast<int>(pat.molecules.size()); ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (flat_a >= base && flat_a < base + nc) {
        mol_idx_a = mi;
        local_a = flat_a - base;
      }
      if (flat_b >= base && flat_b < base + nc) {
        mol_idx_b = mi;
        local_b = flat_b - base;
      }
      base += nc;
    }

    if (mol_idx_a < 0 || mol_idx_b < 0 || local_a < 0 || local_b < 0)
      return false;

    int const actual_mol_a = mol_assignments[mol_idx_a];
    int const actual_mol_b = mol_assignments[mol_idx_b];
    if (actual_mol_a < 0 || actual_mol_b < 0)
      return false;

    if (mol_idx_a >= static_cast<int>(comp_maps.size()) ||
        mol_idx_b >= static_cast<int>(comp_maps.size()))
      return false;
    if (local_a >= static_cast<int>(comp_maps[mol_idx_a].size()) ||
        local_b >= static_cast<int>(comp_maps[mol_idx_b].size()))
      return false;

    int const actual_comp_local_a = comp_maps[mol_idx_a][local_a];
    int const actual_comp_local_b = comp_maps[mol_idx_b][local_b];

    int const actual_comp_id_a = pool.molecule(actual_mol_a).comp_ids[actual_comp_local_a];
    int const actual_comp_id_b = pool.molecule(actual_mol_b).comp_ids[actual_comp_local_b];

    if (pool.component(actual_comp_id_a).bond_partner != actual_comp_id_b)
      return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Multi-molecule pattern matching for observables
// ---------------------------------------------------------------------------

// Count the number of complete multi-molecule pattern embeddings that start
// from a given seed molecule (pattern molecule index 0).  The first version of
// count_multi_molecule_embeddings, below, kept as the oracle of
// kMultiMatchInvariant.
//
// Algorithm: for each embedding of the seed pattern molecule into the actual
// molecule, follow the pattern's bond constraints to discover which actual
// molecules must fill the remaining pattern molecule slots. Recursively
// verify that each discovered actual molecule matches its pattern molecule
// and that all bonds are satisfied.
//
// For "Molecules" type observables, this counts total embeddings.
// For "Species" type, the caller de-duplicates by complex.

template <class Pool>
int count_multi_molecule_embeddings_reference(const Pool& pool, int seed_mol_id, const Pattern& pat,
                                              const Model& model) {

  int n_pat_mols = static_cast<int>(pat.molecules.size());
  if (n_pat_mols == 0)
    return 0;
  if (n_pat_mols == 1) {
    // Single-molecule pattern: use the fast path
    return count_embeddings_single(pool, seed_mol_id, pat.molecules[0], model);
  }

  // Precompute: for each pattern bond, which pattern molecules and local
  // component indices are involved.
  struct BondInfo {
    int mol_a, local_a, mol_b, local_b;
  };
  std::vector<BondInfo> bond_infos;
  for (auto& bond : pat.bonds) {
    BondInfo bi{-1, -1, -1, -1};
    int base = 0;
    for (int mi = 0; mi < n_pat_mols; ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (bond.comp_flat_a >= base && bond.comp_flat_a < base + nc) {
        bi.mol_a = mi;
        bi.local_a = bond.comp_flat_a - base;
      }
      if (bond.comp_flat_b >= base && bond.comp_flat_b < base + nc) {
        bi.mol_b = mi;
        bi.local_b = bond.comp_flat_b - base;
      }
      base += nc;
    }
    bond_infos.push_back(bi);
  }

  // Build adjacency: for each pattern molecule, which bonds connect it
  // to which other pattern molecules.
  // adj[mi] = list of (bond_idx, other_pat_mol, my_local_comp, other_local_comp)
  struct AdjEntry {
    int bond_idx, other_mol, my_local, other_local;
  };
  std::vector<std::vector<AdjEntry>> adj(n_pat_mols);
  for (int bi_idx = 0; bi_idx < static_cast<int>(bond_infos.size()); ++bi_idx) {
    auto& bi = bond_infos[bi_idx];
    if (bi.mol_a >= 0 && bi.mol_b >= 0) {
      adj[bi.mol_a].push_back({bi_idx, bi.mol_b, bi.local_a, bi.local_b});
      adj[bi.mol_b].push_back({bi_idx, bi.mol_a, bi.local_b, bi.local_a});
    }
  }

  // Get all embeddings of the seed pattern molecule (index 0) into seed_mol_id
  std::vector<std::vector<int>> seed_embs;
  count_embeddings_single(pool, seed_mol_id, pat.molecules[0], model, &seed_embs);

  if (seed_embs.empty())
    return 0;

  int total_count = 0;

  // For each seed embedding, recursively enumerate all complete embeddings.
  //
  // The enumerator picks the next unassigned pattern molecule reachable from
  // an already-assigned one via a bond, walks that bond into the actual
  // partner molecule, and BRANCHES over all partner pattern-embeddings whose
  // bond endpoint matches the walked bond. Branching is required when a
  // partner molecule type has identical (symmetric) components only one of
  // which the pattern names: every such embedding is a distinct mapping that
  // contributes to a `Molecules` count. Once no bond-reachable pattern
  // molecules remain, control falls through to the disconnected-pattern
  // backtracker (preserving the original behavior for patterns like
  // `egfr().egfr()`). Bonds whose endpoints are both already assigned are
  // verified once at the leaves via `check_pattern_bonds`.
  for (auto& seed_comp_map : seed_embs) {
    std::vector<int> mol_assignments(n_pat_mols, -1);
    std::vector<std::vector<int>> comp_maps(n_pat_mols);
    mol_assignments[0] = seed_mol_id;
    comp_maps[0] = seed_comp_map;

    std::function<int()> enumerate_extensions = [&]() -> int {
      // Find an unassigned pattern molecule reachable from an assigned one
      // via a bond. Deterministic order: scan assigned pats in index order
      // and pick the first bond leading to an unassigned partner.
      int via_pat = -1;
      const AdjEntry* via_ae = nullptr;
      for (int p = 0; p < n_pat_mols; ++p) {
        if (mol_assignments[p] < 0)
          continue;
        for (auto& ae : adj[p]) {
          if (mol_assignments[ae.other_mol] < 0) {
            via_pat = p;
            via_ae = &ae;
            break;
          }
        }
        if (via_pat >= 0)
          break;
      }

      if (via_pat < 0) {
        // No bond-reachable extension. Either everything's assigned, or the
        // pattern has disconnected components.
        std::vector<int> unassigned;
        for (int mi = 0; mi < n_pat_mols; ++mi) {
          if (mol_assignments[mi] < 0)
            unassigned.push_back(mi);
        }

        if (unassigned.empty()) {
          if (!check_pattern_bonds(pool, pat, mol_assignments, comp_maps))
            return 0;
          if (!all_distinct_molecules(mol_assignments, 0, n_pat_mols))
            return 0;
          return 1;
        }

        // Disconnected components: enumerate over molecules in the seed's
        // complex (matches the original assign_unassigned behavior).
        int const cx = pool.complex_of(seed_mol_id);
        auto cx_members = pool.molecules_in_complex(cx);

        int sub = 0;
        std::function<void(int)> assign_unassigned = [&](int ui) {
          if (ui == static_cast<int>(unassigned.size())) {
            if (check_pattern_bonds(pool, pat, mol_assignments, comp_maps) &&
                all_distinct_molecules(mol_assignments, 0, n_pat_mols))
              ++sub;
            return;
          }
          int const pat_mi = unassigned[ui];
          auto& target_pm = pat.molecules[pat_mi];
          for (int const cand : cx_members) {
            if (!pool.molecule(cand).active)
              continue;
            if (pool.molecule(cand).type_index != target_pm.type_index)
              continue;
            bool already_used = false;
            for (int mi2 = 0; mi2 < n_pat_mols; ++mi2) {
              if (mi2 != pat_mi && mol_assignments[mi2] == cand) {
                already_used = true;
                break;
              }
            }
            if (already_used)
              continue;

            std::vector<std::vector<int>> cand_embs;
            count_embeddings_single(pool, cand, target_pm, model, &cand_embs);
            for (auto& emb : cand_embs) {
              mol_assignments[pat_mi] = cand;
              comp_maps[pat_mi] = emb;
              assign_unassigned(ui + 1);
            }
            mol_assignments[pat_mi] = -1;
            comp_maps[pat_mi].clear();
          }
        };
        assign_unassigned(0);
        return sub;
      }

      // Walk the bond from via_pat to find the actual partner molecule.
      int const via_actual = mol_assignments[via_pat];
      auto& via_cm = comp_maps[via_pat];
      if (via_ae->my_local >= static_cast<int>(via_cm.size()))
        return 0;
      int const my_actual_local = via_cm[via_ae->my_local];
      int const my_actual_comp_id = pool.molecule(via_actual).comp_ids[my_actual_local];
      int const partner_comp_id = pool.component(my_actual_comp_id).bond_partner;
      if (partner_comp_id < 0)
        return 0;
      int const partner_mol_id = pool.mol_of_comp(partner_comp_id);

      int const next_pat = via_ae->other_mol;
      auto& other_pm = pat.molecules[next_pat];
      auto& partner_mol = pool.molecule(partner_mol_id);
      if (partner_mol.type_index != other_pm.type_index)
        return 0;

      // Locate the partner-side component bonded to my_actual_comp_id.
      int partner_local = -1;
      for (int ci = 0; ci < static_cast<int>(partner_mol.comp_ids.size()); ++ci) {
        if (partner_mol.comp_ids[ci] == partner_comp_id) {
          partner_local = ci;
          break;
        }
      }

      std::vector<std::vector<int>> other_embs;
      count_embeddings_single(pool, partner_mol_id, other_pm, model, &other_embs);

      int sub = 0;
      for (auto& emb : other_embs) {
        if (via_ae->other_local >= static_cast<int>(emb.size()))
          continue;
        if (emb[via_ae->other_local] != partner_local)
          continue;
        // BUG FIX (vs. prior BFS): branch over EVERY embedding consistent
        // with the bond. The old code committed to the first match and
        // dropped sym-equivalent alternatives, under-counting `Molecules`
        // observables whose pattern reaches a sym-component partner via a
        // non-sym bond endpoint.
        mol_assignments[next_pat] = partner_mol_id;
        comp_maps[next_pat] = emb;
        sub += enumerate_extensions();
      }
      mol_assignments[next_pat] = -1;
      comp_maps[next_pat].clear();
      return sub;
    };

    total_count += enumerate_extensions();
  }

  return total_count;
}

// ---------------------------------------------------------------------------
// Multi-molecule matching (issue #131)
// ---------------------------------------------------------------------------

// What the matchers write while they walk a pattern.  They run many times an
// event, and building their lists afresh each time was most of the run time of
// a model with multi-molecule observables.  So a walk writes all it needs at
// the end of one buffer per thread, and takes it off again when it is done: a
// walk inside another, or one level of a walk inside the level before it,
// cannot write over what the outer one still reads.  The buffer can move when
// it grows, so whatever lies in it is named by its index.
struct MatchFrame {
  static std::vector<int>& buffer() {
    static thread_local std::vector<int> b;
    return b;
  }
  std::size_t const base = buffer().size();

  MatchFrame() = default;
  MatchFrame(const MatchFrame&) = delete;
  MatchFrame& operator=(const MatchFrame&) = delete;
  MatchFrame(MatchFrame&&) = delete;
  MatchFrame& operator=(MatchFrame&&) = delete;
  ~MatchFrame() {
    auto& b = buffer();
    b.erase(b.begin() + static_cast<std::ptrdiff_t>(base), b.end());
  }
};

// The embeddings count_embeddings_single lists for `pm` in `mol_id`, in its
// order, added to the end of `out`: pm.components.size() component indices
// each.  Returns how many.
template <class Pool>
int append_embeddings(const Pool& pool, int mol_id, const PatternMolecule& pm, const Model& model,
                      std::vector<int>& out) {
  if (kSingleMatchInvariant || pm.compiled.size() != pm.components.size()) {
    std::vector<std::vector<int>> embs;
    int const n = count_embeddings_single(pool, mol_id, pm, model, &embs);
    for (const auto& e : embs)
      out.insert(out.end(), e.begin(), e.end());
    return n;
  }
  // Written up to n_pat and read no further.  NOLINTNEXTLINE(*-member-init)
  std::uint64_t candidates[kMaxCompiledComponents];
  bool one_way = true;
  int const n_pat = find_candidates(pool, mol_id, pm, candidates, one_way);
  if (n_pat < 0)
    return 0;
  if (one_way) {
    for (int pi = 0; pi < n_pat; ++pi)
      out.push_back(lowest_bit(candidates[pi]));
    return 1;
  }
  int count = 0;
  int assignment[kMaxCompiledComponents]; // NOLINT(*-member-init): as `candidates`
  auto on_assignment = [&]() {
    out.insert(out.end(), assignment, assignment + n_pat);
    ++count;
  };
  for_each_assignment(candidates, n_pat, assignment, 0, 0, on_assignment);
  return count;
}

// Where a walk has put each pattern molecule and its components.  Valid only
// while the walk that made it runs.
struct Placement {
  const std::vector<int>* buf;
  std::size_t mols;  // buf[mols + p]: the molecule of pattern molecule p, or -1
  std::size_t sites; // buf[sites + p]: where in `buf` p's embedding starts

  int mol(int p) const { return (*buf)[mols + p]; }
  // The component of mol(p) that p's component `local` is on, by local index.
  int site(int p, int local) const { return (*buf)[(*buf)[sites + p] + local]; }
};

// Call on_complete(seed_emb, placement) for every complete embedding of
// pattern molecules [pat_start, pat_end) that places `seed_pat_idx` on
// `seed_mol_id`.  `seed_emb` indexes the seed's embeddings in
// count_embeddings_single order.  Unlike the BFS in
// count_multi_mol_fast_generic, which commits to
// the first partner embedding consistent with the bond it walked, this
// branches over all of them, so a partner with symmetric components offers
// every way it can fill the rest of the pattern.  An `on_complete` that
// returns bool ends the walk by returning true.  Returns the number of seed
// embeddings.
template <class Pool, class OnComplete>
int walk_slot_embeddings(const Pool& pool, int seed_mol_id, const Pattern& pat, const Model& model,
                         int pat_start, int pat_end, int seed_pat_idx, const PatternAdj& pa,
                         const OnComplete& on_complete) {
  MatchFrame const frame;
  std::vector<int>& buf = MatchFrame::buffer();
  int const n_seed = append_embeddings(pool, seed_mol_id, pat.molecules[seed_pat_idx], model, buf);
  if (n_seed == 0)
    return 0;

  auto const n_pat_mols = pat.molecules.size();
  std::size_t const mols = buf.size();
  std::size_t const sites = mols + n_pat_mols;
  buf.resize(sites + n_pat_mols, -1);
  Placement const at{&buf, mols, sites};
  int cur_seed = -1;
  bool stop = false;

  auto placed = [&](int mol_id) {
    for (int p = pat_start; p < pat_end; ++p)
      if (at.mol(p) == mol_id)
        return true;
    return false;
  };
  auto comp_of = [&](int p, int local) {
    return pool.molecule(at.mol(p)).comp_ids[at.site(p, local)];
  };
  // Each molecule is placed through one bond, so a ring's closing bond is
  // only checked here, once everything is placed.
  auto bonds_hold = [&]() {
    for (int p = pat_start; p < pat_end; ++p)
      for (const auto& ae : pa.adj[p])
        if (ae.other_mol > p && pool.component(comp_of(p, ae.my_local)).bond_partner !=
                                    comp_of(ae.other_mol, ae.other_local))
          return false;
    return true;
  };

  // Put pattern molecule q on `mol_id`, and go on from each of its embeddings
  // in turn, or only from those with component `local` on `on_site`.
  auto branch = [&](auto& extend, int q, int mol_id, int local, int on_site) {
    std::size_t const embs = buf.size();
    auto const width = pat.molecules[q].components.size();
    int const n = append_embeddings(pool, mol_id, pat.molecules[q], model, buf);
    buf[mols + q] = mol_id;
    for (int e = 0; e < n && !stop; ++e) {
      std::size_t const emb = embs + (static_cast<std::size_t>(e) * width);
      if (local >= 0 && buf[emb + local] != on_site)
        continue;
      buf[sites + q] = static_cast<int>(emb);
      extend(extend);
    }
    buf.resize(embs);
    buf[mols + q] = -1;
  };

  auto extend = [&](auto& self) -> void {
    // A pattern molecule bonded to a placed one is fixed by that bond; its
    // embeddings that put the bond on the right component are the branches.
    for (int p = pat_start; p < pat_end; ++p) {
      if (at.mol(p) < 0)
        continue;
      for (const auto& ae : pa.adj[p]) {
        int const q = ae.other_mol;
        if (at.mol(q) >= 0)
          continue;
        int const partner_comp = pool.component(comp_of(p, ae.my_local)).bond_partner;
        if (partner_comp < 0)
          return;
        int const partner = pool.mol_of_comp(partner_comp);
        if (pool.molecule(partner).type_index != pat.molecules[q].type_index || placed(partner))
          return;
        const auto& pcomps = pool.molecule(partner).comp_ids;
        int const partner_local = static_cast<int>(
            std::find(pcomps.begin(), pcomps.end(), partner_comp) - pcomps.begin());
        branch(self, q, partner, ae.other_local, partner_local);
        return;
      }
    }
    // Whatever is left has no bond path from the seed (a `.`-joined
    // molecule) and may be any molecule of the seed's complex.
    for (int q = pat_start; q < pat_end; ++q) {
      if (at.mol(q) >= 0)
        continue;
      for (int const cand : pool.molecules_in_complex(pool.complex_of(seed_mol_id))) {
        if (!pool.molecule(cand).active ||
            pool.molecule(cand).type_index != pat.molecules[q].type_index || placed(cand))
          continue;
        branch(self, q, cand, -1, -1);
        if (stop)
          return;
      }
      return;
    }
    if (!bonds_hold())
      return;
    if constexpr (std::is_void_v<decltype(on_complete(cur_seed, at))>)
      on_complete(cur_seed, at);
    else
      stop = on_complete(cur_seed, at);
  };

  buf[mols + seed_pat_idx] = seed_mol_id;
  auto const width = pat.molecules[seed_pat_idx].components.size();
  for (cur_seed = 0; cur_seed < n_seed && !stop; ++cur_seed) {
    buf[sites + seed_pat_idx] =
        static_cast<int>(frame.base + (static_cast<std::size_t>(cur_seed) * width));
    extend(extend);
  }
  return n_seed;
}

// The number of complete embeddings of a whole pattern that place its first
// molecule on `seed_mol_id`.  A Molecules observable counts these; for a
// Species one the caller adds them up by complex.
template <class Pool>
int count_multi_molecule_embeddings(const Pool& pool, int seed_mol_id, const Pattern& pat,
                                    const Model& model) {
  int const n_pat_mols = static_cast<int>(pat.molecules.size());
  if (n_pat_mols == 0)
    return 0;
  if (n_pat_mols == 1)
    return count_embeddings_single(pool, seed_mol_id, pat.molecules[0], model);

  int count = 0;
  auto walk = [&](const PatternAdj& pa) {
    walk_slot_embeddings(pool, seed_mol_id, pat, model, 0, n_pat_mols, 0, pa,
                         [&](int, const Placement&) { ++count; });
  };
  if (pat.bonded.adj.size() == pat.molecules.size())
    walk(pat.bonded);
  else // not one compile_patterns saw
    walk(build_pattern_adjacency(pat, 0, n_pat_mols));

  if constexpr (kMultiMatchInvariant) {
    int const ref = count_multi_molecule_embeddings_reference(pool, seed_mol_id, pat, model);
    if (count != ref) {
      std::fprintf(stderr, "[multi_match_invariant] molecule %d: %d embeddings, reference %d\n",
                   seed_mol_id, count, ref);
      std::abort();
    }
  }
  return count;
}

// Whether `pat` embeds anywhere in complex `cx`: BNG2's isomorphicToSubgraph
// of a pattern into a species graph, which is how it tests include/exclude
// constraints (RxnRule::find_embeddings, RxnRule::apply_rule).  The pattern
// is one embedding -- its bonds, its `.` and every molecule of it -- not a
// list of molecules any one of which may match.
// count_multi_molecule_embeddings places pattern molecule 0 on a seed and
// finds the rest from it, through the pattern's bonds and, for a molecule
// joined only by `.`, over the seed's complex, so it is tried from every
// molecule of the complex that molecule 0 could sit on.  `Pool` is an
// AgentPool, or the PostGraph of an event not yet fired.
template <class Pool>
bool pattern_in_complex(const Pool& pool, int cx, const Pattern& pat, const Model& model) {
  if (pat.molecules.empty())
    return true; // the empty graph embeds in every species
  int const t0 = pat.molecules[0].type_index;
  const auto& members = pool.molecules_in_complex(cx);
  return std::any_of(members.begin(), members.end(), [&](int m) {
    return pool.molecule(m).type_index == t0 &&
           count_multi_molecule_embeddings(pool, m, pat, model) > 0;
  });
}

// ---------------------------------------------------------------------------
// 2-mol-1-bond fully-constrained fast path (Candidate B).
//
// Specializes count_multi_mol_fast for the shape common to every cmm-using
// rule on the engaged multisite/homopoly workloads (16 multisite catalysis/
// reverse-binding rules + 1 homopoly reverse rule).  A FastMatchSlot is
// populated at model load for each
// eligible (rule, pattern-side) pair; at cmm entry, when enabled, we dispatch
// here and skip the generic BFS/embedding-enumeration body.
//
// Eligibility (all must hold):
//   - pat[pat_start..pat_end) has exactly 2 molecules and exactly 1 bond
//     within range, connecting them.
//   - Non-symmetric side: pattern components each target distinct mol-type
//     components (no shorthand aliasing like `E(s!1,s)`).  Any K pat comps
//     allowed.
//   - Symmetric side (type has repeated component names, e.g. P(s,s)):
//     pattern must have exactly one pat component (K=1) — the bond endpoint —
//     so the number of embeddings collapses to a simple enumeration over the
//     name-matching mol-type-local indices.
//   - No BoundTo labels other than the single pattern bond endpoint.
//
// Under those conditions the generic count_multi_mol_fast returns an integer
// equal to the number of valid (seed-emb, partner-emb) pairs whose bond
// endpoints line up, and the specialized path returns the same value.  The
// invariant gate (kFastMatchInvariant) runs both paths and aborts on mismatch
// during development.
struct FastMatchSlot {
  bool enabled = false;
  int seed_type = -1;
  int partner_type = -1;

  // Pattern molecule indices of the seed and its partner (P6: needed so the
  // select path can populate ReactionMatch.mol_ids at the correct slots).
  int seed_pat_idx = -1;
  int partner_pat_idx = -1;

  // Pattern component index of the bond endpoint, within each pat molecule.
  // For symmetric sides (K=1), these equal 0 trivially; for non-symmetric
  // K>1 they identify which pat comp is the bond-carrying one.
  int seed_bond_pi = -1;
  int partner_bond_pi = -1;

  // Bond-endpoint candidates: mol-type-local indices whose name matches the
  // bond-endpoint pat component.  Size 1 for non-symmetric sides, N for a
  // symmetric side (with K=1).
  std::vector<int> seed_bond_candidates;
  std::vector<int> partner_bond_candidates;

  // Bond-endpoint dynamic checks (applied per candidate at match time):
  int seed_bond_state_req = -1; // -1 = don't care
  int seed_bond_bond_req = 0;   // 0=don't care, 1=Free, 2=Bound
  int partner_bond_state_req = -1;
  int partner_bond_bond_req = 0;

  // Non-endpoint pat components on each side.  Only populated for
  // non-symmetric sides with K>1; each CompCheck targets a unique
  // mol-type-local index.
  struct CompCheck {
    int local_idx;
    int state_req;
    int bond_req;
  };
  std::vector<CompCheck> seed_non_bond_checks;
  std::vector<CompCheck> partner_non_bond_checks;

  // Per-pat-comp mol-type-local mapping, populated at load for ReactionMatch
  // construction (P6).  Size == K_seed / K_partner.  The bond-endpoint entry
  // (index seed_bond_pi / partner_bond_pi) is a sentinel -1 on symmetric
  // sides — resolved to the chosen candidate at select time.  All other
  // entries are resolved mol-type-local indices.
  std::vector<int> seed_pat_ci_locals;
  std::vector<int> partner_pat_ci_locals;
};

// Attempt to populate `out` with a fast-path descriptor for the sub-pattern
// pat[pat_start..pat_end) seeded at seed_pat_idx.  Returns true on success
// (also sets out.enabled=true); returns false and leaves out.enabled=false
// when the sub-pattern does not match the eligibility template.
bool build_fastmatch_slot(const Pattern& pat, int pat_start, int pat_end, int seed_pat_idx,
                          const PatternAdj& pa, const Model& model, FastMatchSlot& out,
                          std::string* reason_out = nullptr) {
  out = FastMatchSlot{};
  auto set_reason = [&](const std::string& r) {
    if (reason_out)
      *reason_out = r;
  };

  if (pat_end - pat_start != 2) {
    set_reason("not_2_mols");
    return false;
  }
  if (seed_pat_idx < pat_start || seed_pat_idx >= pat_end) {
    set_reason("seed_oob");
    return false;
  }
  if (seed_pat_idx >= static_cast<int>(pa.adj.size())) {
    set_reason("seed_adj_oob");
    return false;
  }
  if (pa.adj[seed_pat_idx].size() != 1) {
    set_reason("seed_deg_ne_1");
    return false;
  }

  auto& ae = pa.adj[seed_pat_idx][0];
  int const other_pat = ae.other_mol;
  if (other_pat < pat_start || other_pat >= pat_end) {
    set_reason("partner_oob");
    return false;
  }
  if (other_pat == seed_pat_idx) {
    set_reason("self_bond");
    return false;
  }
  if (pa.adj[other_pat].size() != 1) {
    set_reason("partner_deg_ne_1");
    return false;
  }

  const auto& pm_seed = pat.molecules[seed_pat_idx];
  const auto& pm_partner = pat.molecules[other_pat];
  if (pm_seed.type_index < 0 || pm_partner.type_index < 0) {
    set_reason("type_unresolved");
    return false;
  }
  if (pm_seed.type_index >= static_cast<int>(model.molecule_types.size())) {
    set_reason("seed_type_oob");
    return false;
  }
  if (pm_partner.type_index >= static_cast<int>(model.molecule_types.size())) {
    set_reason("partner_type_oob");
    return false;
  }

  const auto& mt_seed = model.molecule_types[pm_seed.type_index];
  const auto& mt_partner = model.molecule_types[pm_partner.type_index];
  const bool seed_sym = mt_seed.has_symmetric_components();
  const bool partner_sym = mt_partner.has_symmetric_components();

  // Build per-side eligibility + descriptor.  On a symmetric side, the
  // pattern must have exactly one component (K=1) — the bond endpoint — so
  // we enumerate name-matching mol-type-locals.  On a non-symmetric side,
  // any K is allowed; the bond endpoint's candidates set is a singleton.
  // Bound and BoundTo share the bond requirement code (2) but BoundTo
  // additionally constrains the partner identity via a later check, so
  // the cases are kept parallel for readability.
  // NOLINT(bugprone-branch-clone)
  auto bond_req_of = [](BondConstraint bc) -> int {
    switch (bc) {
    case BondConstraint::Free:
      return 1;
    // NOLINTNEXTLINE(bugprone-branch-clone)
    case BondConstraint::Bound:
      return 2;
    case BondConstraint::BoundTo:
      return 2;
    case BondConstraint::Wildcard:
      return 0;
    }
    return 0;
  };

  auto build_side = [&](const PatternMolecule& pm, const MoleculeType& mt, int bond_pi, bool sym,
                        const char* side_tag, std::vector<int>& out_bond_candidates,
                        int& out_bond_state_req, int& out_bond_bond_req,
                        std::vector<FastMatchSlot::CompCheck>& out_non_bond,
                        std::vector<int>& out_pat_ci_locals) -> bool {
    auto sym_label = [&](const char* s) -> std::string { return std::string(side_tag) + "_" + s; };
    int const n_type_comps = static_cast<int>(mt.components.size());
    out_bond_candidates.clear();
    out_bond_state_req = -1;
    out_bond_bond_req = 0;

    int const K = static_cast<int>(pm.components.size());
    if (sym && K != 1) {
      set_reason(sym_label("sym_K_gt_1"));
      return false;
    }
    if (bond_pi < 0 || bond_pi >= K) {
      set_reason(sym_label("bond_pi_oob"));
      return false;
    }

    // pat-ci → mol-type-local mapping used by the select path.  The bond
    // endpoint's slot is a sentinel (-1) here — filled in at select time
    // from the chosen seed/partner candidate.  Non-endpoint slots carry
    // resolved locals (for symmetric K=1 sides, there are no non-endpoints).
    out_pat_ci_locals.assign(K, -1);

    // Collect the bond-endpoint pat component's candidates and dynamic req.
    {
      const auto& pc = pm.components[bond_pi];
      if (pc.bond_constraint == BondConstraint::BoundTo) {
        // bond endpoint with BoundTo is canonical — ok.
      }
      out_bond_state_req = pc.required_state_index;
      out_bond_bond_req = bond_req_of(pc.bond_constraint);

      if (pc.comp_type_index >= 0 && pc.comp_type_index < n_type_comps && !sym) {
        out_bond_candidates.push_back(pc.comp_type_index);
      } else {
        // Enumerate every mol-type-local the pattern component can map to,
        // by count_embeddings_single's name test.
        for (int ci = 0; ci < n_type_comps; ++ci) {
          if (pattern_component_fits(mt, pc, ci))
            out_bond_candidates.push_back(ci);
        }
      }
      if (out_bond_candidates.empty()) {
        set_reason(sym_label("bond_cand_empty"));
        return false;
      }
      // On non-symmetric sides the bond endpoint must resolve uniquely.
      if (!sym && out_bond_candidates.size() != 1) {
        set_reason(sym_label("bond_cand_ambiguous"));
        return false;
      }
    }

    // Non-endpoint pat components: only on non-symmetric sides.  Each must
    // resolve to a unique mol-type-local distinct from the bond endpoint.
    if (!sym && K > 1) {
      std::vector<bool> used_local(n_type_comps, false);
      used_local[out_bond_candidates.front()] = true;

      for (int pi = 0; pi < K; ++pi) {
        if (pi == bond_pi)
          continue;
        const auto& pc = pm.components[pi];

        // BoundTo on a non-endpoint pat component would imply a chain of
        // bonds — not fast-path-eligible.
        if (pc.bond_constraint == BondConstraint::BoundTo) {
          set_reason(sym_label("nonbond_boundto"));
          return false;
        }

        // A component the type lacks fits nothing (pattern_component_fits).
        int const local = (pc.comp_type_index >= 0 && pc.comp_type_index < n_type_comps)
                              ? pc.comp_type_index
                              : -1;
        if (local < 0) {
          set_reason(sym_label("nonbond_name_unresolved"));
          return false;
        }
        if (used_local[local]) {
          set_reason(sym_label("nonbond_local_collision"));
          return false;
        }
        used_local[local] = true;

        out_non_bond.push_back({local, pc.required_state_index, bond_req_of(pc.bond_constraint)});
        out_pat_ci_locals[pi] = local;
      }
    }
    return true;
  };

  out.seed_type = pm_seed.type_index;
  out.partner_type = pm_partner.type_index;
  out.seed_pat_idx = seed_pat_idx;
  out.partner_pat_idx = other_pat;
  out.seed_bond_pi = ae.my_local;
  out.partner_bond_pi = ae.other_local;
  if (!build_side(pm_seed, mt_seed, ae.my_local, seed_sym, "seed", out.seed_bond_candidates,
                  out.seed_bond_state_req, out.seed_bond_bond_req, out.seed_non_bond_checks,
                  out.seed_pat_ci_locals))
    return false;
  if (!build_side(pm_partner, mt_partner, ae.other_local, partner_sym, "partner",
                  out.partner_bond_candidates, out.partner_bond_state_req,
                  out.partner_bond_bond_req, out.partner_non_bond_checks,
                  out.partner_pat_ci_locals))
    return false;

  out.enabled = true;
  return true;
}

// Specialized 2-mol-1-bond-fully-constrained counter.  Returns the number of
// pattern embeddings seeded at seed_mol_id — equal to the generic cmm
// function's return value.  Pre-condition: fm.enabled == true.
inline int count_2mol_1bond_fc(const AgentPool& pool, int seed_mol_id, const FastMatchSlot& fm,
                               CmmFcProfile* fc_prof) {
  // -- profile scaffolding (gated, see kCmmFcProfile) --
  using fc_clock = std::chrono::steady_clock;
  bool fc_sampled = false;
  int fc_phase = -1;
  fc_clock::time_point fc_t0{};
  auto fc_ns = [](fc_clock::time_point a, fc_clock::time_point b) -> uint64_t {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  if constexpr (kCmmFcProfile) {
    fc_prof->fc_calls++;
    fc_prof->fc_seed_bond_candidates_sum += static_cast<uint64_t>(fm.seed_bond_candidates.size());
    fc_prof->fc_partner_bond_candidates_sum +=
        static_cast<uint64_t>(fm.partner_bond_candidates.size());
    auto pnbc = static_cast<uint64_t>(fm.partner_non_bond_checks.size());
    fc_prof->fc_partner_non_bond_checks_sum += pnbc;
    fc_prof->fc_seed_non_bond_checks_sum += static_cast<uint64_t>(fm.seed_non_bond_checks.size());
    fc_prof->fc_seed_bond_candidates_max =
        std::max<uint64_t>(fm.seed_bond_candidates.size(), fc_prof->fc_seed_bond_candidates_max);
    fc_prof->fc_partner_bond_candidates_max = std::max<uint64_t>(
        fm.partner_bond_candidates.size(), fc_prof->fc_partner_bond_candidates_max);
    fc_prof->fc_partner_non_bond_checks_max =
        std::max(pnbc, fc_prof->fc_partner_non_bond_checks_max);
    int const pnbc_bucket = pnbc >= 6 ? 6 : static_cast<int>(pnbc);
    fc_prof->fc_partner_non_bond_checks_hist[pnbc_bucket]++;
    if ((fc_prof->fc_calls % kCmmFcProfileSampleEvery) == 0) {
      fc_sampled = true;
      fc_phase = static_cast<int>(fc_prof->sampled_calls % 5);
      fc_prof->sampled_calls++;
      fc_prof->phase_hits[fc_phase]++;
    }
  }
  auto phase_start = [&](int p) {
    if constexpr (kCmmFcProfile) {
      if (fc_sampled && fc_phase == p)
        fc_t0 = fc_clock::now();
    }
  };
  auto phase_stop = [&](int p) {
    if constexpr (kCmmFcProfile) {
      if (fc_sampled && fc_phase == p) {
        fc_prof->phase_ns[p] += fc_ns(fc_t0, fc_clock::now());
      }
    }
  };

  // ---- Phase 0: seed checks (type + non-bond).  Returns 0 on any reject. ----
  phase_start(0);

  const auto& seed = pool.molecule(seed_mol_id);
  if (!seed.active) {
    if constexpr (kCmmFcProfile)
      fc_prof->fc_inactive_seed++;
    phase_stop(0);
    return 0;
  }
  if (seed.type_index != fm.seed_type) {
    if constexpr (kCmmFcProfile)
      fc_prof->fc_seed_type_mismatches++;
    phase_stop(0);
    return 0;
  }
  int const n_seed = static_cast<int>(seed.comp_ids.size());

  // Non-endpoint checks on seed: each targets a unique mol-type-local (only
  // populated for non-symmetric sides with K>1).
  for (const auto& chk : fm.seed_non_bond_checks) {
    bool reject = false;
    if (chk.local_idx >= n_seed)
      reject = true;
    else {
      const auto& c = pool.component(seed.comp_ids[chk.local_idx]);
      // Three independent reject conditions (state mismatch / bond
      // present-but-required-absent / bond absent-but-required-present)
      // share the same `reject = true` body deliberately.
      // NOLINTBEGIN(bugprone-branch-clone)
      if (chk.state_req >= 0 && c.state_index != chk.state_req)
        reject = true;
      else if (chk.bond_req == 1 && c.bond_partner >= 0)
        reject = true;
      else if (chk.bond_req == 2 && c.bond_partner < 0)
        reject = true;
      // NOLINTEND(bugprone-branch-clone)
    }
    if (reject) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_seed_non_bond_rejects++;
      phase_stop(0);
      return 0;
    }
  }
  phase_stop(0);

  int total = 0;
  for (int const seed_ci : fm.seed_bond_candidates) {
    if constexpr (kCmmFcProfile)
      fc_prof->fc_candidate_iters++;

    // ---- Phase 1: partner trace (seed bond endpoint checks → partner type) ----
    phase_start(1);
    if (seed_ci >= n_seed) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_candidate_oob++;
      phase_stop(1);
      continue;
    }
    int const seed_bond_cid = seed.comp_ids[seed_ci];
    const auto& sc = pool.component(seed_bond_cid);
    if (fm.seed_bond_state_req >= 0 && sc.state_index != fm.seed_bond_state_req) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_candidate_state_rejects++;
      phase_stop(1);
      continue;
    }
    if (fm.seed_bond_bond_req == 1 && sc.bond_partner >= 0) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_candidate_bond_rejects++;
      phase_stop(1);
      continue;
    }
    if (fm.seed_bond_bond_req == 2 && sc.bond_partner < 0) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_candidate_bond_rejects++;
      phase_stop(1);
      continue;
    }
    // Bond tracing requires a partner regardless of pat bond_req.
    int const partner_cid = sc.bond_partner;
    if (partner_cid < 0) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_candidate_bond_rejects++;
      phase_stop(1);
      continue;
    }

    int const partner_mol_id = pool.mol_of_comp(partner_cid);
    if (partner_mol_id == seed_mol_id) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_candidate_self_bond++;
      phase_stop(1);
      continue;
    }
    const auto& partner = pool.molecule(partner_mol_id);
    if (!partner.active) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_partner_inactive++;
      phase_stop(1);
      continue;
    }
    if (partner.type_index != fm.partner_type) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_partner_type_mismatches++;
      phase_stop(1);
      continue;
    }
    phase_stop(1);

    // ---- Phase 2: partner local scan (find partner_cid's local idx) ----
    phase_start(2);
    int plocal = -1;
    int const n_partner = static_cast<int>(partner.comp_ids.size());
    for (int k = 0; k < n_partner; ++k) {
      if (partner.comp_ids[k] == partner_cid) {
        plocal = k;
        break;
      }
    }
    if (plocal < 0) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_plocal_not_found++;
      phase_stop(2);
      continue;
    }
    phase_stop(2);

    // ---- Phase 3: plocal_ok scan + partner bond-endpoint state check ----
    phase_start(3);
    bool plocal_ok = false;
    for (int const x : fm.partner_bond_candidates)
      if (x == plocal) {
        plocal_ok = true;
        break;
      }
    if (!plocal_ok) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_plocal_not_ok++;
      phase_stop(3);
      continue;
    }
    // Partner bond-endpoint dynamic state check.  (bond_req == 2 auto-ok
    // since partner_cid is on a bonded component.)
    if (fm.partner_bond_state_req >= 0 &&
        pool.component(partner_cid).state_index != fm.partner_bond_state_req) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_partner_state_rejects++;
      phase_stop(3);
      continue;
    }
    phase_stop(3);

    // ---- Phase 4: partner non-bond checks ----
    phase_start(4);
    bool ok = true;
    for (const auto& chk : fm.partner_non_bond_checks) {
      if (chk.local_idx >= n_partner) {
        ok = false;
        break;
      }
      if (chk.local_idx == plocal)
        continue; // bond endpoint already handled
      const auto& pc = pool.component(partner.comp_ids[chk.local_idx]);
      if (chk.state_req >= 0 && pc.state_index != chk.state_req) {
        ok = false;
        break;
      }
      if (chk.bond_req == 1 && pc.bond_partner >= 0) {
        ok = false;
        break;
      }
      if (chk.bond_req == 2 && pc.bond_partner < 0) {
        ok = false;
        break;
      }
    }
    phase_stop(4);
    if (!ok) {
      if constexpr (kCmmFcProfile)
        fc_prof->fc_partner_non_bond_rejects++;
      continue;
    }

    if constexpr (kCmmFcProfile)
      fc_prof->fc_total_matches++;
    ++total;
  }

  return total;
}

// Pattern signature for the obs-incr profiler's dedup audit.  Not a
// true canonical form — sufficient to flag obs that share substructure.
[[maybe_unused]] std::string pattern_signature(const Pattern& pat) {
  std::ostringstream os;
  for (size_t mi = 0; mi < pat.molecules.size(); ++mi) {
    if (mi)
      os << '.';
    auto& pm = pat.molecules[mi];
    os << pm.type_name << '(';
    for (size_t ci = 0; ci < pm.components.size(); ++ci) {
      if (ci)
        os << ',';
      auto& pc = pm.components[ci];
      os << pc.name << ':' << pc.required_state_index << ':' << static_cast<int>(pc.bond_constraint)
         << ':' << pc.bond_label;
    }
    os << ')';
  }
  os << '|';
  for (auto& b : pat.bonds)
    os << b.comp_flat_a << '-' << b.comp_flat_b << ';';
  return os.str();
}

// Species-observable incremental tracker.  Feature flag, not a profiler:
// extends the Molecules-only obs_mol_contrib path to Species observables
// via per-mol contribution + dirty-cx flush.
constexpr bool kSpeciesIncrObs = true;

// 2-mol-1-bond-fc obs-tracking specialization.  Feature flag, not a
// profiler: per-event obs recompute dispatches eligible patterns to
// count_2mol_1bond_fc instead of the generic BFS.
constexpr bool kObsFastMatch = true;

// ---------------------------------------------------------------------------
// Reaction instances of one reactant slot (issue #88).
//
// BioNetGen counts a rule's reactions by their REACTION CENTER: the
// components whose state or bond the rule changes and the molecules it
// deletes (RxnRule::find_reaction_center in BNG2's RxnRule.pm).  Two matches
// of a reactant pattern into one species that put the center on the same
// components and molecules are one reaction however they differ elsewhere —
// same reactants, same products, same transformation — and
// filter_identical_by_rxn_center keeps only one of them.  The symmetry factor
// BNG2 writes into the XML then covers just the automorphisms that move the
// center itself.
//
// RuleMonkey counts a slot per SEED molecule and sums over seeds.  That sum
// is BNG2's count only if no center image can be reached from two seeds,
// which holds when the seed is itself in the center: the image then names
// the seed.  So slot_seed puts the seed there — NFsim, too, heads each
// reactant at a molecule the rule transforms (ReactionClass's constructor,
// reactionClass.cpp) — and the complete embeddings from one seed are
// collapsed by their image.
// Seeding on the slot's first pattern molecule instead double counted
// whenever that molecule was untransformed context and two of them reached
// the same center: `L(r!1,r!2).R(l!1,s~0).R(l!2) -> ...` fired 2x on an R
// linked through two L, while the same graph written R first fired 1x.  And
// collapsing on the seed molecule's own center components alone was not
// the same collapse either: it merged matches whose center differs on
// another molecule, and it kept the first seed embedding of each group
// whether or not that one reached a whole match.
// ---------------------------------------------------------------------------
struct SlotCenter {
  // (pattern molecule, local component) of every component in the slot whose
  // state or bond the rule changes.
  std::vector<std::pair<int, int>> comps;
  // Pattern molecules in the slot the rule deletes.  A whole-species delete
  // is carried by the molecule fire_rule anchors it at.
  std::vector<int> mols;

  bool empty() const { return comps.empty() && mols.empty(); }
  bool has_mol(int mi) const {
    if (std::find(mols.begin(), mols.end(), mi) != mols.end())
      return true;
    return std::any_of(comps.begin(), comps.end(),
                       [mi](const std::pair<int, int>& c) { return c.first == mi; });
  }
};

// The reaction center of the slot spanning pattern molecules [start, end),
// read off the rule's operations.
SlotCenter slot_center(const Rule& rule, int start, int end) {
  SlotCenter c;
  const auto& pat = rule.reactant_pattern;
  auto add_flat = [&](int flat) {
    if (flat < 0)
      return;
    int base = 0;
    for (int mi = 0; mi < static_cast<int>(pat.molecules.size()); ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (flat < base + nc) {
        std::pair<int, int> const mc{mi, flat - base};
        if (mi >= start && mi < end &&
            std::find(c.comps.begin(), c.comps.end(), mc) == c.comps.end())
          c.comps.push_back(mc);
        return;
      }
      base += nc;
    }
  };
  for (const auto& op : rule.operations) {
    switch (op.type) {
    case OpType::StateChange:
      add_flat(op.comp_flat);
      break;
    case OpType::AddBond:
    case OpType::DeleteBond:
      add_flat(op.comp_flat_a);
      add_flat(op.comp_flat_b);
      break;
    case OpType::DeleteMolecule: {
      int const mi = op.delete_pattern_mol_idx;
      if (mi >= start && mi < end && std::find(c.mols.begin(), c.mols.end(), mi) == c.mols.end())
        c.mols.push_back(mi);
      break;
    }
    case OpType::AddMolecule:
      break; // product side only
    }
  }
  return c;
}

// The slot's counting seed: the pattern molecule its matches are enumerated
// from, and the one its per-molecule bookkeeping (mol_data, the samplers, a
// per-molecule local rate) is kept against.
//
//   * A slot carrying a per-molecule local-function tag seeds at the tagged
//     molecule, because the engine evaluates that factor at the seed.  When
//     the tag sits on context, the instances are then the (tagged molecule,
//     center image) pairs, each priced at its own tag — NFsim's reading as
//     well, since its mapping set carries the tag and checkForEquality
//     compares molecules.
//   * Otherwise the first pattern molecule in the center, for the reason
//     given above.  A slot that already lists one first keeps its seed.
//   * A slot with no center is pure context and is counted per complex
//     (issue #33); it keeps its first molecule.
int slot_seed(int start, int end, const SlotCenter& center, int tag_mol) {
  if (tag_mol >= start && tag_mol < end)
    return tag_mol;
  for (int mi = start; mi < end; ++mi)
    if (center.has_mol(mi))
      return mi;
  return start;
}

// Add to `out` where a complete embedding puts the slot's center: the actual
// component for each center component, then the actual molecule for each
// deleted one.
void append_center_image(const AgentPool& pool, const SlotCenter& center, const Placement& at,
                         std::vector<int>& out) {
  for (const auto& [mi, local] : center.comps)
    out.push_back(pool.molecule(at.mol(mi)).comp_ids[at.site(mi, local)]);
  for (int const mi : center.mols)
    out.push_back(at.mol(mi));
}

// `images` holds center images one after another, `width` ints each.  Is the
// last one new?  Returns its place among the different ones if so.  Otherwise
// takes it off again and returns the place of the one it repeats.
int settle_last_image(std::vector<int>& images, std::size_t width) {
  if (width == 0)
    return 0;
  auto const last = images.end() - static_cast<std::ptrdiff_t>(width);
  int place = 0;
  for (auto it = images.begin(); it != last; it += static_cast<std::ptrdiff_t>(width), ++place) {
    if (std::equal(last, images.end(), it)) {
      images.erase(last, images.end());
      return place;
    }
  }
  return place;
}

// Reaction instances of a multi-molecule slot seeded at `seed_mol_id`: the
// distinct center images over its complete embeddings.  `center` is not
// empty — a slot with no center is pure context, counted per complex.
int count_slot_instances(const AgentPool& pool, int seed_mol_id, const Pattern& pat,
                         const Model& model, int pat_start, int pat_end, int seed_pat_idx,
                         const PatternAdj& pa, const SlotCenter& center) {
  // Apart from the walk's own buffer, which has to end as the walk left it.
  static thread_local std::vector<int> images;
  images.clear();
  std::size_t const width = center.comps.size() + center.mols.size();
  walk_slot_embeddings(pool, seed_mol_id, pat, model, pat_start, pat_end, seed_pat_idx, pa,
                       [&](int, const Placement& at) {
                         append_center_image(pool, center, at, images);
                         settle_last_image(images, width);
                       });
  return width == 0 ? 0 : static_cast<int>(images.size() / width);
}

// The same instances as count_slot_instances, for the samplers, with every
// complete embedding kept: where it landed, the seed embedding it grew
// from, and the instance (center image) it belongs to.  The engine keeps two
// and fills them again for each draw.
struct SlotInstances {
  int n_seed_embs = 0;
  std::vector<int> seed_emb; // per complete embedding
  std::vector<int> instance; // per complete embedding
  std::vector<int> first;    // per instance, its first complete embedding
  // For the slot's pattern molecules in order, n_slot_mols molecules per
  // embedding, and all their components, n_slot_sites local indices.
  int pat_start = 0;
  std::size_t n_slot_mols = 0;
  std::size_t n_slot_sites = 0;
  std::vector<int> mols;
  std::vector<int> sites;
  std::vector<int> images; // per instance, its center image

  int size() const { return static_cast<int>(first.size()); }
  int n_embs() const { return static_cast<int>(instance.size()); }
  // The molecule embedding `e` puts pattern molecule `p` on.
  int mol(int e, int p) const {
    return mols[(static_cast<std::size_t>(e) * n_slot_mols) +
                static_cast<std::size_t>(p - pat_start)];
  }

  void clear() {
    n_seed_embs = 0;
    seed_emb.clear();
    instance.clear();
    first.clear();
    mols.clear();
    sites.clear();
    images.clear();
  }

  // Is a uniform draw over the seed embeddings that reach a whole match a
  // uniform draw over the instances?  Yes when no seed embedding reaches
  // two whole matches and every instance is reached through equally many
  // seed embeddings — the case the pre-#88 samplers drew exactly, which
  // keeps its draw sequence (an L(r!1,r!+,r!+).R(l!1) unbinding on a fully
  // bound trivalent L: six seed embeddings, two per instance).
  bool seed_draw_is_uniform() const {
    std::vector<int> reach(first.size(), 0);
    for (std::size_t e = 0; e < instance.size(); ++e) {
      if (e > 0 && seed_emb[e] == seed_emb[e - 1])
        return false;
      ++reach[instance[e]];
    }
    return std::all_of(reach.begin(), reach.end(), [&](int r) { return r == reach.front(); });
  }
};

// `first_only` stops at the first complete embedding, for a pure-context
// slot whose draw only needs some match to lay down (issue #216).
void collect_slot_instances(SlotInstances& out, const AgentPool& pool, int seed_mol_id,
                            const Pattern& pat, const Model& model, int pat_start, int pat_end,
                            int seed_pat_idx, const PatternAdj& pa, const SlotCenter& center,
                            bool first_only = false) {
  out.clear();
  out.pat_start = pat_start;
  out.n_slot_mols = static_cast<std::size_t>(pat_end - pat_start);
  out.n_slot_sites = 0;
  for (int p = pat_start; p < pat_end; ++p)
    out.n_slot_sites += pat.molecules[p].components.size();
  std::size_t const width = center.comps.size() + center.mols.size();
  out.n_seed_embs = walk_slot_embeddings(pool, seed_mol_id, pat, model, pat_start, pat_end,
                                         seed_pat_idx, pa, [&](int se, const Placement& at) {
                                           append_center_image(pool, center, at, out.images);
                                           int const inst = settle_last_image(out.images, width);
                                           if (inst == out.size())
                                             out.first.push_back(out.n_embs());
                                           for (int p = pat_start; p < pat_end; ++p) {
                                             out.mols.push_back(at.mol(p));
                                             int const n_comps = static_cast<int>(
                                                 pat.molecules[p].components.size());
                                             for (int local = 0; local < n_comps; ++local)
                                               out.sites.push_back(at.site(p, local));
                                           }
                                           out.seed_emb.push_back(se);
                                           out.instance.push_back(inst);
                                           return first_only;
                                         });
}

// A pure-context slot whose own bonds do not join its molecules
// (`E(s~1).E(s~0)`), or join them through a choice of sites (issue #236;
// RuleState::ctx_walk_a covers both), counted at `seed_mol_id` the way
// its sampler draws it: over walk_slot_embeddings' complete embeddings, which
// place the `.`-joined pieces anywhere in the seed's complex and check only
// this slot's bonds (issue #216).  A slot counted per complex is read only as
// "matches or not", so `any` stops at the first embedding and returns 0 or 1.
int count_ctx_walk(const AgentPool& pool, int seed_mol_id, const Pattern& pat, const Model& model,
                   int pat_start, int pat_end, int seed_pat_idx, const PatternAdj& pa, bool any) {
  int n = 0;
  walk_slot_embeddings(pool, seed_mol_id, pat, model, pat_start, pat_end, seed_pat_idx, pa,
                       [&](int, const Placement&) {
                         ++n;
                         return any;
                       });
  return n;
}

// Does the 2-mol-1-bond fast path's count equal the slot's instance count?
// It counts one per seed bond candidate whose partner matches, which is one
// per complete embedding.  Those are distinct instances when the seed type
// is not symmetric (one candidate at most) or the bond endpoint is itself in
// the center; and a pure-context slot wants every embedding anyway.  What
// is left — a symmetric seed in the center only as a deleted or tagged
// molecule — can reach one instance through two candidates, and takes the
// unspecialized path.
bool fastmatch_counts_instances(const FastMatchSlot& fm, const SlotCenter& center,
                                const Model& model) {
  if (center.empty() || !model.molecule_types[fm.seed_type].has_symmetric_components())
    return true;
  std::pair<int, int> const endpoint{fm.seed_pat_idx, fm.seed_bond_pi};
  return std::find(center.comps.begin(), center.comps.end(), endpoint) != center.comps.end();
}

// A rule slot's count at one seed molecule, using pre-computed adjacency.
// When `fm` is non-null and fm->enabled is true, dispatches to the
// 2-mol-1-bond-fully-constrained specialized matcher.  Otherwise a slot with
// a reaction center counts its reaction instances (count_slot_instances),
// and a pure-context slot — `center` null or empty — keeps the generic BFS
// below, which only has to say whether, and how often, the context matches.
// The BFS commits to the first site each bond can use, so a pure-context slot
// where that is a choice is counted with count_ctx_walk instead (issue #236).
// So is one its bonds do not join (issue #216), in a two-slot rule, and the
// n-ary path refuses such a slot, so
// the BFS's disjoint branch counts only for an n-ary rule that
// --ignore-unsupported keeps.
int count_multi_mol_fast(const AgentPool& pool, int seed_mol_id, const Pattern& pat,
                         const Model& model, int pat_start, int pat_end, int seed_pat_idx,
                         const PatternAdj& pa, CountMultiProfile* cm_prof, CmmFcProfile* fc_prof,
                         const FastMatchSlot* fm = nullptr, const SlotCenter* center = nullptr);

// Generic body extracted so the dispatcher can call it for the invariant-gate
// comparison without recursing through the dispatch.
//
// `cm_prof` is the per-Engine CountMultiProfile destination — must be
// non-null; the call sites pass `&Engine::Impl::cm_profile`.  Always
// passed even when `kCountMultiProfile` is `false`, because the gate is
// `if constexpr` and the increment sites compile to nothing in default
// builds, so the parameter has no runtime cost there.
//
// Counts every complete embedding, collapsing nothing: only pure-context
// slots reach it, and they are counted per complex (issue #33).  It used to
// collapse a transformed slot's seed embeddings on the seed's own reacting
// components; count_slot_instances replaced that (issue #88).
int count_multi_mol_fast_generic(const AgentPool& pool, int seed_mol_id, const Pattern& pat,
                                 const Model& model, int pat_start, int pat_end, int seed_pat_idx,
                                 const PatternAdj& pa, CountMultiProfile* cm_prof) {

  // -- profiling scaffolding (gated) --
  using cm_clock = std::chrono::steady_clock;
  bool cm_sampled = false;
  cm_clock::time_point cm_t_total_start, cm_t_section;
  auto cm_dns = [](cm_clock::time_point a, cm_clock::time_point b) -> uint64_t {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  auto cm_bucket = [](uint64_t v) -> int {
    if (v <= 1)
      return 0;
    if (v == 2)
      return 1;
    if (v <= 4)
      return 2;
    if (v <= 8)
      return 3;
    if (v <= 16)
      return 4;
    if (v <= 32)
      return 5;
    return 6;
  };
  if constexpr (kCountMultiProfile) {
    cm_prof->generic_calls++;
    cm_sampled = (cm_prof->generic_calls % kCountMultiProfileSampleEvery) == 0;
    if (cm_sampled) {
      cm_prof->sampled_calls++;
      cm_t_total_start = cm_clock::now();
      cm_t_section = cm_t_total_start;
    }
  }

  if (pat_end - pat_start <= 1) {
    if constexpr (kCountMultiProfile) {
      cm_prof->singleton_pattern_calls++;
      if (cm_sampled) {
        auto now = cm_clock::now();
        cm_prof->total_ns += cm_dns(cm_t_total_start, now);
      }
    }
    return count_embeddings_single(pool, seed_mol_id, pat.molecules[seed_pat_idx], model);
  }

  if constexpr (kCountMultiProfile) {
    int const npm = pat_end - pat_start;
    cm_prof->n_pat_mols_sum += static_cast<uint64_t>(npm);
    cm_prof->n_pat_mols_hist[cm_bucket(static_cast<uint64_t>(npm))]++;
  }

  std::vector<std::vector<int>> seed_embs;
  count_embeddings_single(pool, seed_mol_id, pat.molecules[seed_pat_idx], model, &seed_embs);
  if constexpr (kCountMultiProfile) {
    if (cm_sampled) {
      auto now = cm_clock::now();
      cm_prof->seed_emb_ns += cm_dns(cm_t_section, now);
      cm_t_section = now;
    }
    auto nse = static_cast<uint64_t>(seed_embs.size());
    cm_prof->seed_emb_sum += nse;
    cm_prof->seed_emb_max = std::max(nse, cm_prof->seed_emb_max);
    cm_prof->seed_emb_hist[cm_bucket(nse)]++;
  }
  if (seed_embs.empty()) {
    if constexpr (kCountMultiProfile) {
      cm_prof->zero_seed_calls++;
      if (cm_sampled) {
        auto now = cm_clock::now();
        cm_prof->total_ns += cm_dns(cm_t_total_start, now);
      }
    }
    return 0;
  }

  int const n_pat_mols = static_cast<int>(pat.molecules.size());
  int total_count = 0;
  uint64_t bfs_visited_this_call = 0;
  bool entered_disjoint = false;

  for (auto& seed_comp_map : seed_embs) {
    std::vector<int> mol_assignments(n_pat_mols, -1);
    std::vector<std::vector<int>> comp_maps(n_pat_mols);
    mol_assignments[seed_pat_idx] = seed_mol_id;
    comp_maps[seed_pat_idx] = seed_comp_map;

    std::queue<int> bfs_queue;
    bfs_queue.push(seed_pat_idx);
    bool valid = true;

    while (!bfs_queue.empty() && valid) {
      int const cur_pat = bfs_queue.front();
      bfs_queue.pop();
      if constexpr (kCountMultiProfile)
        bfs_visited_this_call++;
      int const cur_actual = mol_assignments[cur_pat];
      auto& cur_comp_map = comp_maps[cur_pat];

      for (auto& ae : pa.adj[cur_pat]) {
        int const other_pat = ae.other_mol;

        // Follow the bond from the current molecule
        if (ae.my_local >= static_cast<int>(cur_comp_map.size())) {
          valid = false;
          break;
        }
        int const my_actual_comp_id = pool.molecule(cur_actual).comp_ids[cur_comp_map[ae.my_local]];
        int const partner_comp_id = pool.component(my_actual_comp_id).bond_partner;
        if (partner_comp_id < 0) {
          valid = false;
          break;
        }
        int const partner_mol_id = pool.mol_of_comp(partner_comp_id);

        if (mol_assignments[other_pat] >= 0) {
          // Already assigned — validate molecule and component consistency
          if (mol_assignments[other_pat] != partner_mol_id) {
            valid = false;
            break;
          }
          auto& other_comp_map = comp_maps[other_pat];
          if (ae.other_local >= static_cast<int>(other_comp_map.size())) {
            valid = false;
            break;
          }
          int const expected_local = other_comp_map[ae.other_local];
          int const expected_comp_id = pool.molecule(partner_mol_id).comp_ids[expected_local];
          if (expected_comp_id != partner_comp_id) {
            valid = false;
            break;
          }
          continue;
        }

        auto& other_pm = pat.molecules[other_pat];
        if (pool.molecule(partner_mol_id).type_index != other_pm.type_index) {
          valid = false;
          break;
        }

        std::vector<std::vector<int>> other_embs;
        count_embeddings_single(pool, partner_mol_id, other_pm, model, &other_embs);

        int partner_local = -1;
        for (int ci = 0; ci < static_cast<int>(pool.molecule(partner_mol_id).comp_ids.size());
             ++ci) {
          if (pool.molecule(partner_mol_id).comp_ids[ci] == partner_comp_id) {
            partner_local = ci;
            break;
          }
        }

        bool found = false;
        for (auto& emb : other_embs) {
          if (ae.other_local < static_cast<int>(emb.size()) &&
              emb[ae.other_local] == partner_local) {
            mol_assignments[other_pat] = partner_mol_id;
            comp_maps[other_pat] = emb;
            bfs_queue.push(other_pat);
            found = true;
            break;
          }
        }
        if (!found) {
          valid = false;
          break;
        }
      }
    }

    // bfs_ns span closes at end of BFS (before the disjoint path).  The
    // disjoint path has its own span.  Both are inside the seed_embs for-loop
    // so their sums over iterations read as "total BFS / total disjoint" for
    // this call.
    if constexpr (kCountMultiProfile) {
      if (cm_sampled) {
        auto now = cm_clock::now();
        cm_prof->bfs_ns += cm_dns(cm_t_section, now);
        cm_t_section = now;
      }
    }

    // Handle unassigned (disjoint) pattern molecules not reachable via bonds.
    if (valid) {
      std::vector<int> unassigned;
      for (int mi = pat_start; mi < pat_end; ++mi) {
        if (mol_assignments[mi] < 0)
          unassigned.push_back(mi);
      }

      if (!unassigned.empty()) {
        if constexpr (kCountMultiProfile)
          entered_disjoint = true;
        int const cx = pool.complex_of(seed_mol_id);
        auto cx_members = pool.molecules_in_complex(cx);

        std::function<void(int)> assign_unassigned = [&](int ui) {
          if (ui == static_cast<int>(unassigned.size())) {
            if (all_distinct_molecules(mol_assignments, pat_start, pat_end) &&
                check_pattern_bonds(pool, pat, mol_assignments, comp_maps))
              ++total_count;
            return;
          }
          int const pat_mi = unassigned[ui];
          auto& target_pm = pat.molecules[pat_mi];
          for (int const cand : cx_members) {
            if (!pool.molecule(cand).active)
              continue;
            if (pool.molecule(cand).type_index != target_pm.type_index)
              continue;
            bool already_used = false;
            for (int mi2 = pat_start; mi2 < pat_end; ++mi2) {
              if (mi2 != pat_mi && mol_assignments[mi2] == cand) {
                already_used = true;
                break;
              }
            }
            if (already_used)
              continue;

            std::vector<std::vector<int>> cand_embs;
            count_embeddings_single(pool, cand, target_pm, model, &cand_embs);
            for (auto& emb : cand_embs) {
              mol_assignments[pat_mi] = cand;
              comp_maps[pat_mi] = emb;
              assign_unassigned(ui + 1);
            }
            mol_assignments[pat_mi] = -1;
            comp_maps[pat_mi].clear();
          }
        };
        assign_unassigned(0);
        if constexpr (kCountMultiProfile) {
          if (cm_sampled) {
            auto now = cm_clock::now();
            cm_prof->disjoint_ns += cm_dns(cm_t_section, now);
            cm_t_section = now;
          }
        }
        continue;
      }
    }

    if (valid && all_distinct_molecules(mol_assignments, pat_start, pat_end))
      ++total_count;
  }
  if constexpr (kCountMultiProfile) {
    cm_prof->bfs_visited_sum += bfs_visited_this_call;
    cm_prof->bfs_visited_max = std::max(bfs_visited_this_call, cm_prof->bfs_visited_max);
    cm_prof->bfs_visited_hist[cm_bucket(bfs_visited_this_call)]++;
    if (entered_disjoint)
      cm_prof->disjoint_calls++;
    if (cm_sampled) {
      auto now = cm_clock::now();
      cm_prof->total_ns += cm_dns(cm_t_total_start, now);
    }
  }
  return total_count;
}

// Dispatcher: if a FastMatchSlot is enabled for this (rule, pattern-side),
// run the specialized 2-mol-1-bond-fc path; otherwise fall through to the
// reaction-instance count, or for a pure-context slot to the generic BFS.
// When kFastMatchInvariant is true, the specialization and the path it
// stands in for both run and are compared — any mismatch aborts with
// diagnostics so we catch specialization bugs before they silently corrupt
// propensities.
int count_multi_mol_fast(const AgentPool& pool, int seed_mol_id, const Pattern& pat,
                         const Model& model, int pat_start, int pat_end, int seed_pat_idx,
                         const PatternAdj& pa, CountMultiProfile* cm_prof, CmmFcProfile* fc_prof,
                         const FastMatchSlot* fm, const SlotCenter* center) {
  if constexpr (kCountMultiProfile)
    cm_prof->calls++;
  auto unspecialized = [&]() {
    if (center && !center->empty())
      return count_slot_instances(pool, seed_mol_id, pat, model, pat_start, pat_end, seed_pat_idx,
                                  pa, *center);
    return count_multi_mol_fast_generic(pool, seed_mol_id, pat, model, pat_start, pat_end,
                                        seed_pat_idx, pa, cm_prof);
  };
  if (fm && fm->enabled) {
    if constexpr (kCountMultiProfile)
      cm_prof->fm_hits++;
    int const specialized = count_2mol_1bond_fc(pool, seed_mol_id, *fm, fc_prof);
    if (kFastMatchInvariant) {
      int const generic = unspecialized();
      if (generic != specialized) {
        std::fprintf(stderr,
                     "[FastMatch mismatch] seed_mol=%d seed_type=%d partner_type=%d "
                     "generic=%d specialized=%d pat_start=%d pat_end=%d seed_pat=%d\n",
                     seed_mol_id, fm->seed_type, fm->partner_type, generic, specialized, pat_start,
                     pat_end, seed_pat_idx);
        std::abort();
      }
    }
    return specialized;
  }
  return unspecialized();
}

// Compute the diameter (max shortest-path distance between any two molecules)
// of a pattern's molecule bond graph.  Used to bound the BFS expansion depth
// in fire_rule().
int pattern_diameter(const Pattern& pat) {
  int const n = static_cast<int>(pat.molecules.size());
  if (n <= 1)
    return 0;

  // Build adjacency list from pattern bonds
  std::vector<std::vector<int>> adj(n);
  for (auto& bond : pat.bonds) {
    int mol_a = -1, mol_b = -1;
    int base = 0;
    for (int mi = 0; mi < n; ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (bond.comp_flat_a >= base && bond.comp_flat_a < base + nc)
        mol_a = mi;
      if (bond.comp_flat_b >= base && bond.comp_flat_b < base + nc)
        mol_b = mi;
      base += nc;
    }
    if (mol_a >= 0 && mol_b >= 0 && mol_a != mol_b) {
      adj[mol_a].push_back(mol_b);
      adj[mol_b].push_back(mol_a);
    }
  }

  // All-pairs BFS to find diameter
  int diameter = 0;
  for (int start = 0; start < n; ++start) {
    std::vector<int> dist(n, -1);
    dist[start] = 0;
    std::queue<int> q;
    q.push(start);
    while (!q.empty()) {
      int const cur = q.front();
      q.pop();
      for (int const nb : adj[cur]) {
        if (dist[nb] < 0) {
          dist[nb] = dist[cur] + 1;
          diameter = std::max(dist[nb], diameter);
          q.push(nb);
        }
      }
    }
  }
  return diameter;
}

// ===========================================================================
// Fenwick tree (Binary Indexed Tree) for O(log N) weighted sampling
// ===========================================================================

constexpr int FENWICK_THRESHOLD = 300;

struct FenwickTree {
  std::vector<double> tree; // 1-indexed
  int n = 0;

  FenwickTree() = default;

  void init(int size) {
    n = size;
    tree.assign(size + 1, 0.0);
  }

  void clear() {
    n = 0;
    tree.clear();
  }

  // Ensure capacity for index i (0-based)
  void ensure(int i) {
    if (i >= n) {
      int const new_n = std::max(i + 1, n * 2);
      tree.resize(new_n + 1, 0.0);
      n = new_n;
    }
  }

  void update(int i, double delta) {
    for (++i; i <= n; i += i & (-i))
      tree[i] += delta;
  }

  // Sum of all weights (full prefix sum at index n).
  double sum() const {
    double s = 0;
    for (int i = n; i > 0; i -= i & (-i))
      s += tree[i];
    return s;
  }

  // Largest power of 2 <= x.  Requires x > 0.  Portable bit_floor
  // (std::bit_floor is C++20 and we target C++17).
  static int highest_pow2(int x) {
#if defined(__GNUC__) || defined(__clang__)
    return 1 << (31 - __builtin_clz(static_cast<unsigned int>(x)));
#elif defined(_MSC_VER)
    unsigned long idx;
    _BitScanReverse(&idx, static_cast<unsigned long>(x));
    return 1 << idx;
#else
    int pw = 1;
    while ((pw << 1) > 0 && (pw << 1) <= x)
      pw <<= 1;
    return pw;
#endif
  }

  // Find smallest 0-based index where prefix sum > target.
  // Uses O(log N) bit-descent.
  int find(double target) const {
    if (n == 0)
      return 0;
    int pos = 0;
    for (int pw = highest_pow2(n); pw > 0; pw >>= 1) {
      if (pos + pw <= n && tree[pos + pw] <= target) {
        pos += pw;
        target -= tree[pos];
      }
    }
    return pos; // 0-indexed mol_id
  }
};

// ===========================================================================
// Rate computation structures
// ===========================================================================

// The per-(rule, molecule) fields EVERY rule's table carries, kept apart
// from the ones only some rule shapes ever touch (PerMolRuleAux below).
// The split is what a rule's table costs: a full rescan sizes the table by
// the molecule arena, so the row width is paid once per molecule in the
// pool per rule, in zeroing at every session build and in residency for
// the whole run.  A unimolecular, non-local rule with no pure-context slot
// reads two of the eleven fields, and used to be charged for all of them —
// 80 bytes a row against 12 (issue #71), and 8 since issue #134.
struct PerMolRuleData {
  int count_a = 0; // embeddings of reactant pattern A seed molecule
  int count_b = 0; // embeddings of reactant pattern B seed molecule
};

// The per-(rule, molecule) fields a rule carries only if its shape uses
// them, in a table parallel to `RuleState::mol_data` that is left empty
// otherwise (`RuleState::needs_mol_aux`).  Three groups, and the shape
// predicate is the union of what writes each:
//   - the shared-component split, written only where the rule has two
//     reactant slots;
//   - the four local-rate fields, written only under a local rate law
//     (including the FunctionProduct B side);
//   - the pure-context complex ids, written only for a slot counted per
//     complex.
// A rule that needs any of them allocates all of them: the groups are
// small next to the count fields, and the shapes that want one commonly
// want another.
struct PerMolRuleAux {
  double a_only = 0;             // binding sites matching only A
  double b_only = 0;             // binding sites matching only B
  double ab_both = 0;            // binding sites matching both A and B
  double local_rate = 0.0;       // per-molecule rate (for local function rules)
  double local_propensity = 0.0; // count_a * local_rate
  // FunctionProduct (DOR2) B-side factor.  For a molecule matching reactant
  // pattern B, local_rate_b = f2(mol) and local_propensity_b = count_b * f2.
  // Unused (left 0) for ordinary local-rate and non-local rules.
  double local_rate_b = 0.0;
  double local_propensity_b = 0.0;
  // Complex this molecule is currently counted in by the pure-context tally
  // of reactant slot A / B (issue #33), or -1 when it is not in that tally at
  // all.  This is the tally's own record, deliberately NOT re-derived from
  // `pool.complex_of(mid)`: a molecule can change complex without this rule
  // ever recomputing its count, and the removal has to be applied to the
  // complex the hit was actually credited to.  Unused (left -1) for slots the
  // rule transforms.
  int percx_cx_a = -1;
  int percx_cx_b = -1;
};

// ---------------------------------------------------------------------------
// N-ary reactant support (issues #24, #26)
//
// The two-slot machinery above (a_*/b_* fields, compute_shared_components,
// the bimolecular sampler) is the hot path and stays exactly as it was.  A
// rule with three or more reactant patterns takes this separate, general
// path instead.
//
// Slots.  Slot i is reactant pattern i, spanning the pattern molecules
// `[reactant_pattern_starts[i], reactant_pattern_starts[i+1])`.  A slot may
// be a single molecule (`A(s)`) or a `.`-joined complex
// (`A(s,d!1).D(d!1)`), exactly as a bimolecular slot may (issue #26); the
// slot's *seed* is its first pattern molecule and `c_i(m)` below counts the
// embeddings of the whole sub-pattern whose seed lands on molecule `m`.
//
// Propensity.  With `n` reactant patterns and per-molecule embedding counts
// `c_i(m)` for slot i, mass action over *distinct* seed molecules is
//
//     D = Σ_{(m_0..m_{n-1}) all distinct} Π_i c_i(m_i)
//
// which expands over the partition lattice of {0..n-1} as
//
//     D = Σ_P μ(P) · Π_{B ∈ P} T_B ,   T_B = Σ_m Π_{i ∈ B} c_i(m)
//     μ(P) = Π_{B ∈ P} (−1)^(|B|−1) · (|B|−1)!
//
// For n = 2 this is the familiar `T_0·T_1 − T_{01}`; for n = 3 it is
// `T_0T_1T_2 − T_01T_2 − T_02T_1 − T_12T_0 + 2·T_012`.  With all slots
// identical and one embedding per molecule it collapses to the falling
// factorial N(N−1)…(N−n+1), so `k·symmetry_factor·D` reproduces the
// textbook k·N(N−1)(N−2)/6 for a trimolecular rule (BNG2 emits
// symmetry_factor = 1/n! for n identical patterns).
//
// The `T_B` are maintained incrementally over all 2^n − 1 non-empty
// subsets, so a per-molecule count change costs 2^n multiply-adds rather
// than a rescan.  `kMaxNarySlots` caps n so both that and the Bell(n)
// partition sum stay small (Bell(6) = 203).
//
// Sampling.  Each slot is drawn independently ∝ c_i(·) and the tuple is
// rejected unless all n *seed* molecules are distinct — which yields exactly
// the distribution ∝ Π c_i(m_i) conditioned on seed distinctness, the same
// measure `D` integrates.  So no null event is spent on drawing one molecule
// as two seeds.
//
// The `+` (issues #26, #139).  Distinct seeds are not enough: BNGL takes the
// reactants from different complexes, and `D` also counts the tuples in which
// two seeds share one.  (Those include every tuple that would consume one
// molecule twice, through a molecule pulled into one slot that another slot
// matches too: a slot's molecules are all in its seed's complex.)  So `D` is
// an upper bound on the true count `D_cx`, the same sum restricted to seeds
// in n different complexes.  The sampler rejects any other draw as a null
// event, which realizes
//
//     D · k · sf · (D_cx / D)  =  D_cx · k · sf
//
// exactly — the standard inflated-propensity/null-event trick the
// bimolecular sampler already uses for same-molecule and same-complex
// draws.  The cost is wasted SSA cycles in proportion to how often two seeds
// share a complex: rare in a population of small complexes, and most draws
// when the matches sit in a few large ones.
// ---------------------------------------------------------------------------

constexpr int kMaxNarySlots = 6;

// One partition of the slot index set, pre-expanded at rule setup.
struct NaryPartition {
  double mu = 1.0;              // Möbius coefficient Π (−1)^(|B|−1)(|B|−1)!
  std::vector<uint32_t> blocks; // block membership bitmasks
};

// Per-complex tally for one pure-context reactant slot (issue #33), or for a
// slot whose whole species the rule deletes, which BNG2 counts the same way.
//
// BioNetGen gives a reactant pattern the rule does not transform ONE reaction
// instance per matching complex, however many molecules inside that complex
// match: every embedding yields the identical reaction, so there is only one.
// Recomputing that count by walking the matched molecules and de-duplicating
// their complex ids is O(N) on the propensity hot path, and measurably so —
// 32x on `r08` (`DNA -> DNA + RNA`, `RNA -> RNA + Protein`), where the context
// pattern's population is the one that grows.  So it is maintained instead:
// `list.size()` is the count, delta-updated as molecules start and stop
// matching and as complexes merge and split.
//
// `rep` is the instance that actually fires.  The count and the draw have to
// agree: a bimolecular rule rejects draws that put both reactants in the same
// complex, and that rejection only offsets the propensity when the reactant is
// drawn the same way it is counted.  Counting per complex while drawing per
// molecule leaves a systematic bias wherever complexes hold unequal numbers of
// context matches (tests/bng_oracle/models/context_sampler.bngl pins it).
// Which instance is chosen is immaterial WHEN THE INSTANCES ALL PRICE THE
// SAME — the rule changes nothing about them — so `rep` is by default simply
// the lowest live matching molecule id, which makes it a function of the pool
// state rather than of event history and costs one integer compare to
// maintain.
//
// `rate_sum` is the DOR case: a pure-context pattern may still carry a local
// function tag, and then the collapsed instances DO price differently and
// `rep` also decides the rate.  Lowest-id is not good enough there.  A
// molecule id is a fact about pool history, so two chemically identical
// complexes assembled in different orders price differently and the same
// model answers differently depending on how its complexes were built —
// measured at 5.5x against BNG2 and 5.7x against RuleMonkey itself (issue
// #52).  BNG2 does arbitrate this, contrary to what issue #33 assumed: it
// expands the rule to a ConstantExpression obtained by evaluating the tagged
// observable at the species' canonically-FIRST matching molecule, which is a
// property of the species, so every copy of a species prices identically.
//
// So a slot that prices per molecule takes `rep` from the complex's canonical
// form instead (percx_canon_a/_b select it, percx_find_rep implements it).
// The cost is one canonicalization per REP CHANGE on those slots only; a slot
// whose instances all price the same — every rule with no local function, and
// every complex-wide (`local_arg_is_molecule == false`) tag, where the
// observable is evaluated over the whole complex and so reads the same at
// every molecule in it — keeps the integer compare and never reaches
// canonical.cpp.  That gate is what keeps the models this machinery exists
// for (`r08`, `machine`, `ensemble`) off the canonicalizer entirely.
//
// An n-ary rule leaves `rate_sum` at zero: nary_shape_supported refuses a
// local function outright, so its collapsed instances all price the same and
// its rep stays lowest-id.
struct PerCxTally {
  struct Entry {
    int hits = 0;          // matching molecules of this slot inside the complex
    int rep = -1;          // the matching molecule that prices and fires this
                           // complex: lowest live id, or the canonically-first
                           // when the slot prices per molecule
    int pos = -1;          // index into `list`
    double rep_rate = 0.0; // rep's local rate, as currently summed into rate_sum
  };
  std::unordered_map<int, Entry> entries;
  std::vector<int> list; // complexes with hits > 0, dense, for O(1) uniform draw
  double rate_sum = 0.0; // Σ rep_rate over `list` (local-rate rules only)

  int size() const { return static_cast<int>(list.size()); }
  void clear() {
    entries.clear();
    list.clear();
    rate_sum = 0.0;
  }
};

// Per-rule state for a rule with >= 3 reactant patterns.  Left disabled
// (and unallocated) for every uni- and bimolecular rule.
struct NaryState {
  bool enabled = false;
  int n_slots = 0;

  // Per-slot embedding counts, [slot][mol_id].  Slot i is reactant pattern
  // i, spanning pattern molecules [slot_start[i], slot_end[i]); its seed is
  // `slot_seed[i]` (see slot_seed — issue #88) and counts[i][m] is the
  // number of reaction instances of the whole sub-pattern that place that
  // seed on molecule m.
  std::vector<std::vector<int>> counts;
  std::vector<int> slot_start;
  std::vector<int> slot_end;
  std::vector<int> slot_seed;
  std::vector<char> slot_multi;                 // span > 1: a `.`-joined complex
  std::vector<char> slot_walk;                  // context with a choice of sites (#236)
  std::vector<PatternAdj> slot_adj;             // bond adjacency, multi-molecule slots
  std::vector<int> slot_type_index;             // molecule type of the seed, per slot
  std::vector<SlotCenter> center;               // per-slot reaction center
  std::vector<std::vector<int>> reacting_local; // per-slot reacting components on the seed
  std::vector<char> seed_in_center;             // per slot, as RuleState::seed_in_center_a

  const std::vector<int>* seed_dedup(int slot) const {
    return seed_in_center[slot] != 0 ? &reacting_local[slot] : nullptr;
  }

  // Pure-context slots, counted once per matching COMPLEX (issue #42).
  //
  // The two-slot path substitutes the complex count for the per-molecule
  // total in compute_propensity (issue #33).  There is nothing to substitute
  // into here: the propensity is the distinct-tuple sum
  //
  //   D = Σ_{(m_0..m_{n-1}) all distinct} Π_i c_i(m_i)
  //     = Σ_P μ(P) · Π_{B ∈ P} T_B ,   T_B = Σ_m Π_{i ∈ B} c_i(m)
  //
  // whose every term is defined over molecules — T_B couples slots AT the
  // same molecule, and the distinctness the expansion enforces is
  // distinctness of seed molecules.
  //
  // So the count moves instead of the sum.  Per-complex counting IS
  // per-molecule counting with the slot's count function replaced by the
  // indicator of one designated representative molecule per matching complex:
  //
  //   c_j(m) = 1 if m represents its complex for slot j, else 0
  //
  // Then Σ_m c_j(m) is the number of matching complexes, which is the count
  // BNG's network expansion gives that slot, while D stays a molecule-level
  // sum and the partition-lattice expansion, the seed-distinctness retry, the
  // same-complex check and the per-slot sampler all keep working unchanged.
  // The sampler in particular needs no per-complex case at all: drawing
  // ∝ c_j(m) already draws a matching complex uniformly and fires its
  // representative, which is exactly the count/draw agreement issue #33 had
  // to add by hand on the two-slot path.
  //
  // `raw` is what the tally is built from — the slot's actual embedding count
  // per molecule, which decides membership — and `counts` holds the indicator
  // derived from it.  They are separate vectors because the tally has to be
  // able to say "this molecule still matches, it just is not the
  // representative any more".
  std::vector<char> slot_context;      // 1 = the rule transforms nothing in this slot
  bool any_context = false;            // any slot_context set
  std::vector<PerCxTally> percx;       // per context slot; unused entries stay empty
  std::vector<std::vector<int>> raw;   // per context slot, embeddings per molecule
  std::vector<std::vector<int>> cx_of; // per context slot, complex credited, or -1

  // T_B for every subset mask in [0, 1<<n_slots).  Index 0 is unused.
  std::vector<double> subset_totals;
  std::vector<NaryPartition> partitions;

  // O(log N) samplers, one per slot, for slot types above FENWICK_THRESHOLD.
  std::vector<FenwickTree> fenwick;
  std::vector<char> use_fenwick;   // vector<bool> is a bitfield; char is plainer
  std::vector<double> slot_totals; // Σ_m c_i(m), == subset_totals[1<<i]

  int count_for(int slot, int mid) const {
    const auto& cs = counts[slot];
    return (mid >= 0 && mid < static_cast<int>(cs.size())) ? cs[mid] : 0;
  }
};

// Population count of a block mask.  std::popcount is C++20 and we target
// C++17.  Unlike highest_pow2 below — a Fenwick-descent inner step, where
// the per-compiler intrinsics earn their keep — this runs once per partition
// at rule setup over a mask of at most kMaxNarySlots bits, so the portable
// Kernighan loop costs nothing and sidesteps the intrinsic spellings
// entirely (__builtin_popcount is GCC/Clang-only, and MSVC's __popcnt is
// x86-only and needs a POPCNT-capable target).
inline int popcount_mask(uint32_t v) {
  int c = 0;
  for (; v != 0; v &= v - 1)
    ++c;
  return c;
}

// Enumerate the partitions of {0..n-1} with their Möbius coefficients.
// Restricted-growth-string enumeration: element 0 always opens block 0, and
// element i may join any existing block or open the next one.
std::vector<NaryPartition> build_nary_partitions(int n) {
  std::vector<NaryPartition> out;
  std::vector<int> block_of(n, 0);

  std::function<void(int, int)> rec = [&](int idx, int n_blocks) {
    if (idx == n) {
      NaryPartition p;
      p.blocks.assign(n_blocks, 0);
      for (int i = 0; i < n; ++i)
        p.blocks[block_of[i]] |= (uint32_t{1} << i);
      p.mu = 1.0;
      for (uint32_t const b : p.blocks) {
        int const size = popcount_mask(b);
        // (−1)^(size−1) · (size−1)!
        double term = ((size - 1) % 2 == 0) ? 1.0 : -1.0;
        for (int f = 2; f <= size - 1; ++f)
          term *= f;
        p.mu *= term;
      }
      out.push_back(std::move(p));
      return;
    }
    for (int b = 0; b < n_blocks; ++b) {
      block_of[idx] = b;
      rec(idx + 1, n_blocks);
    }
    block_of[idx] = n_blocks;
    rec(idx + 1, n_blocks + 1);
  };

  rec(1, 1); // element 0 is pinned to block 0
  return out;
}

// Which molecules of the slot [start, end) of `pat` the slot's own bonds
// join to molecule `from`, as flags indexed like pat.molecules.
std::vector<char> slot_bonded_to(const Pattern& pat, int start, int end, int from) {
  PatternAdj const pa = build_pattern_adjacency(pat, start, end);
  std::vector<char> seen(pat.molecules.size(), 0);
  std::queue<int> q;
  seen[from] = 1;
  q.push(from);
  while (!q.empty()) {
    int const cur = q.front();
    q.pop();
    for (const auto& e : pa.adj[cur]) {
      if (e.other_mol >= start && e.other_mol < end && seen[e.other_mol] == 0) {
        seen[e.other_mol] = 1;
        q.push(e.other_mol);
      }
    }
  }
  return seen;
}

// Is every molecule of the pattern sub-range [start, end) reachable from
// `start` along the pattern's own bonds?  A `.`-joined reactant whose
// molecules are *not* bonded to each other — `A(x).B(y)` with no shared bond
// label — means "these molecules, anywhere in the same complex".  The n-ary
// sampler places a slot's non-seed molecules by walking bonds out of the
// seed (resolve_pattern_context), so it cannot realize such a draw, while
// the count would still be non-zero: the rule would hold propensity and
// null-event every firing.  That is the silent inertness of #24 again, so
// the shape is refused rather than run.  The two-slot samplers ask the same
// question of a pure-context slot, which they draw a different way when the
// answer is no (issue #216; see RuleState::ctx_walk_a).
bool nary_slot_connected(const Pattern& pat, int start, int end) {
  if (end - start <= 1)
    return true;
  std::vector<char> const seen = slot_bonded_to(pat, start, end, start);
  for (int mi = start; mi < end; ++mi)
    if (seen[mi] == 0)
      return false;
  return true;
}

// One bonded piece of a reactant slot, as a pattern of its own, and the part of
// the slot's reaction center that lies in it.
struct SlotPiece {
  Pattern pat;
  PatternAdj adj;
  SlotCenter center;
  int seed = 0;              // the molecule its matches are counted from
  std::vector<int> reacting; // the seed's components in the center
};

// The molecules of slot [start, end) marked in `in_piece`, as a SlotPiece
// seeded at slot molecule `seed`.
SlotPiece make_slot_piece(const Pattern& pat, const std::vector<char>& in_piece, int seed,
                          const SlotCenter& center) {
  SlotPiece piece;
  std::vector<int> moved(pat.molecules.size(), -1);
  for (int mi = 0; mi < static_cast<int>(pat.molecules.size()); ++mi) {
    if (in_piece[mi] == 0)
      continue;
    moved[mi] = static_cast<int>(piece.pat.molecules.size());
    piece.pat.molecules.push_back(pat.molecules[mi]);
  }
  for (const auto& bond : pat.bonds) {
    int const ma = pat.mol_of_flat(bond.comp_flat_a);
    int const mb = pat.mol_of_flat(bond.comp_flat_b);
    if (ma < 0 || mb < 0 || moved[ma] < 0 || moved[mb] < 0)
      continue;
    PatternBond b;
    b.comp_flat_a = piece.pat.flat_index(moved[ma], bond.comp_flat_a - pat.flat_index(ma, 0));
    b.comp_flat_b = piece.pat.flat_index(moved[mb], bond.comp_flat_b - pat.flat_index(mb, 0));
    piece.pat.bonds.push_back(b);
  }
  int const n = static_cast<int>(piece.pat.molecules.size());
  piece.adj = build_pattern_adjacency(piece.pat, 0, n);
  piece.seed = moved[seed];
  for (const auto& [mi, local] : center.comps) {
    if (moved[mi] < 0)
      continue;
    piece.center.comps.emplace_back(moved[mi], local);
    if (mi == seed)
      piece.reacting.push_back(local);
  }
  std::sort(piece.reacting.begin(), piece.reacting.end());
  for (int const mi : center.mols)
    if (moved[mi] >= 0)
      piece.center.mols.push_back(moved[mi]);
  return piece;
}

// A slot whose molecules form two pieces that no bond of the pattern joins,
// such as the `L(r).R(l)` of a ring closure, counted as a product (issue #174).
//
// Its matches at one seed are the matches of the seed's own piece there, each
// with every match of the other piece in the seed's complex.  Nothing links the
// two choices: the pieces share no bond and no molecule type, so no molecule can
// serve both.  A center image of the slot is an image of each piece, so the
// distinct images multiply as well.  The second factor is the same for every
// seed of a complex and is worked out once (Engine::Impl::rest_in_complex),
// where the walk went over the whole complex again for each of them.
struct SlotProduct {
  bool enabled = false;
  SlotPiece own;  // holds the slot's seed
  SlotPiece rest; // seeded in its center, so that its images name the seed
};

// The product for slot [start, end) of `rule`, not enabled where it does not
// apply: a slot of another shape, one with a piece that is pure context (which
// has no image to count), or a rule priced one instance at a time.
SlotProduct build_slot_product(const Rule& rule, int start, int end, int seed,
                               const SlotCenter& center) {
  SlotProduct sp;
  const Pattern& pat = rule.reactant_pattern;
  if (end - start <= 1 || rule.molecularity > 2 || rule.reactant_pattern_starts.size() > 2 ||
      rule.rate_law.is_local || rule.rate_law.type == RateLawType::FunctionProduct ||
      !center.has_mol(seed))
    return sp;

  std::vector<char> const own = slot_bonded_to(pat, start, end, seed);
  int other = start;
  while (other < end && own[other] != 0)
    ++other;
  if (other == end)
    return sp;
  std::vector<char> const rest = slot_bonded_to(pat, start, end, other);
  int rest_seed = -1;
  for (int mi = start; mi < end; ++mi) {
    if (own[mi] == 0 && rest[mi] == 0)
      return sp; // a third piece
    if (rest[mi] == 0)
      continue;
    for (int mj = start; mj < end; ++mj)
      if (own[mj] != 0 && pat.molecules[mi].type_index == pat.molecules[mj].type_index)
        return sp;
    if (rest_seed < 0 && center.has_mol(mi))
      rest_seed = mi;
  }
  if (rest_seed < 0)
    return sp;

  sp.own = make_slot_piece(pat, own, seed, center);
  sp.rest = make_slot_piece(pat, rest, rest_seed, center);
  sp.enabled = true;
  return sp;
}

// The distinct center images of `piece` over its matches seeded at `mol_id`.
int count_slot_piece(const AgentPool& pool, int mol_id, const SlotPiece& piece,
                     const Model& model) {
  int const n = static_cast<int>(piece.pat.molecules.size());
  if (n == 1)
    return count_embeddings_single(pool, mol_id, piece.pat.molecules[0], model, nullptr,
                                   &piece.reacting);
  return count_slot_instances(pool, mol_id, piece.pat, model, 0, n, piece.seed, piece.adj,
                              piece.center);
}

// Can the bond by which a match reaches some molecule of the slot
// [start, end), other than its seed, leave open where another of that
// molecule's pattern bonds goes?  `B(a!1,c!2)` on a B(a,c,c) reached through
// `a` can put bond 2 on either `c`, and which one decides whether the rest of
// the pattern matches.  The breadth-first matchers take the first choice and
// never go back, so they can miss a match that is there (issue #236); a slot
// with such a choice is walked over all of them.  May say yes where the
// molecule's other pattern components settle the choice, which costs only the
// walk.  The seed is not asked about: every matcher tries all its embeddings.
bool slot_has_partner_choice(const Model& model, const Pattern& pat, int start, int end, int seed) {
  PatternAdj const pa = build_pattern_adjacency(pat, start, end);
  for (int mi = start; mi < end; ++mi) {
    const auto& pm = pat.molecules[mi];
    if (mi == seed || pm.type_index < 0)
      continue;
    const auto& mt = model.molecule_types[pm.type_index];
    int const n_comps = static_cast<int>(mt.components.size());
    for (const auto& in : pa.adj[mi]) {
      for (const auto& out : pa.adj[mi]) {
        if (out.my_local == in.my_local)
          continue;
        // Type components bond `out` can use, less the one `in` arrives on.
        int open = 0;
        for (int ci = 0; ci < n_comps; ++ci)
          if (pattern_component_fits(mt, pm.components[out.my_local], ci))
            ++open;
        int const in_type = pm.components[in.my_local].comp_type_index;
        if (in_type >= 0 && pattern_component_fits(mt, pm.components[out.my_local], in_type))
          --open;
        if (open > 1)
          return true;
      }
    }
  }
  return false;
}

// Is this >= 3-pattern rule a shape the n-ary path implements?  Kept as one
// predicate so the engine gate and the load-time refusal in
// simulator.cpp::scan_unsupported cannot drift apart: anything this rejects
// must be refused there, or it would silently never fire again.
bool nary_shape_supported(const Rule& rule) {
  int const n = rule.molecularity;
  if (n < 3 || n > kMaxNarySlots)
    return false;
  if (static_cast<int>(rule.reactant_pattern_starts.size()) != n)
    return false;

  // A reactant pattern may be a single molecule or a bonded complex
  // (issue #26), but it has to be one connected piece — see above.
  int const n_mols = static_cast<int>(rule.reactant_pattern.molecules.size());
  for (int slot = 0; slot < n; ++slot) {
    int const start = rule.reactant_pattern_starts[slot];
    int const end = (slot + 1 < n) ? rule.reactant_pattern_starts[slot + 1] : n_mols;
    if (start < 0 || start >= n_mols || end <= start || end > n_mols)
      return false;
    if (!nary_slot_connected(rule.reactant_pattern, start, end))
      return false;
  }

  // Rate laws defined only on 1-2 reactant slots.
  if (rule.rate_law.type != RateLawType::Ele)
    return false;
  if (rule.rate_law.is_local)
    return false;

  return true;
}

// How far rounding can have moved a running sum of non-negative terms: each
// addition, those of the last fresh sum included, is off by at most half a
// spacing of doubles at the largest value the sum has held, the bound issue
// #150 puts on total_propensity.  A sum whose large terms have gone is left
// holding their rounding, in place of the small terms still in it.
struct RunningSumDrift {
  double high_water = 0;
  int64_t terms = 0;  // added up by the last fresh sum
  int64_t writes = 0; // since then
  // `sum` was just added up from `n` terms, none of them negative.
  void reset(double sum, std::size_t n) {
    high_water = std::fabs(sum);
    terms = static_cast<int64_t>(n);
    writes = 0;
  }
  void wrote(double sum) {
    high_water = std::max(high_water, std::fabs(sum));
    ++writes;
  }
  // A term was taken out and another put in, leaving `sum`: two writes, of
  // which the first cannot have passed the high water.
  void replaced(double sum) {
    high_water = std::max(high_water, std::fabs(sum));
    writes += 2;
  }
  // `n` replacements of a zero by a zero, which leave the sum as it is.
  void replaced_nothing(int64_t n) { writes += 2 * n; }
  double bound() const { return rounding(terms + writes); }
  // The writes alone can have moved `sum` by more than `fraction` of it.  A
  // fresh sum would mend that.
  bool stale(double sum, double fraction) const { return rounding(writes) > fraction * sum; }

private:
  double rounding(int64_t n) const {
    return std::numeric_limits<double>::epsilon() * static_cast<double>(n) * high_water;
  }
};

// What the recount audit (kRecountAudit, issue #129) keeps while the event
// loop runs.  Empty, and every call on it nothing, where the audit is
// compiled out.

// When to audit besides the end of each run_ssa call: after every Nth event,
// N from RM_RECOUNT_AUDIT_EVERY as the engine is built; 0 or unset is never.
template <bool On> struct RecountAuditCadence {
  int64_t every = from_env();
  int64_t audits = 0; // made so far, for the RM_PRINT_TIMING report
  static int64_t from_env() {
    const char* v = std::getenv("RM_RECOUNT_AUDIT_EVERY"); // NOLINT(concurrency-mt-unsafe)
    return v != nullptr ? std::strtoll(v, nullptr, 10) : 0;
  }
  bool due(int64_t events) const { return every > 0 && events % every == 0; }
  bool running = false;
  void begin() {
    ++audits;
    running = true;
  }
  void end() { running = false; }
  bool in_audit() const { return running; }
  // Lets a harness tell a run that passed the audit from one by a driver that
  // has none.
  void report() const {
    std::fprintf(stderr, "[recount_audit] audits=%lld\n", static_cast<long long>(audits));
  }
};
template <> struct RecountAuditCadence<false> {
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  bool due(int64_t /*events*/) const { return false; }
  void begin() {}
  void end() {}
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  bool in_audit() const { return false; }
  void report() const {}
};

struct RuleState {
  std::vector<PerMolRuleData> mol_data; // indexed by mol_id
  // The wide half of the per-molecule row, for the rules whose shape reads
  // it (see PerMolRuleAux).  Either empty, or exactly as long as `mol_data`
  // and indexed by the same mol_id — every site that grows one grows the
  // other.  `needs_mol_aux` is the shape predicate, settled by
  // rescan_all_molecules_for_rule before it sizes either table.
  std::vector<PerMolRuleAux> mol_aux;
  bool needs_mol_aux = false;
  NaryState nary; // >= 3 reactant patterns (issue #24)
  double a_total = 0;
  double b_total = 0;
  double a_only_total = 0;
  double b_only_total = 0;
  double ab_both_total = 0;
  // Σ count_a(m)·count_b(m) over molecules: the ordered pairs of matches in
  // which one molecule would be both reactants.  Tracked only for
  // `same_components` rules, whose propensity takes these pairs off
  // analytically (see compute_propensity) so that the sampler can redraw
  // instead of paying null events for them.  Other rules leave it at 0.
  double self_pair_total = 0;
  double propensity = 0;
  bool has_local_rates = false;        // rule uses local functions
  double local_propensity_total = 0.0; // sum of per-mol local_propensity (S1, A side)
  // FunctionProduct (DOR2): sum of per-mol local_propensity_b over reactant-B
  // matches (S2, B side).  Realized propensity is S1·S2.  0 for other rules.
  double local_propensity_b_total = 0.0;
  // How many of the terms of each of those two sums are not 0.  At none the
  // sum is 0, which settle_local_sum need not add up to know.
  int64_t local_nonzero[2] = {0, 0};
  double embedding_correction_a = 1.0; // overcounting correction for pattern A
  double embedding_correction_b = 1.0; // overcounting correction for pattern B
  // Reactant pattern A / B is counted once per matching complex rather than
  // once per matching molecule: it is pure context — no operation in this
  // rule touches it (issue #33) — or the rule deletes its whole species,
  // whose reaction center is then the species.  See PerCxTally.
  bool per_complex_a = false;
  bool per_complex_b = false;
  // …and that collapsed instance also has to be PRICED, at one of the
  // molecules the slot collapsed.  Set when the choice is observable — the
  // slot carries a per-molecule local function tag, so its matching molecules
  // inside one complex can price differently — and then the representative
  // comes from the complex's canonical form rather than from id order (issue
  // #52).  False everywhere else, which is where the cheap path stays.
  bool percx_canon_a = false;
  bool percx_canon_b = false;
  PerCxTally percx_a;
  PerCxTally percx_b;
  FenwickTree fenwick_a;      // O(log N) sampler for slot A (if active)
  FenwickTree fenwick_b;      // O(log N) sampler for slot B (if active)
  bool use_fenwick_a = false; // true if type population > FENWICK_THRESHOLD
  bool use_fenwick_b = false;
  bool use_multi_mol_count = false;     // true for multi-mol reactant A has >1 molecule
  bool use_multi_mol_count_b = false;   // true for multi-mol bimolecular reactant B
  bool needs_complex_expansion = false; // true if multi-mol pattern has disjoint molecules

  PatternAdj pat_adj_a; // pre-computed adjacency for reactant A's sub-pattern
  PatternAdj pat_adj_b; // pre-computed adjacency for reactant B's sub-pattern

  // 2-mol-1-bond-fully-constrained fast path (Candidate B).  Populated at
  // model load when the reactant pattern matches the template; otherwise
  // enabled=false and cmm falls through to the generic path.
  FastMatchSlot fm_a;
  FastMatchSlot fm_b;
  // Counting seed of slot A / B: the pattern molecule the slot's matches are
  // enumerated from and its per-molecule rows are kept against — in the
  // reaction center, or on a per-molecule tag (issue #88; see slot_seed).
  // Not the slot's first molecule in general; reactant_pattern_starts still
  // bounds the slot.
  int seed_pat_a = 0;
  int seed_pat_b = -1;
  // Each slot's reaction center (see SlotCenter).  A multi-molecule slot
  // with a non-empty center counts reaction instances; an empty one is pure
  // context.
  SlotCenter center_a;
  SlotCenter center_b;
  // Slot A / B spans several pattern molecules, has an empty center, and is
  // counted (count_ctx_walk) and drawn over the complete embeddings
  // walk_slot_embeddings finds, because a breadth-first walk of its bonds out
  // of the seed can miss a match.  Either of two shapes:
  //   - Its own bonds do not join its molecules: `E(s~1).E(s~0)`, or
  //     `A(b!1).B(a!1).C()`.  The unbonded pieces may sit anywhere in the
  //     seed's complex, and that walk never reaches them (issue #216).  The
  //     count depends on the whole complex, so the rule also sets
  //     needs_complex_expansion.
  //   - They do, but through a molecule with two or more sites the next bond
  //     could use, of which that walk tries one (issue #236; see
  //     slot_has_partner_choice).
  bool ctx_walk_a = false;
  bool ctx_walk_b = false;
  // Slot A / B is two unjoined pieces, counted as a product (issue #174).
  SlotProduct product_a;
  SlotProduct product_b;
  // Local (within-seed-molecule) indices of pattern components that are
  // operated on by the rule.  Used to deduplicate injective embeddings that
  // differ only in which non-reacting pattern components target which
  // molecule components.  See count_embeddings_single's reacting_local param.
  std::vector<int> reacting_local_a;
  std::vector<int> reacting_local_b;
  bool seed_in_center_a = false;
  bool seed_in_center_b = false;
  // The rule's products can never be what it writes (Rule::products_never_join
  // and Rule::products_never_split), so BNG2 generates no reaction for it and
  // its propensity is held at zero (issue #105).
  bool never_fires = false;
  // Rounding in local_propensity_total / _b_total and in percx_a / percx_b's
  // rate_sum, by slot: what settle_local_sum goes by, and the recount audit.
  RunningSumDrift local_drift[2];
  RunningSumDrift percx_drift[2];
  // The collapse a single-molecule slot's seed embeddings take: on the
  // reacting components when the seed is in the center (an empty list when
  // it is in it only as a deleted molecule), none when it is pure context.
  const std::vector<int>* seed_dedup_a() const {
    return seed_in_center_a ? &reacting_local_a : nullptr;
  }
  const std::vector<int>* seed_dedup_b() const {
    return seed_in_center_b ? &reacting_local_b : nullptr;
  }

  // The rule is in the site index (issues #134 and #135): each of its slots
  // is one molecule or molecules joined by bonds, so what a molecule
  // contributes depends on the components the slot names, on that molecule
  // and on those its bonds lead to.  incremental_update then refreshes just
  // the rows collect_rows_to_refresh lists.  Set by build_site_index.
  bool site_indexed = false;
  // A local-rate rule whose slots are of that shape (issue #175).  A local
  // function can read the whole complex, so incremental_update still goes over
  // every row of it for the rates, but the counts in a row are worked out again
  // only where collect_rows_to_refresh lists it.
  bool counts_indexed = false;
};

// ---------------------------------------------------------------------------
// Per-rule side-table residency (issue #71).
//
// Every per-molecule table a rule owns is sized by the molecule ARENA and
// not by the population the rule can actually see, so what a model holds in
// them is a (rule count x arena) product rather than a function of what the
// rules match.  Four kinds, all of them indexed by mol_id:
//
//   * `mol_data`, carried by every rule with a reactant seed molecule;
//   * `mol_aux`, carried by the shapes that read one (see PerMolRuleAux);
//   * an n-ary rule's per-slot `counts`, plus `raw` / `cx_of` on its
//     context slots;
//   * a Fenwick tree per slot whose type population is over threshold,
//     `init(pool.molecule_count())` on a sampler only ever updated at the
//     ids of one type.
//
// #72 narrowed the row (80 bytes to 12, with the wide half allocated only
// where it is read); the SIZING is what is left of #71, and the case for
// changing it is residency on real models rather than on a synthetic
// scale-up.  This is the accounting that measures it -- reported per rule
// and per model by the `[RM tables]` block at the end of a run (gated on
// RM_PRINT_TABLES), which is what `harness/rule_table_footprint.py` sweeps
// the corpora with.
//
// `size()`, not `capacity()`.  Every row in [0, size) has been written by
// the `assign` that sized the table or the `resize` that grew it, so it is
// resident; the tail up to `capacity()` is address space the geometric
// growth of `resize(mid + 1)` reserved and nothing has touched, which is
// not.  Counting capacity put several corpus models over 100% of their own
// peak RSS, which is the tell.  The consequence is that this UNDERSTATES
// what the allocator holds -- a table that grew has slack, and a `clear()`
// on a Fenwick whose type fell back below FENWICK_THRESHOLD returns
// nothing -- so it is a floor on the residency, which is the right side to
// err on for an argument that the tables are too big.
//
// The per-complex tallies (`PerCxTally`) are deliberately not counted: they
// are sized by matching complexes, so they are not part of the arena
// product this exists to measure, and their hash-map storage has no
// equivalent of `size() * sizeof(row)` to report.
// ---------------------------------------------------------------------------
struct RuleTableBytes {
  std::size_t mol = 0;     // per-molecule rows (mol_data, mol_aux, n-ary slots)
  std::size_t sampler = 0; // Fenwick trees
  std::size_t rows = 0;    // longest per-molecule table, in entries
  std::size_t total() const { return mol + sampler; }
};

// `cap_rows`, when non-zero, caps every table at that many rows instead of
// counting the rows it has: what the same rule would hold if its tables
// were sized by something other than the arena.  A table that does not
// exist stays at zero either way -- the cap shortens tables, it does not
// conjure them.
RuleTableBytes rule_table_bytes(const RuleState& rs, std::size_t cap_rows = 0) {
  RuleTableBytes b;
  auto capped = [cap_rows](std::size_t n) { return (cap_rows != 0) ? std::min(n, cap_rows) : n; };
  auto add_rows = [&b, &capped](std::size_t n, std::size_t width) {
    b.mol += capped(n) * width;
    b.rows = std::max(b.rows, capped(n));
  };
  auto add_tree = [&b, &capped](std::size_t n) {
    // A Fenwick over k rows is k + 1 doubles; it is 1-indexed.
    b.sampler += (n == 0) ? 0 : std::min(n, capped(n - 1) + 1) * sizeof(double);
  };
  add_rows(rs.mol_data.size(), sizeof(PerMolRuleData));
  add_rows(rs.mol_aux.size(), sizeof(PerMolRuleAux));
  for (const auto& c : rs.nary.counts)
    add_rows(c.size(), sizeof(int));
  for (const auto& c : rs.nary.raw)
    add_rows(c.size(), sizeof(int));
  for (const auto& c : rs.nary.cx_of)
    add_rows(c.size(), sizeof(int));
  add_tree(rs.fenwick_a.tree.size());
  add_tree(rs.fenwick_b.tree.size());
  for (const auto& f : rs.nary.fenwick)
    add_tree(f.tree.size());
  return b;
}

// One past the highest live molecule id this rule's tables can be indexed
// at.  The arena is what they are SIZED by; this is what they could be
// sized by instead without any new pool-side machinery, since every read of
// every one of them either bounds-checks against the table's length or
// grows it first -- which is the audit #68 relied on to leave a seedless
// rule's table empty outright.
//
// It is also the shortcut #71 names and warns about, and reporting it
// beside the row count is how that warning gets a number: a rule whose seed
// type happens to sit at the top of the arena reaches all of it and saves
// nothing, and after #62 made type-index removal a swap-with-back, a
// long-running model's ids of any one type have no reason to stay low.
// Whether real models leave a rule short of the arena is a measurement.
//
// Derived here rather than recorded during the rescan, so that it is a
// snapshot of the same instant as the row counts it prints next to.
int rule_table_reach(const AgentPool& pool, const Rule& rule, const RuleState& rs) {
  auto type_reach = [&pool](int type_index) {
    int r = 0;
    if (type_index < 0)
      return r;
    for (int const mid : pool.molecules_of_type(type_index))
      if (pool.molecule(mid).active && mid + 1 > r)
        r = mid + 1;
    return r;
  };
  if (rs.nary.enabled) {
    int r = 0;
    for (int const t : rs.nary.slot_type_index)
      r = std::max(r, type_reach(t));
    return r;
  }
  const auto& mols = rule.reactant_pattern.molecules;
  int const seed_a = rs.seed_pat_a;
  if (seed_a >= static_cast<int>(mols.size()))
    return 0; // no seed molecule, so no table at all (#68)
  int r = type_reach(mols[seed_a].type_index);
  if (rule.molecularity >= 2 && rule.reactant_pattern_starts.size() > 1) {
    int const seed_b = rs.seed_pat_b;
    if (seed_b >= 0 && seed_b < static_cast<int>(mols.size()))
      r = std::max(r, type_reach(mols[seed_b].type_index));
  }
  return r;
}

// Distinct-tuple sum D over the n reactant slots (issue #24).  See the
// NaryState comment for the partition-lattice expansion this evaluates.
double nary_distinct_sum(const NaryState& ns) {
  double d = 0;
  for (const auto& p : ns.partitions) {
    double term = p.mu;
    for (uint32_t const b : p.blocks) {
      term *= ns.subset_totals[b];
      if (term == 0)
        break;
    }
    d += term;
  }
  // Cancellation between partition terms can leave a tiny negative residue
  // where the true value is zero (e.g. two molecules, three slots).  A
  // negative propensity is meaningless and would poison the SSA draw.
  return (d > 0) ? d : 0.0;
}

// Reaction-center symmetry factor for the local-rate propensity paths.
//
// `compute_propensity` multiplies BNG2's `symmetry_factor` into every rate
// law it handles, but the local-function and FunctionProduct paths compute
// their propensity directly from Σ w·f(mol) and used to skip it.  A
// symmetric rule then ran at `1/symmetry_factor` times its intended rate —
// 2x for a homodimer.
//
// Stock NFsim has the identical defect, and for the identical reason: every
// rate law except the ones routing through `setBaseRate()` is constructed
// with `baseRate=1` and never recovers the factor.  bngsim's vendored NFsim
// patches it in `ReactionClass::ReactionClass` (lanl/bngsim#195, fixed in
// #278) — the patch comment names "global function, local function (DOR),
// function product, MM" as the affected set.  BNG2.pl's network expansion
// has always applied it.  RM follows BNG2.
//
// The same-site branch of compute_propensity applies it the same way, to
// an ordered count of pairs of distinct molecules (issue #215), and so do
// the local paths: for a DOR pair the propensity counts *ordered* pairs,
// and 0.5 converts it to unordered.  The MM branch
// differs: it applies the factor to the count of the reactant the rule
// transforms, inside the law rather than to the finished propensity,
// because the law is not linear in that count (see there).
double dor_symmetry(const Rule& rule) { return rule.symmetry_factor; }

// Compute propensity for a rule given its accumulated state.
// embedding_correction_a/b correct for overcounting due to permutations
// of identical non-reacting components in the pattern.
double compute_propensity(const RuleState& rs, const Rule& rule, double rate, double a_cx = -1.0,
                          double b_cx = -1.0) {
  double const ca = rs.embedding_correction_a;
  double const cb = rs.embedding_correction_b;
  // Pure-context reactant patterns count complexes, not molecules (issue #33).
  double const a_used = (a_cx >= 0.0) ? a_cx : (rs.a_total / ca);
  double const b_used = (b_cx >= 0.0) ? b_cx : (rs.b_total / cb);

  if (rule.molecularity == 0) {
    // Zero-order synthesis: propensity is just the rate
    return rate;
  }

  // Three or more reactant patterns (issue #24).  Mass action over distinct
  // molecule tuples; symmetry_factor carries BNG2's 1/n! for n identical
  // patterns, exactly as it carries the 1/2 in the homodimer case below.
  if (rs.nary.enabled) {
    if (rule.rate_law.is_total_rate) {
      // The rate function already returns the whole propensity; it still
      // has to vanish when any reactant is absent.
      for (double const t : rs.nary.slot_totals)
        if (t <= 0)
          return 0;
      return rate;
    }
    return nary_distinct_sum(rs.nary) * rate * rule.symmetry_factor;
  }

  // MM(kcat, Km) — Michaelis-Menten with quasi-steady-state for free
  // substrate.  Mirrors NFsim's MMRxnClass::update_a (reaction.cpp):
  //   S = corrected substrate count   (reactant 0)
  //   E = corrected enzyme count      (reactant 1)
  //   sFree = 0.5 * ((S-Km-E) + sqrt((S-Km-E)^2 + 4*Km*S))
  //   a     = kcat * sFree * E / (Km + sFree)
  // NFsim requires exactly 2 reactants; ditto here.
  //
  // symmetry_factor scales one of the two COUNTS, inside the law — not the
  // finished propensity (issue #37).  What it corrects is a match
  // multiplicity: a pattern with a non-trivial reaction-center automorphism
  // matches each complex more than once (2x for the symmetric dimer
  // S(d!1).S(d!1)), so the law would otherwise be handed more of that
  // reactant than exists.  Michaelis-Menten is not linear in either count, so
  // scaling the finished propensity is exact only below saturation, where the
  // two agree; scaling the count is exact everywhere and reproduces BNG2's
  // network expansion, which builds the reaction from species counts and
  // folds the factor into the reaction multiplicity.
  //
  // Which count: the one the rule TRANSFORMS.  BNG2 refuses an MM rule whose
  // two reactant patterns are isomorphic ("requires non-identical
  // reactants"), so no automorphism can carry one pattern onto the other and
  // the reactant automorphism group is the direct product of the two
  // patterns' own.  A pure-context pattern contributes 1 — all of its
  // automorphisms stabilize the (empty) reaction center, as they do the
  // species that is the center of a whole-species delete — and is already
  // counted per complex by the issue-#33 tally, so applying the factor to it
  // would deflate a count that never was inflated.  So the factor lands on
  // the transformed slot, and after it the law reads complex counts on both
  // sides, which is exactly what BNG2's ODE integrates.
  //
  // For the canonical MM shape (enzyme is a catalyst, so pure context) that
  // slot is the substrate.  A rule that transforms its enzyme instead is
  // off-spec for MM — the QSS derivation assumes a conserved enzyme — but
  // BNG2 writes the XML for it and puts the factor there, so honour it.  If
  // BOTH are transformed the scalar is a product of the two patterns' factors
  // and cannot be split; the substrate is the better guess and is what the
  // canonical shape needs.  (cf. lanl/bngsim#281, about NFsim over-counting a
  // symmetric CONTEXT match — a separate defect RM does not share since #33.)
  if (rule.rate_law.type == RateLawType::MM) {
    if (rule.molecularity != 2)
      return 0;
    bool const sym_on_enzyme = rs.per_complex_a && !rs.per_complex_b;
    double const S = a_used * (sym_on_enzyme ? 1.0 : rule.symmetry_factor);
    double const E = b_used * (sym_on_enzyme ? rule.symmetry_factor : 1.0);
    if (S <= 0 || E <= 0)
      return 0;
    double const kcat = rule.rate_law.mm_kcat;
    double const Km = rule.rate_law.mm_Km;

    // Km <= 0 is outside the law as written (issue #46).
    //
    // Km == 0 is a removable singularity, not a zero.  With Km = 0,
    // sFree = max(S-E, 0), so for S > E the law already reads kcat*E, while
    // for S <= E it reads 0/0 — and the limit there is NOT zero:
    //
    //   sFree -> Km*S/(E-S)  as Km -> 0+   =>   a -> kcat*S
    //
    // i.e. a = kcat*min(S,E) on the whole Km = 0 line, which is the physical
    // reading (binding infinitely tight: every substrate molecule is bound,
    // so turnover is substrate-limited when the enzyme is in excess and
    // enzyme-limited otherwise).  Returning 0 instead left the rule silently
    // inert, and froze a Km = 0 model that started at S > E the moment its
    // substrate decayed to S == E.
    //
    // Km < 0 has no reading at all — the discriminant can go negative, and
    // where it does not the expression yields a finite but meaningless rate.
    // Answer NaN, which set_rule_propensity refuses, naming Km (issue #147);
    // a Km negative at load is refused there.
    if (Km <= 0) {
      if (Km < 0)
        return std::numeric_limits<double>::quiet_NaN();
      return kcat * std::min(S, E);
    }

    // sFree is the positive root of sFree^2 + (Km + E - S)*sFree - Km*S = 0.
    // Taking it as 0.5*(diff + sqrt(diff^2 + 4*Km*S)) cancels catastrophically
    // when diff < 0 — the regime Km*S << (E - S)^2, i.e. exactly the approach
    // to the Km = 0 limit above.  Measured on S=100, E=200, kcat=1, where the
    // limit is 100: the naive form reads 100.093 at Km=1e-12, 117.392 at
    // 1e-14, and 0 from ~1e-15 down.  The conjugate form
    // 2*Km*S/(q - diff) is algebraically identical (their product of factors
    // is q^2 - diff^2 = 4*Km*S) and adds like-signed quantities, so it holds
    // the limit exactly.  diff >= 0 keeps the direct form, which is the
    // well-conditioned branch there and stays finite as Km -> 0.
    double const diff = S - Km - E;
    double const q = std::sqrt((diff * diff) + (4.0 * Km * S));
    double const sFree = (diff >= 0) ? (0.5 * (diff + q)) : ((2.0 * Km * S) / (q - diff));
    if (Km + sFree <= 0)
      return 0;
    return kcat * sFree * E / (Km + sFree);
  }

  // totalrate="1": the rate function already returns the total propensity
  // (e.g., kf * Observable), so don't multiply by population counts.
  // However, if any reactant population is zero, propensity must be zero
  // (matching NFsim's FunctionalRxnClass / BasicRxnClass behavior).
  if (rule.rate_law.is_total_rate) {
    if (rule.molecularity <= 1) {
      if (a_used <= 0)
        return 0;
    } else {
      if (a_used <= 0 || b_used <= 0)
        return 0;
    }
    return rate;
  }

  if (rule.molecularity <= 1) {
    // Unimolecular: multiply by symmetry_factor to correct for identical-
    // molecule permutations in multi-molecule patterns (e.g., M(a!1).M(a!1)
    // has 2 seed embeddings per dimer; sf=0.5 gives propensity = rate per dimer).
    return a_used * rate * rule.symmetry_factor;
  }

  // Bimolecular — apply corrections to the per-pattern totals.
  double const a_eff = a_used;
  double const b_eff = b_used;
  if (!rule.same_components) {
    // Heterodimer: A+B of different types, A+A with different bond-target
    // component names, or a bond made inside one reactant pattern (which
    // the loader keeps off the same-site branch below; issue #215).  The
    // factor is BNG2's: 0.5, for one, on a symmetric pattern whose bond is
    // made inside it, as `A(a).A(a) + C()`.  The sampler rejects a pair
    // with mol_a == mol_b, and a pair in one complex, as a null event, so
    // the realized rate is the one over pairs in different complexes:
    // N(N-1)*k for A(a) + A(b) on N free A(a,b).
    return (a_eff * b_eff) * rate * rule.symmetry_factor;
  } // Same type, same bond-target component (A+A on one site).  The sampler
  // draws reactant 1 by count_a and reactant 2 by count_b, takes one of each
  // molecule's matches, and redraws until the two molecules differ: it draws
  // every ordered pair of matches on two distinct molecules with equal
  // weight, and fires those in different complexes; a pair in one complex is
  // a null event.  The propensity counts the pairs drawn, `a·b − Σ count_a(m)·
  // count_b(m)`, times BNG2's symmetry_factor, which is 0.5 when the rule
  // is symmetric under swapping its reactants (the two orders of a pair are
  // one reaction) and 1 otherwise (they are two).  The old form priced the
  // pairs from per-molecule binding-site classes with a fixed 1/2 on the
  // pairs of sites that match both patterns, which ran every factor-1 rule
  // with such pairs at up to half rate, and disagreed with the sampler
  // wherever a molecule's matches outnumber its binding sites (issue #215).
  // Taking the self-pairs off here rather than as null events saves SSA
  // cycles at small N.
  return ((a_eff * b_eff) - (rs.self_pair_total / (ca * cb))) * rate * rule.symmetry_factor;
}

// ===========================================================================
// Shared component analysis for bimolecular overcounting
// ===========================================================================

// For a bimolecular rule, determine which binding sites on a molecule
// match reactant pattern A only, B only, or both.
// The "binding site" is the component that gets bound by the AddBond operation.
void compute_shared_components(const AgentPool& pool, int mol_id, const Rule& rule,
                               const Model& model, int seed_mol_a,
                               int seed_mol_b, // pattern molecule indices for each reactant
                               int bind_comp_local_a,
                               int bind_comp_local_b, // local comp idx in the BIND molecule
                               int bind_mol_a,
                               int bind_mol_b, // pattern molecule index where AddBond occurs
                               double& out_a_only, double& out_b_only, double& out_ab_both) {

  // Get all embeddings of seed_mol_a in this molecule
  auto& pm_a = rule.reactant_pattern.molecules[seed_mol_a];
  std::vector<std::vector<int>> embs_a;
  count_embeddings_single(pool, mol_id, pm_a, model, &embs_a);

  // If the binding site is on a non-seed molecule in a multi-molecule
  // reactant pattern, the bind_comp_local index refers to a different
  // molecule's component layout.  In that case, each multi-mol embedding
  // uniquely determines one binding site on the partner molecule.  We can't
  // resolve it via the seed embedding alone, but we know that each valid
  // seed match maps 1:1 to a binding site.  Use synthetic site indices.
  bool const bind_on_nonseed_a = (bind_mol_a != seed_mol_a);
  bool const bind_on_nonseed_b = (bind_mol_b != seed_mol_b);

  // Collect binding sites from A embeddings
  std::unordered_set<int> sites_a;
  if (bind_on_nonseed_a) {
    // Each embedding contributes a unique binding site (use embedding index
    // shifted by a large offset to avoid collisions with B's real indices)
    for (int i = 0; i < static_cast<int>(embs_a.size()); ++i)
      sites_a.insert(i + 1000000);
  } else {
    for (auto& emb : embs_a) {
      if (bind_comp_local_a >= 0 && bind_comp_local_a < static_cast<int>(emb.size()))
        sites_a.insert(emb[bind_comp_local_a]);
    }
  }

  // Get all embeddings of seed_mol_b in this molecule
  auto& pm_b = rule.reactant_pattern.molecules[seed_mol_b];
  std::vector<std::vector<int>> embs_b;
  count_embeddings_single(pool, mol_id, pm_b, model, &embs_b);

  // Collect binding sites from B embeddings
  std::unordered_set<int> sites_b;
  if (bind_on_nonseed_b) {
    for (int i = 0; i < static_cast<int>(embs_b.size()); ++i)
      sites_b.insert(i + 1000000);
  } else {
    for (auto& emb : embs_b) {
      if (bind_comp_local_b >= 0 && bind_comp_local_b < static_cast<int>(emb.size()))
        sites_b.insert(emb[bind_comp_local_b]);
    }
  }

  // Compute intersection
  double both = 0;
  if (bind_on_nonseed_a && bind_on_nonseed_b) {
    // Both binding sites on non-seed molecules.  For symmetric patterns
    // (same structure), every embedding of A maps to the same partner as B.
    // All overlap: both = min(|sites_a|, |sites_b|).
    both = std::min(static_cast<double>(sites_a.size()), static_cast<double>(sites_b.size()));
  } else {
    for (int const s : sites_a)
      if (sites_b.count(s))
        ++both;
  }

  out_a_only = static_cast<double>(sites_a.size()) - both;
  out_b_only = static_cast<double>(sites_b.size()) - both;
  out_ab_both = both;
}

// ===========================================================================
// Engine implementation
// ===========================================================================

// First and one-past-last pattern molecule of slot 0 (A) or 1 (B) on the
// two-slot path.  The slot's seed is RuleState::seed_pat_a/_b, which need
// not be its first molecule (issue #88).
int slot_begin(const Rule& rule, int slot) {
  if (slot == 0)
    return rule.reactant_pattern_starts.empty() ? 0 : rule.reactant_pattern_starts[0];
  return (rule.reactant_pattern_starts.size() > 1) ? rule.reactant_pattern_starts[1] : -1;
}
int slot_end(const Rule& rule, int slot) {
  if (slot == 0 && rule.reactant_pattern_starts.size() > 1)
    return rule.reactant_pattern_starts[1];
  return static_cast<int>(rule.reactant_pattern.molecules.size());
}

// Determine the binding site local component indices for a bimolecular rule.
// Returns (seed_mol_a, bind_local_a, seed_mol_b, bind_local_b).
struct BindInfo {
  int seed_mol_a = -1;   // pattern molecule index for reactant A
  int bind_local_a = -1; // local component index of binding site in A's pattern molecule
  int seed_mol_b = -1;   // pattern molecule index for reactant B
  int bind_local_b = -1; // local component index of binding site in B's pattern molecule
};

BindInfo find_bind_info(const Rule& rule) {
  BindInfo bi;
  if (rule.molecularity < 2)
    return bi;
  if (rule.reactant_pattern_starts.size() < 2)
    return bi;

  int const rp1_start = rule.reactant_pattern_starts[0];
  int const rp2_start = rule.reactant_pattern_starts[1];

  for (auto& op : rule.operations) {
    if (op.type != OpType::AddBond)
      continue;
    if (op.comp_flat_a < 0 || op.comp_flat_b < 0)
      continue;

    // Map flat indices to (mol_idx, local_comp_idx)
    int const flat_a = op.comp_flat_a, flat_b = op.comp_flat_b;
    int base = 0;
    for (int mi = 0; mi < static_cast<int>(rule.reactant_pattern.molecules.size()); ++mi) {
      int const nc = static_cast<int>(rule.reactant_pattern.molecules[mi].components.size());
      if (flat_a >= base && flat_a < base + nc) {
        // Determine which reactant pattern this molecule belongs to
        if (mi >= rp2_start) {
          bi.seed_mol_b = mi;
          bi.bind_local_b = flat_a - base;
        } else {
          bi.seed_mol_a = mi;
          bi.bind_local_a = flat_a - base;
        }
      }
      if (flat_b >= base && flat_b < base + nc) {
        if (mi >= rp2_start) {
          bi.seed_mol_b = mi;
          bi.bind_local_b = flat_b - base;
        } else {
          bi.seed_mol_a = mi;
          bi.bind_local_a = flat_b - base;
        }
      }
      base += nc;
    }
    break; // use first AddBond
  }

  // Default: seed molecules are first molecule of each reactant pattern
  if (bi.seed_mol_a < 0)
    bi.seed_mol_a = rp1_start;
  if (bi.seed_mol_b < 0)
    bi.seed_mol_b = rp2_start;

  return bi;
}

// Ways from the image of a pattern molecule back to the seed the pattern is
// counted from, over the bonds of the pattern (issue #135): the steps of
// `parent`, then `last`.  Patterns that agree on a route share it, whatever
// else they ask for, and so do the first steps of two routes that part later.
class SeedRoutes {
public:
  struct Step {
    std::vector<int> near; // the components the bond can leave by
    int type = -1;         // the molecule type it has to lead to
    std::vector<int> far;  // the components it can arrive at; empty for any
    bool operator==(const Step& o) const {
      return type == o.type && near == o.near && far == o.far;
    }
  };

  void clear() {
    routes_.clear();
    visit_ = 0;
  }

  // The route of `steps` from a molecule of `from_type`, made if there is none.
  int route_for(int from_type, const std::vector<Step>& steps) {
    int route = -1;
    for (const auto& step : steps) {
      int next = route + 1;
      while (next < static_cast<int>(routes_.size()) &&
             (routes_[next].from_type != from_type || routes_[next].parent != route ||
              !(routes_[next].last == step)))
        ++next;
      if (next == static_cast<int>(routes_.size())) {
        Route r;
        r.from_type = from_type;
        r.parent = route;
        r.last = step;
        routes_.push_back(std::move(r));
      }
      route = next;
    }
    return route;
  }

  // To be called for each molecule before its routes are looked up.
  void next_molecule() { ++visit_; }

  // The molecules `route` leads to from `mid`, over the bonds there are now.
  // Worked out once per molecule and route.
  const std::vector<int>& seeds_from(const AgentPool& pool, int route, int mid) {
    Route& r = routes_[route];
    if (r.visit == visit_)
      return r.seeds;
    r.visit = visit_;
    r.seeds.clear();
    if (r.parent < 0)
      add_step(pool, r.last, mid, r.seeds);
    else
      for (int const m : seeds_from(pool, r.parent, mid))
        add_step(pool, r.last, m, r.seeds);
    return r.seeds;
  }

private:
  struct Route {
    int from_type = -1;
    int parent = -1; // always an earlier one; -1 for none
    Step last;
    // The seeds found for the molecule of visit `visit` (seeds_from).
    uint64_t visit = 0;
    std::vector<int> seeds;
  };

  // Add to `out` the molecules one step of a route leads to from `mid`.
  static void add_step(const AgentPool& pool, const Step& step, int mid, std::vector<int>& out) {
    const auto& comps = pool.molecule(mid).comp_ids;
    for (int const ci : step.near) {
      int const partner = pool.component(comps[ci]).bond_partner;
      if (partner < 0)
        continue;
      int const far = pool.mol_of_comp(partner);
      const auto& far_mol = pool.molecule(far);
      if (far_mol.type_index != step.type)
        continue;
      if (!step.far.empty() && std::none_of(step.far.begin(), step.far.end(), [&](int fc) {
            return far_mol.comp_ids[fc] == partner;
          }))
        continue;
      if (std::find(out.begin(), out.end(), far) == out.end())
        out.push_back(far);
    }
  }

  std::vector<Route> routes_;
  uint64_t visit_ = 0;
};

// Match info for a fired reaction
struct ReactionMatch {
  std::vector<int> mol_ids;  // pattern mol idx -> actual mol_id
  std::vector<int> comp_ids; // flat pattern comp idx -> actual comp_id
};

// Lay complete embedding `e` of `si` down in `m` over pattern molecules
// [pat_start, pat_end): the molecule each pattern molecule landed on and the
// component each pattern component did.
void apply_slot_embedding(const AgentPool& pool, const Pattern& pat, int pat_start, int pat_end,
                          const SlotInstances& si, int e, ReactionMatch& m) {
  int flat = pat.flat_index(pat_start, 0);
  std::size_t site = static_cast<std::size_t>(e) * si.n_slot_sites;
  for (int p = pat_start; p < pat_end; ++p) {
    int const mol = si.mol(e, p);
    m.mol_ids[p] = mol;
    const auto& comp_ids = pool.molecule(mol).comp_ids;
    for (std::size_t ci = 0; ci < pat.molecules[p].components.size(); ++ci)
      m.comp_ids[flat++] = comp_ids[si.sites[site++]];
  }
}

// The sole engine -> canonical-labeler bridge (plan §4); defined far
// below, after the pattern-matching machinery.  Forward-declared here so
// Engine::Impl::cached_label_of (the cached-incremental label layer) can
// call it.
canonical::ComplexGraph extract_complex(const AgentPool& pool, const Model& model,
                                        const std::vector<int>& mol_ids);

// ---- Integrating a propensity that moves with the clock (issue #86) ----
//
// Between two events the pool is fixed, but a rate law that reads `time`
// still moves.  The next event is then at the τ where the integrated hazard
// ∫_t^τ a(s) ds reaches an Exp(1) draw E — the time-change theorem — and not
// at t + E/a(t).  Holding a(t) is exact only for a rate that does not move:
// one that reads 0 at t is held at 0 for good, and one that reads small at
// t is held small long after it has grown.
//
// The engine takes the integral over panels.  A panel samples the
// clock-driven propensity at the five Gauss-Lobatto nodes below and
// integrates the quartic through them, which is exact to degree 7.  Its
// difference from Simpson's rule on nodes 0, ½, 1 is Simpson's error, and a
// sixteenth of that is the error of Simpson on the halves, which is the
// level the step is controlled to.  The Lobatto gaps are incommensurate, so
// a rate periodic in some fraction of the panel cannot read as constant at
// every node, as it can on equally spaced ones.  This is the scheme bngsim's
// network SSA uses for the same job (`ssa_simulator.cpp`, "the continuous
// loop"), less the rate-rule integration and event triggers RM has no use
// for.
struct HazardPanel {
  static constexpr int kNodes = 5;

  // Nodes on [0, 1]: 0, ½ ∓ √(3/7)/2, ½, 1.
  double node[kNodes] = {};
  // Inverse Vandermonde matrix: the quartic's monomial coefficients are
  // vinv · (its values at the nodes).
  double vinv[kNodes][kNodes] = {};

  static const HazardPanel& get() {
    static const HazardPanel panel;
    return panel;
  }

  // Monomial coefficients of the quartic through `v` at the nodes.
  void fit(const double* v, double* c) const {
    for (int k = 0; k < kNodes; ++k) {
      c[k] = 0.0;
      for (int j = 0; j < kNodes; ++j)
        c[k] += vinv[k][j] * v[j];
    }
  }

  static double value(const double* c, double th) {
    double acc = 0.0;
    for (int k = kNodes - 1; k >= 0; --k)
      acc = (acc * th) + c[k];
    return acc;
  }

  // ∫_0^θ of the quartic, in units of the panel length.
  static double integral(const double* c, double th) {
    double acc = 0.0;
    for (int k = kNodes - 1; k >= 0; --k)
      acc = (acc * th) + (c[k] / (k + 1));
    return th * acc;
  }

  // The 5-point Lobatto rule and Simpson's on nodes 0, ½, 1, over a panel
  // of length `hh`.
  static double lobatto(const double* v, double hh) {
    return hh * (((v[0] + v[4]) / 20.0) + ((v[1] + v[3]) * 49.0 / 180.0) + (v[2] * 16.0 / 45.0));
  }
  static double simpson(const double* v, double hh) {
    return hh / 6.0 * (v[0] + (4.0 * v[2]) + v[4]);
  }

private:
  HazardPanel() {
    double const off = 0.5 * std::sqrt(3.0 / 7.0);
    node[0] = 0.0;
    node[1] = 0.5 - off;
    node[2] = 0.5;
    node[3] = 0.5 + off;
    node[4] = 1.0;
    // Gauss-Jordan on [V | I], partial pivoting; V[i][k] = node_i^k.
    double m[kNodes][2 * kNodes] = {};
    for (int i = 0; i < kNodes; ++i) {
      for (int k = 0; k < kNodes; ++k)
        m[i][k] = std::pow(node[i], k);
      m[i][kNodes + i] = 1.0;
    }
    for (int c = 0; c < kNodes; ++c) {
      int p = c;
      for (int r = c + 1; r < kNodes; ++r)
        if (std::fabs(m[r][c]) > std::fabs(m[p][c]))
          p = r;
      for (int k = 0; k < 2 * kNodes; ++k)
        std::swap(m[c][k], m[p][k]);
      double const d = m[c][c];
      for (int k = 0; k < 2 * kNodes; ++k)
        m[c][k] /= d;
      for (int r = 0; r < kNodes; ++r) {
        if (r == c)
          continue;
        double const f = m[r][c];
        for (int k = 0; k < 2 * kNodes; ++k)
          m[r][k] -= f * m[c][k];
      }
    }
    for (int i = 0; i < kNodes; ++i)
      for (int j = 0; j < kNodes; ++j)
        vinv[i][j] = m[i][kNodes + j];
  }
};

} // namespace

struct Engine::Impl {
  // Owned snapshot of the parsed model. Copied at Engine construction so
  // a running session is insulated from subsequent mutations on the
  // simulator side (parameter overrides, molecule limit, etc.) — those
  // take effect on the next initialize()/run(), not retroactively on
  // the active session.
  Model model;
  AgentPool pool;
  std::vector<RuleState> rule_states;
  std::vector<BindInfo> bind_infos; // per rule
  std::vector<double> obs_values;
  double total_propensity = 0;
  // The model's clock: what time(), a TFUN's time counter and the saved
  // state read.  Within run_ssa it is `clock_origin + clock_elapsed`, and
  // events are placed on the elapsed clock (issue #110); see set_elapsed.
  double current_time = 0;
  double clock_origin = 0;
  double clock_elapsed = 0;
  int64_t event_count = 0;
  int64_t null_event_count = 0;
  bool arrhenius_bound_warned_ = false;
  RecountAuditCadence<kRecountAudit> recount_audit_cadence_;
  int molecule_limit;
  double max_clock_step; // 0 for a thousandth of each call
  std::mt19937_64 rng;
  bool initialized = false;

  // Cached-incremental canonical-label layer (issue #9 §2 step 5, plan
  // decision #6).  Maps a live complex id to its last-computed canonical
  // BNGL label.  Lazy: an entry is (re)computed by cached_label_of only
  // when read while its id is dirty (pool.cxs_dirty_) or absent — the SSA
  // event loop never canonicalizes, it only sets dirty bits.  Cleared
  // wholesale on load_state.  No production consumer yet; today it is
  // populated and validated only by the decision-#6 self-check inside
  // enumerate_species (gated on kCanonicalCacheSelfCheck).
  std::unordered_map<int, std::string> cx_label_cache_;

  // Lazy canonical label for one live complex: returns the cached string
  // when valid, otherwise recanonicalizes from scratch, stores, and
  // clears the dirty bit.  This is the cached-incremental read primitive
  // (plan §3.2 step 5); partial scaling's species census (plan §7.2)
  // will be its first real consumer.  An absent id is treated as dirty
  // (a just-born complex has no entry yet).
  const std::string& cached_label_of(int cx_id) {
    // erase() both clears the dirty mark and reports whether it was set.
    bool const was_dirty = pool.cxs_dirty_.erase(cx_id) != 0;
    auto it = cx_label_cache_.find(cx_id);
    if (was_dirty || it == cx_label_cache_.end()) {
      std::string label = canonical::canonical_label(
          extract_complex(pool, model, pool.molecules_in_complex(cx_id)));
      if (it == cx_label_cache_.end())
        it = cx_label_cache_.emplace(cx_id, std::move(label)).first;
      else
        it->second = std::move(label);
    }
    return it->second;
  }

  // Type→rule index: for each molecule type, which rules reference it as
  // reactant A or B.  Built once in init_rule_states(), used by
  // incremental_update() to skip irrelevant rules.
  std::vector<std::vector<int>> type_to_rules; // type_index → rule indices
  std::vector<int> dynamic_synthesis_rules;    // synthesis rules with dynamic rates
  std::vector<int> dynamic_rate_rules;         // non-synthesis rules with dynamic rates (func/expr)
  // Local-rate rules whose function chain reads a moving global (issue
  // #38): rescanned in full when no affected molecule marks the change.
  // Empty for every model whose local rates are built from tagged
  // observables and constants alone.
  //
  // The rescan is gated on the dependency values actually moving (issue
  // #40).  "Reads a global" is a load-time property and stays true for the
  // whole run; "that global just moved" is the per-event question, and on
  // the common shape — a bare observable standing for a volume, a total or
  // a clock — the answer is no at every event of the run.  Each entry
  // caches the values read at its last rescan; when they all match, the
  // rule keeps the ordinary delta path, which is what a local rate over a
  // genuinely constant global would have taken all along.
  struct GlobalDepWatch {
    int rule_index = -1;
    bool always_dirty = false;  // reads `time`, or a dependency §8b could not name
    std::vector<int> obs_slots; // observable slots read at system scope
    std::vector<double> last;   // their values at the last rescan
    // False until the event loop's first rescan.  A rescan outside it does
    // not update `last`, so a call that changes the pool between runs has to
    // clear this: otherwise an event that brings the values back to `last`
    // keeps the rates of the values in between (issue #239).
    bool primed = false;
  };
  std::vector<GlobalDepWatch> global_dep_local_rules;
  // Rules whose propensity can move with the clock alone (issue #86; see
  // RateLaw::rate_tracks_time).  Empty for every model whose rates do not
  // read `time`, and then the SSA loop is the plain direct method, bit for
  // bit.  When it is not, run_ssa places each event by integrating these
  // rules' propensity over time (next_clocked_event_time).
  std::vector<int> clock_rules;
  std::vector<char> is_clock_rule;   // [rule] -> 1 if in clock_rules
  bool clock_rules_affine = true;    // every one of them moves along a line
  double clock_hmax = 0.0;           // longest panel (see run_ssa)
  double clock_h = 0.0;              // the step the last accepted panel proposed
  std::vector<char> rule_needed_buf; // pre-allocated, reused each update
  int max_pattern_depth = 0;         // max pattern diameter across all rules

  SeedRoutes seed_routes; // of the rules' slots, for site_index

  // Site index (issues #134 and #135): for one molecule type, the indexed
  // rules (RuleState::site_indexed) with a pattern molecule of it, by the
  // components that pattern molecule reads.  The first four fields are for
  // the slots' seeds, and `far_*` for the other molecules of a slot, with the
  // route to the seed.  Every list is ascending by rule and has no repeats.
  struct TypeSiteIndex {
    struct Far {
      int rule;
      int route; // into seed_routes
      bool operator==(const Far& o) const { return rule == o.rule && route == o.route; }
    };
    std::vector<std::vector<int>> by_site; // [component] -> rules that read it
    uint64_t sites = 0;          // the first 64 components with an entry in either by_site
    std::vector<int> any_change; // rules whose pattern names no component: any change counts
    std::vector<int> all;        // every indexed rule seeded on the type
    std::vector<std::vector<Far>> far_by_site;
    std::vector<Far> far_all;
  };
  std::vector<TypeSiteIndex> site_index; // [type], from build_site_index
  // Which rows the present event can have moved: [rule] -> molecules, and the
  // rules whose list is not empty.  In the order of the affected set, or by
  // ascending id for a rule with a multi-molecule slot.
  // Filled by collect_rows_to_refresh.
  std::vector<std::vector<int>> rows_to_refresh;
  std::vector<int> rules_with_rows;
  // Scratch of incremental_update: the molecules a local rate may have moved
  // for, and the molecule types it has met.
  MolSet local_mols_;
  std::vector<char> type_seen_;
  // [molecule] == row_mark: its row is in the list mark_rows was last given.
  std::vector<uint64_t> row_marks;
  uint64_t row_mark = 0;

  // Per-rule event counting for diagnostics
  std::vector<uint64_t> rule_fire_counts;

  // Per-rule count of per-instance local-rate evaluations (evaluate_local_rate
  // and evaluate_local_rate_b) since the rule states were last built, for
  // the RM_PRINT_TIMING report.  An event should reprice only the instances it
  // touched.  A count that grows by the rule's instance count per event is
  // the rule being rescanned in full, which is what a local rate tagged `t`
  // cost while the loader read that tag as the clock.
  std::vector<uint64_t> rule_local_rate_evals;

  // What select_reactants draws from, for a rule's two slots, refilled each time.
  SlotInstances slot_instances_a_;
  SlotInstances slot_instances_b_;

  // SSA loop timing instrumentation (cumulative seconds).  All but
  // timing_wall stay 0 unless a report will print them (see run_ssa).
  //   timing_sample : select_reactants (pick a rule's reactants)
  //   timing_select : currently unused
  //   timing_fire   : fire_rule body + pre-fire constraint checks on
  //                   events that reach fire_rule
  //   timing_obs    : incremental observable update after each event
  //   timing_update : incremental_update (propensity recompute)
  //   timing_record : compute_observables + record at sample points
  //                   (wall clock that would otherwise be unattributed)
  //   timing_wall   : true wall clock for the whole SSA loop, for
  //                   an accounting check against the sum of the
  //                   per-phase timers
  double timing_sample = 0, timing_select = 0, timing_fire = 0;
  double timing_obs = 0, timing_update = 0;
  double timing_record = 0, timing_wall = 0;

  // fire_rule / incremental_update / record_at profile counters.  Struct
  // definitions live in engine_profile.hpp (along with their report_*()
  // bodies); the instances here are populated by the gated `if constexpr`
  // increment sites scattered through this file.
  FireRuleProfile fire_profile_;
  IncrUpdateProfile incr_profile_;
  RecordAtProfile rap_profile_;

  // The per-molecule sample of incr_profile_.  incremental_update decides
  // which rows are timed; refresh_mol_row and compute_mol_row time their own
  // phases of one, each from the mark the phase before it left.  Unused
  // unless kIncrUpdateProfile is on.
  using iup_clock = std::chrono::steady_clock;
  bool incr_mid_sampled_ = false;
  iup_clock::time_point incr_mid_mark_;
  static uint64_t iup_dns(iup_clock::time_point a, iup_clock::time_point b) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  }

  // Precomputed: indices into model.observables of every observable that
  // some local function evaluates at its tag — the union across functions.
  // These are the slots evaluate_local_factor overrides with a per-molecule
  // value.  Bare (global) observables of a local function are NOT here:
  // they keep their system-wide value (issue #38).
  std::vector<int> local_obs_indices;
  // Set only when the union above is ambiguous — some local function reads
  // an observable at global scope that another localizes.  A single slot
  // then cannot serve both, so evaluate_local_factor switches from one
  // override for the whole chain to a per-function re-scope.  False for
  // every model that does not mix the two scopings, which keeps the common
  // path exactly as it was.
  bool local_obs_scope_conflict_ = false;
  // Per function (indexed like model.functions), a mask over
  // local_obs_indices: 1 where that function localizes the observable, 0
  // where it reads it globally.  Populated only when
  // local_obs_scope_conflict_.
  std::vector<std::vector<char>> fn_local_obs_mask_;
  // Precomputed: whether any rule uses local rates
  bool have_local_rules_ = false;
  // Precomputed: whether any rule has disjoint multi-mol patterns
  bool any_needs_complex_expansion_ = false;
  // Per molecule type: the components whose state change, on a molecule
  // the event changed, expands the event to whole complexes (bit ci for
  // component ci; all bits for a type with more than 64 components, which
  // then expands on any change the event makes to such a molecule --
  // mark_comp marks every bit for a component past the 64th).  Set for the
  // pieces of a disjoint slot that its seed's bonds do not reach and that
  // test a state: such a piece can sit anywhere in the seed's complex
  // (issue #216).
  std::vector<uint64_t> cx_state_mask_;
  // Reusable cache for local rate values (persists bucket storage across steps)
  std::unordered_map<int, double> local_rate_cache;
  // Companion cache for the FunctionProduct B-side factor (f2), keyed by
  // complex id.  Kept separate from local_rate_cache because the A- and
  // B-side factors are distinct functions over the same complex ids.
  std::unordered_map<int, double> local_rate_cache_b;

  // How many matches of a SlotProduct's `rest` each complex holds, by slot and
  // by the first molecule the pool lists for the complex.  An entry stands
  // while its `epoch` is rest_epoch_: for one rule, over an unchanged pool.
  struct RestCount {
    uint64_t epoch = 0;
    int count = 0;
  };
  std::vector<RestCount> rest_counts_[2];
  uint64_t rest_epoch_ = 1;

  // Per-event record of which components of which molecules were mutated by
  // the current firing.  Populated by fire_rule for each StateChange /
  // AddBond / DeleteBond op, and with every bit for a new molecule; valid
  // for one fire_rule invocation and disambiguated across events by an
  // epoch counter that advances per firing.  collect_rows_to_refresh looks
  // the changed components up in the site index.  A mol whose
  // mask_epoch[mid] != current has an effective change_mask of zero ("not
  // directly mutated this event") — typically a BFS-expanded neighbor — and
  // no indexed rule refreshes it.
  std::vector<uint64_t> event_mol_change_mask;
  std::vector<uint64_t> event_mol_change_epoch;
  uint64_t event_epoch = 0;
  // The same record for molecules with more components than the mask has bits:
  // (molecule, component), or component -1 for a new molecule.
  std::vector<std::pair<int, int>> event_wide_changes;

  // The live copies of each Fixed species (issue #217), so that the clamp
  // costs an event what the event touched and not the species' population.
  // `mids` holds one Fixed species' copies in no particular order.  `owner`
  // and `pos`, by molecule id, say which list a molecule is in (-1: none) and
  // where, so that one leaves by swap-with-back.  A molecule is in one list at
  // most: the loader refuses two Fixed species of one molecule type.
  //
  // `current` is false until the first event of a session, and after any
  // change of the pool from outside the event loop.  The next event then
  // builds the lists from the pool.
  struct FixedCopies {
    bool current = false;
    std::vector<std::vector<int>> mids; // by Fixed species
    std::vector<int> of_type;           // molecule type -> Fixed species, or -1
    std::vector<int> owner;
    std::vector<int> pos;

    void add(int fi, int mid) {
      if (mid >= static_cast<int>(owner.size())) {
        std::size_t const n = std::max<std::size_t>(mid + 1, 2 * owner.size());
        owner.resize(n, -1);
        pos.resize(n, -1);
      }
      owner[mid] = fi;
      pos[mid] = static_cast<int>(mids[fi].size());
      mids[fi].push_back(mid);
    }
    int owner_of(int mid) const { return mid < static_cast<int>(owner.size()) ? owner[mid] : -1; }
    void remove(int mid) {
      auto& list = mids[owner[mid]];
      int const moved = list.back();
      list[pos[mid]] = moved;
      pos[moved] = pos[mid];
      list.pop_back();
      owner[mid] = -1;
      pos[mid] = -1;
    }
  };
  FixedCopies fixed_copies_;

  // Event trace (issue #177); inert unless kEventTrace and RM_EVENT_TRACE.
  detail::EventTrace event_trace_;
  std::vector<uint32_t> event_trace_rule_flags_;
  int64_t event_trace_null_base_ = 0;

  // Scratch for product_constraints_hold, kept between events so that each
  // copy reuses the last one's buffers: the post-event graph, and each pool
  // molecule's place in it (an index, or kPostDeleted), valid where
  // post_stamp holds the current post_epoch; then the pool molecules copied,
  // the complexes they came from, the bonds the rule breaks (as ordered
  // pairs of components), and the molecules it adds (product-pattern
  // molecule, post molecule).  A rule names a handful of each, so the last
  // three are searched linearly.
  static constexpr int kPostDeleted = -2;
  mutable PostGraph post_graph{model};
  mutable std::vector<int> post_index;
  mutable std::vector<uint64_t> post_stamp;
  mutable uint64_t post_epoch = 0;
  mutable std::vector<int> post_kept;
  mutable std::vector<int> post_cx;
  mutable std::vector<std::pair<int, int>> post_broken;
  mutable std::vector<std::pair<int, int>> post_added;

  // Incremental observable tracking.  Originally molecules-only, extended
  // to Species observables in the record_at Step 2 sprint.
  //
  // For every tracked Molecules observable, obs_mol_contrib[oi][mid]
  // holds the per-mol contribution summed over the observable's
  // patterns, which is what the observable's value is a sum of.  Species
  // observables cannot fold their patterns together — see
  // obs_species_pat_contrib below — so they leave this row empty and
  // aggregate per pattern, per complex, applying that pattern's quantity
  // predicate and flushing dirty complexes at sample time.
  std::vector<std::vector<double>> obs_mol_contrib;
  std::vector<int> rate_dep_obs_indices; // rate-dependent obs the tracker
                                         // cannot take, for
                                         // compute_rate_dependent_observables
  bool use_incremental_obs = false;

  // Species-path state (populated only for Species-tracked obs).
  // incr_tracked_obs_indices is the union of Molecules-tracked and
  // Species-tracked observables; incr_obs_is_species[oi] distinguishes
  // them.
  std::vector<int> incr_tracked_obs_indices;
  std::vector<char> incr_obs_is_species; // size = model.observables.size()
  std::vector<char> incr_obs_is_tracked; // 1 if either path; size = model.observables.size()
  // Trivial-pattern flag, per tracked obs and per pattern: a pattern of
  // exactly one molecule with no components and no bonds — `R()`, `L()`,
  // etc.  For these the per-mid contribution is 1 for any active
  // type-matching mol and doesn't depend on state or bonds, so the
  // per-event recompute can skip the count_multi_molecule_embeddings
  // call.  Dirty-cx marking still fires for Species trivials so bond-op
  // cx changes are seen.  Indexed [oi][pi]; empty for untracked obs.
  std::vector<std::vector<char>> incr_obs_pat_trivial;

  // Per Species-tracked obs: per-complex aggregate + passes cache, both
  // split per pattern, plus one dirty set shared by the obs's patterns.
  // Indexed [oi][pi] (sparse — non-tracked obs slots hold empty vectors).
  //
  // Per-pattern rather than per-obs because that is what the full walk in
  // `evaluate_observable` does: it re-walks the pool once per pattern and
  // adds 1 for every complex that pattern passes on its own, so a complex
  // matched by two patterns of the same observable counts twice.  Folding
  // the patterns into one tally per complex would collapse those two into
  // one, and would also have to invent a rule for composing two patterns'
  // quantity relations — `species_quantity_passes` is defined per pattern.
  //
  // Both maps hold only the complexes a pattern matches.  A pattern whose
  // relation a count of zero satisfies (`R()<1`, issue #218) passes on
  // every other complex too, so its term in the observable is its passing
  // matched complexes plus the pool's complexes it does not match:
  // `pool.complexes().size() - obs_cx_match_count[oi][pi].size()`.
  // `obs_species_matched_value[oi]` is the first part summed over the
  // patterns, and `obs_species_pat_zero[oi][pi]` marks the patterns that
  // add the second; species_tracked_value() puts the two together.
  std::vector<std::vector<std::unordered_map<int, int>>> obs_cx_match_count;
  std::vector<std::vector<std::unordered_map<int, char>>> obs_cx_passed;
  std::vector<std::unordered_set<int>> obs_dirty_cx;
  std::vector<double> obs_species_matched_value;
  std::vector<std::vector<char>> obs_species_pat_zero;

  // Per Species-tracked obs: per-pattern per-molecule contribution,
  // indexed [oi][pi][mid].  The Molecules path sums a molecule's
  // contribution across patterns into `obs_mol_contrib` because that sum
  // is the observable; the Species path cannot, because each pattern
  // needs its own per-complex tally.  Species obs therefore leave
  // `obs_mol_contrib[oi]` empty and use this instead, so a one-pattern
  // Species obs costs exactly what it did before the split.
  std::vector<std::vector<std::vector<double>>> obs_species_pat_contrib;

  // Per-mid snapshot of the last-seen complex id across all Species-
  // tracked obs.  Populated/updated whenever a mid is touched by an
  // event.  Used to dirty both the old and new cx when a bond op moves
  // mid between complexes.  -1 means "no snapshot yet" (mid has not been
  // touched since init); at init we seed this with pool.complex_of(mid)
  // for every mid of a type referenced by a tracked Species obs.
  std::vector<int> species_mid_prev_cx;
  bool species_incr_any_tracked = false;
  // True when at least one Species-tracked obs is read by a rate law
  // (issue #79).  Such an obs has to be flushed after every event, not
  // only at sample time, because a dynamic rate law reads obs_values on
  // the very next propensity recompute.  Off for the common case, where
  // the flush stays once per sample.
  bool species_incr_rate_dep = false;

  // Scratch for the Species full-walk in evaluate_observable: a
  // generation stamp per molecule id marking "the complex this molecule
  // belongs to has already been counted for the pattern in flight".
  // Molecule ids are dense, so this replaces a per-call
  // unordered_set<int> of complex ids — see the comment at the use site.
  std::vector<uint64_t> obs_walk_cx_stamp;
  uint64_t obs_walk_cx_gen = 0;
  // One-element stand-in for the member list of a singleton complex, so
  // the walk's inner loop stays a single code path.
  std::vector<int> obs_walk_singleton_scratch{-1};

  // Max pattern diameter across the tracked obs the site index leaves out,
  // the only ones the BFS serves (issue #173).  Determines the BFS
  // depth required for incremental contrib updates: a bond/state
  // change on mol X can alter contrib(Y) only when Y is within
  // obs_max_depth bond-hops of X.  Rule BFS (fire_rule) uses its own
  // rule_max_pattern_depth — when obs_max_depth exceeds that, we need
  // to expand `affected` further before recomputing per-mid contribs.
  int obs_max_pattern_depth = 0;

  // Tracked observables with a pattern its own bonds do not join, such as
  // `E(s~1).E(s~0)`, flagged by observable index.  Its other pieces can sit
  // any number of bonds from the seed, so no depth bounds what an event can
  // change: they are recounted over whole complexes (issue #237).
  //
  // One a rate reads (kEachEvent) is recounted after every event that changed
  // a bond or a component obs_cx_state_mask_ flags, cx_state_mask_'s
  // counterpart for these patterns.  On one large complex that costs the
  // square of its size an event, so one no rate reads (kEachSample) waits for
  // the next sample: obs_deferred_mols_ gathers the molecules events touched,
  // and their complexes are recounted once.
  enum class ObsSpan : char { kNone, kEachEvent, kEachSample };
  std::vector<ObsSpan> obs_span_;
  bool any_obs_each_event_ = false;
  bool any_obs_each_sample_ = false;
  std::vector<uint64_t> obs_cx_state_mask_;
  MolSet obs_deferred_mols_;
  // Scratch of incremental_update_observables and recount_deferred_observables.
  MolSet obs_reach_;
  MolSet obs_complexes_;

  // The site index of the observables (issues #172 and #173), the rules' of
  // issues #134 and #135 applied to them.  What a molecule contributes to a
  // pattern depends on the components the pattern names, on the molecule and
  // on those the pattern's bonds lead to from it.  So
  // refresh_indexed_observables recounts just the rows a changed component
  // can have moved: the changed molecule's own, and those of the molecules a
  // route leads back to.  An observable with a pattern its own bonds do not
  // join, or a molecule type of more than 64 components, is not indexed, and
  // is recounted over every molecule it is handed, as recount_tracked_obs
  // does.  Built by build_obs_site_index.
  struct ObsRow {
    int oi;
    int pi;     // -1 for a Molecules observable, whose row sums its patterns
    bool multi; // it reads a pattern of two or more molecules
  };
  struct TypeObsIndex {
    struct Far {
      int row;
      int route; // into obs_routes_
      bool operator==(const Far& o) const { return row == o.row && route == o.route; }
    };
    std::vector<std::vector<int>> by_site; // [component] -> obs_rows_ that read it
    uint64_t sites = 0;                    // the components with a row in by_site
    std::vector<int> all;                  // every row seeded on the type
    // The same for the pattern molecules that are not the seed, with the
    // route to it.
    std::vector<std::vector<Far>> far_by_site;
    std::vector<Far> far_all;
  };
  SeedRoutes obs_routes_;
  // The (row, molecule) pairs this event may have moved of the `multi` rows,
  // which several changed molecules can lead to.
  std::vector<std::pair<int, int>> obs_multi_rows_;
  std::vector<ObsRow> obs_rows_;
  std::vector<TypeObsIndex> obs_site_index_; // [type]
  std::vector<char> obs_indexed_;            // [observable]
  std::vector<int> obs_indexed_species_;     // the indexed ones on the Species path
  // The last visit that refreshed each of obs_rows_, so that a row two
  // changed components lead to is refreshed once.
  std::vector<uint64_t> obs_row_visit_;
  uint64_t obs_visit_ = 0;
  int obs_rows_sized_ = 0; // the molecule slots the indexed tables have room for

  // Per-(tracked-obs, pattern) FastMatchSlot for the 2-mol-1-bond-fc
  // specialization on the obs-tracking path.  obs_pat_fm[oi][pi].enabled
  // is true iff patterns[pi] matches the 2-mol-1-bond eligibility
  // template (same template as the rule-side P6 fast path).  Indexed by
  // observable index; inner vector size matches obs.patterns.size() when
  // the obs is tracked, else empty.
  std::vector<std::vector<FastMatchSlot>> obs_pat_fm;

  // Observables-bucket profile counters (incremental_update_observables +
  // flush_species_incr_observables) and select_reactants per-path
  // counters.  Both struct definitions live in engine_profile.hpp.
  ObsIncrProfile obs_incr_profile_;
  SrProfile sr_profile_;
  ExprEvalProfile expr_eval_profile_;
  // issue #10 spike state.  Per (observable, scope-id) key: the last
  // computed value and the event epoch it was computed in.  Lets
  // evaluate_observable_on classify each call as a fresh compute, an
  // intra-event repeat (per-event memoization would catch it), or a
  // cross-event repeat whose value happens to be unchanged (only a
  // persistent incremental tracker would catch it).  Touched only under
  // `if constexpr (kExprEvalProfile)`, so it stays empty in normal builds.
  struct EooSpikeRec {
    double value;
    uint64_t epoch;
  };
  std::unordered_map<uint64_t, EooSpikeRec> eoo_spike_prev_;
  uint64_t eoo_spike_epoch_ = 0;
  // Per-Engine homes for the two profile structs whose call sites are
  // static free functions (count_multi_mol_fast / count_2mol_1bond_fc).
  // Threaded in by pointer so concurrent Engines on different threads
  // don't trample each other and per-Engine reports are exact.
  CountMultiProfile cm_profile_;
  CmmFcProfile cmm_fc_profile_;

  // Dynamic rate evaluation state.  `eval_vars_flat` holds variable
  // values in a fixed layout — params, then time, then observables,
  // then function values (with an extra slot per tfun function for
  // the `__tfun_NAME__` magic name).  Every slot is bound by address
  // into `expr_eval_` once at engine construction (init_eval_layout):
  // `eval_vars_flat` is sized exactly once and never reallocates, so
  // `&eval_vars_flat[slot]` is stable for the engine's lifetime.
  // Per-event evaluation just writes the live values into the slots
  // and calls `expr_eval_.evaluate(id)`.
  std::vector<double> eval_vars_flat;
  std::unordered_map<std::string, int> eval_layout_index;
  int eval_time_slot = -1;
  std::vector<int> eval_obs_slot;     // [obs_idx] -> slot
  std::vector<int> eval_gf_main_slot; // [func_idx] -> slot
  std::vector<int> eval_gf_tfun_slot; // [func_idx] -> slot, -1 if not tfun

  // ExprTk evaluator for every rate-law / global-function expression
  // in the model (issue #6 — replaces the hand-rolled AST evaluator).
  // `gf_expr_id_[func_idx]` is the compiled-expression id for that
  // global function, or -1 for a pure-TFUN function with no wrapper
  // expression (evaluate the table directly).  Rate laws are always
  // emitted by BNG2 as named global functions, so the engine never
  // compiles a per-rule inline expression.
  bngsim::ExprTkEvaluator expr_eval_;
  std::vector<int> gf_expr_id_;

  // Global (non-local) functions whose value is exposed to embedders via
  // Result::function_data and get_function_values().  Local functions are
  // excluded: they evaluate per-molecule and have no single global value.
  // `reactant_N()` placeholders are excluded for the same reason one step
  // further out — they have no value even at one molecule, only inside a
  // rule — and NFsim does not create a function for one at all, so a column
  // named after one would be RM inventing an output its reference does not
  // have.  `output_function_indices` indexes into model.functions; the names
  // are cached in declaration order to parallel Result::function_names.
  std::vector<int> output_function_indices;
  std::vector<std::string> output_function_names;

  // Stale-flag short-circuit for update_eval_vars.  `eval_vars_gen` is
  // bumped whenever the inputs to the rate-law layout change
  // (current_time advances, obs_values is mutated by compute_observables
  // / incremental_update_observables / compute_rate_dependent_observables).
  // `eval_vars_seen_gen` records the last gen the cached `eval_vars_flat`
  // was refreshed against; update_eval_vars short-circuits when the two
  // match.  Within one event's incremental_update there are typically
  // many evaluate_rate calls — pre-#17 they each rebuilt the full table
  // from scratch.  Parameters are hoisted out of the refresh loop
  // (init_eval_layout writes them once) so they don't participate.
  uint64_t eval_vars_gen = 1;
  uint64_t eval_vars_seen_gen = 0;

  // The order rebuild_eval_vars settles the function table in: each
  // function after every function it reads, and a TFUN after the function
  // that is its counter (issue #111).  Declaration order wherever that
  // already is one.  BNG2 does not promise it: its writeXML, in 2.9.3 and
  // 2.9.5 alike, moves only a function's direct references ahead of it, so
  // `a() = b()`, `b() = 2*c()`, `c() = k` comes out as b, a, c, and a tfun()
  // index is not a reference at all, since BNG2 parses the call as a
  // placeholder.
  std::vector<int> eval_settle_order_;

  // Eval-layout slots of the `reactant_N()` placeholders the model
  // declares, as (N, slot) pairs in declaration order (issue #59).  The
  // placeholder is an ordinary named slot — nothing else writes it, since
  // it has no expression to evaluate — so binding a rule's reactant counts
  // is a handful of stores into `eval_vars_flat` before the rate is
  // evaluated.  Empty for the overwhelming majority of models, which never
  // mention the construct.
  std::vector<std::pair<int, int>> eval_reactant_slots;

  // Which rule's counts a function should be evaluated against when the
  // whole function table is settled (rebuild_eval_vars).  A function that
  // reads a placeholder, directly or through other functions, has no value
  // outside a rule, so the settle pass binds a rule's counts first; -1 means
  // no rule reads the function.  A rule's own rate law is owned by that
  // rule, and a helper it reads on the way to a placeholder by the first
  // rule whose rate law reads it.  Rules share a function when a helper
  // serves two rate laws, or when two rules both name a function as their
  // whole rate law; the first owner wins and the settled value is that
  // rule's.  Only the reported value is affected: evaluate_rate always
  // binds the counts of the rule it was called for.
  std::vector<int> gf_reactant_owner_rule_;

  // Per function (indexed like model.functions): whether it reads a
  // `reactant_N()` placeholder, itself or through the functions it reads,
  // and the functions on that path — every function it reads, directly or
  // not, that reads a placeholder in turn, in settle order, the
  // placeholders themselves left out since nothing evaluates one.  A rate
  // law that reaches a placeholder through a helper, `2*g()` with
  // `g() = reactant_1()*k`, reads the helper's slot, and the slot holds
  // whichever rule's counts it was last evaluated against, so evaluate_rate
  // re-evaluates the chain against its own rule before the rate law
  // (issue #59).  Empty for every function of a model that does not use
  // the construct, and for a rate law that reads the placeholder directly.
  std::vector<char> gf_reads_reactant_;
  std::vector<std::vector<int>> gf_reactant_chain_;
  // Save buffer for the chain's settled values, so evaluating one rule's
  // rate leaves the table as the settle pass left it (see
  // evaluate_against_rule).  Sized once to the longest chain.
  std::vector<double> reactant_chain_save_;

  // Slot index for each LOCAL function, precomputed once so
  // evaluate_local_rate can save/restore its overrides without
  // walking model.functions on every per-mol call.
  std::vector<int> eval_local_fn_slots;

  // Save buffers used by evaluate_local_rate to restore the global
  // eval_vars_flat view after per-mol overrides.  Member-scoped so
  // we don't allocate on every per-mid call (size is stable once
  // local_obs_indices and eval_local_fn_slots are populated).
  std::vector<double> eval_local_obs_save_;
  std::vector<double> eval_local_fn_save_;
  // Companion buffer: the localized value of each local_obs_indices entry
  // at the molecule being evaluated.  Only read under
  // local_obs_scope_conflict_, where the slots are re-scoped per function
  // instead of once for the whole chain.
  std::vector<double> eval_local_obs_value_;

  // pool is initialized from `model` (the just-copied snapshot), not
  // from `m` — declaration order guarantees `model` is constructed
  // before `pool`, so AgentPool::model_ references the engine's own
  // copy and outlives the input reference.
  Impl(Model m, uint64_t seed, int mol_limit, double clock_step)
      : model(std::move(m)), pool(model), molecule_limit(mol_limit), max_clock_step(clock_step),
        rng(seed) {
    init_eval_layout();
  }

  // Build the flat variable layout for rate-law evaluation: assign every
  // parameter / time / observable / function / tfun-slot a slot index in
  // `eval_vars_flat`, bind each slot by address into `expr_eval_`, and
  // compile every global-function expression.  Runs once at engine
  // construction.  The simulator owns a separate ExprTk evaluator for the
  // parameter cascade (see resolve_cached in simulator.cpp).
  void init_eval_layout() {
    eval_layout_index.clear();
    int next = 0;

    for (auto& name : model.parameter_names_ordered)
      eval_layout_index[name] = next++;

    // The clock has a slot of its own, reached by the bare alias `t`.  A
    // model symbol of that name wins: emplace leaves a parameter's entry in
    // place, and an observable or function below overwrites the alias.  The
    // clock is not entered under `time` -- the call form `time()` reads it
    // through the evaluator, and so does a bare `time` that no model symbol
    // takes, which ExprTk calls as the zero-argument built-in (issue #87).
    eval_time_slot = next++;
    eval_layout_index.emplace("t", eval_time_slot);

    eval_obs_slot.assign(model.observables.size(), -1);
    for (int i = 0; i < static_cast<int>(model.observables.size()); ++i) {
      eval_obs_slot[i] = next;
      eval_layout_index[model.observables[i].name] = next++;
    }

    eval_gf_main_slot.assign(model.functions.size(), -1);
    eval_gf_tfun_slot.assign(model.functions.size(), -1);
    for (int i = 0; i < static_cast<int>(model.functions.size()); ++i) {
      auto& gf = model.functions[i];
      eval_gf_main_slot[i] = next;
      eval_layout_index[gf.name] = next++;
      if (gf.is_tfun) {
        eval_gf_tfun_slot[i] = next;
        eval_layout_index["__tfun_" + gf.name + "__"] = next++;
      }
    }

    eval_vars_flat.assign(next, 0.0);

    // Parameters are constant for the lifetime of the engine
    // (set_param is rejected during an active session and rebuilds the
    // engine on the next run), so write them into eval_vars_flat once
    // here instead of re-reading the map on every rate eval.
    for (int i = 0; i < static_cast<int>(model.parameter_names_ordered.size()); ++i) {
      eval_vars_flat[i] = model.function_parameters.at(model.parameter_names_ordered[i]);
    }

    // Bind every layout slot into the ExprTk evaluator by address.
    // `eval_vars_flat` is now sized for good and never reallocates, so
    // `&eval_vars_flat[slot]` is stable for the engine's lifetime.
    // The clock is the evaluator's zero-arg function `time()`, wired
    // straight to the live `current_time` member, and bare `t` when no
    // model symbol takes the name (rebuild_eval_vars keeps the time slot
    // equal to current_time).  A model symbol named `time` -- BNG2 accepts
    // an observable of that name -- is bound like any other: the evaluator
    // registers it under a mangled key and keeps `time()` the clock.
    expr_eval_.set_time_ptr(&current_time);
    for (auto& [name, slot] : eval_layout_index)
      expr_eval_.define_variable(name, &eval_vars_flat[slot]);

    // Compile every global-function / rate-law expression.  A TFUN function
    // with no expression has id -1 and is evaluated straight off the table.
    // An expression that fails to compile is a hard model error and
    // propagates out of construction, a TFUN function's included: up to
    // 3.15.0 that one ran as the bare table value, without the rest of its
    // expression and without an error (issue #263).
    gf_expr_id_.assign(model.functions.size(), -1);
    for (int i = 0; i < static_cast<int>(model.functions.size()); ++i) {
      auto& gf = model.functions[i];
      if (!gf.expression_text.empty())
        gf_expr_id_[i] = expr_eval_.compile(strip_layout_call_args(gf.expression_text));
    }

    // Settle order (eval_settle_order_): a depth-first walk in declaration
    // order, emitting each function after the functions it reads.  A cycle,
    // a function reading itself included, leaves some function reading a
    // value not yet settled, so it is a model error rather than a silently
    // lagged rate.  BNG2 writes the XML for one.
    int const nf = static_cast<int>(model.functions.size());
    std::vector<std::vector<int>> reads(nf);
    {
      for (int i = 0; i < nf; ++i) {
        const auto& gf = model.functions[i];
        for (const auto& tok : expr::collect_variables(gf.expression_text)) {
          auto const it = model.function_index.find(tok);
          if (it != model.function_index.end())
            reads[i].push_back(it->second);
        }
        if (gf.is_tfun && gf.tfun_counter_source == TfunCounterSource::Function) {
          auto const it = model.function_index.find(gf.tfun_counter_name);
          if (it != model.function_index.end())
            reads[i].push_back(it->second);
        }
      }
      enum class Visit { New, Open, Done };
      std::vector<Visit> visit(nf, Visit::New);
      eval_settle_order_.clear();
      eval_settle_order_.reserve(nf);
      auto settle = [&](int i, auto& self) -> void {
        if (visit[i] == Visit::Done)
          return;
        if (visit[i] == Visit::Open)
          throw std::runtime_error("function '" + model.functions[i].name +
                                   "' depends on itself, through the functions it reads or "
                                   "its table counter");
        visit[i] = Visit::Open;
        for (int const j : reads[i])
          self(j, self);
        visit[i] = Visit::Done;
        eval_settle_order_.push_back(i);
      };
      for (int i = 0; i < nf; ++i)
        settle(i, settle);
    }

    // Cache the global-function output list once: it depends only on the
    // model (which function entries have local arguments), never on run
    // state, so embedders see a stable name vector across runs.
    output_function_indices.clear();
    output_function_names.clear();
    for (int i = 0; i < static_cast<int>(model.functions.size()); ++i) {
      if (!model.functions[i].is_local() && model.functions[i].reactant_count_index == 0) {
        output_function_indices.push_back(i);
        output_function_names.push_back(model.functions[i].name);
      }
    }

    // In settle order, since evaluate_local_factor re-evaluates the local
    // chain sequentially from this list.
    eval_local_fn_slots.clear();
    for (int const i : eval_settle_order_) {
      if (model.functions[i].is_local() && gf_expr_id_[i] >= 0)
        eval_local_fn_slots.push_back(i);
    }

    // `reactant_N()` placeholders and the functions that read them (#59).
    eval_reactant_slots.clear();
    gf_reactant_owner_rule_.assign(nf, -1);
    gf_reads_reactant_.assign(nf, 0);
    gf_reactant_chain_.assign(nf, {});
    reactant_chain_save_.clear();
    for (int i = 0; i < nf; ++i) {
      int const n = model.functions[i].reactant_count_index;
      if (n > 0)
        eval_reactant_slots.emplace_back(n, eval_gf_main_slot[i]);
    }
    if (!eval_reactant_slots.empty()) {
      // Settle order puts every function after the ones it reads, so one
      // pass in it sees each function's reads already marked.
      for (int const i : eval_settle_order_) {
        bool reads_placeholder = model.functions[i].reactant_count_index > 0;
        for (int const j : reads[i])
          reads_placeholder = reads_placeholder || gf_reads_reactant_[j] != 0;
        gf_reads_reactant_[i] = reads_placeholder ? 1 : 0;
      }
      std::vector<int> settle_rank(nf);
      for (int p = 0; p < nf; ++p)
        settle_rank[eval_settle_order_[p]] = p;
      std::vector<int> seen(nf, -1);
      std::vector<int> stack;
      std::size_t longest = 0;
      for (int i = 0; i < nf; ++i) {
        if (gf_reads_reactant_[i] == 0)
          continue;
        auto& chain = gf_reactant_chain_[i];
        seen[i] = i;
        stack.assign(1, i);
        while (!stack.empty()) {
          int const f = stack.back();
          stack.pop_back();
          for (int const j : reads[f]) {
            if (seen[j] == i || gf_reads_reactant_[j] == 0)
              continue;
            seen[j] = i;
            stack.push_back(j);
            if (model.functions[j].reactant_count_index == 0)
              chain.push_back(j);
          }
        }
        std::sort(chain.begin(), chain.end(),
                  [&](int a, int b) { return settle_rank[a] < settle_rank[b]; });
        longest = std::max(longest, chain.size());
      }
      reactant_chain_save_.resize(longest);

      // Each rule owns its own rate law first, so a function that is some
      // rule's whole rate law reports that rule's value, and only then the
      // helpers its rate law reads.
      std::vector<int> head(model.rules.size(), -1);
      for (int ri = 0; ri < static_cast<int>(model.rules.size()); ++ri) {
        const auto& rl = model.rules[ri].rate_law;
        if (rl.max_reactant_count_index == 0 || rl.function_name.empty())
          continue;
        auto fit = model.function_index.find(rl.function_name);
        if (fit == model.function_index.end())
          continue;
        head[ri] = fit->second;
        if (gf_reactant_owner_rule_[head[ri]] < 0)
          gf_reactant_owner_rule_[head[ri]] = ri;
      }
      for (int ri = 0; ri < static_cast<int>(model.rules.size()); ++ri) {
        if (head[ri] < 0)
          continue;
        for (int const j : gf_reactant_chain_[head[ri]])
          if (gf_reactant_owner_rule_[j] < 0)
            gf_reactant_owner_rule_[j] = ri;
      }
    }
  }

  // The text the evaluator compiles: `name(...)` -> `name` for every
  // identifier that names an eval-layout slot (parameter / observable /
  // global function / tfun magic name), so that `M_on(z)` or `frac_P()` is
  // the current value of that slot.  See expr::strip_slot_call_args, which
  // the loader's dependency walk shares so that it reads the same text.
  std::string strip_layout_call_args(const std::string& expr) const {
    return expr::strip_slot_call_args(
        expr, [this](const std::string& ident) { return eval_layout_index.count(ident) != 0; });
  }

  // Uniform [0, 1)
  double uniform() {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng);
  }

  // --- Total propensity (delta-updated) ---
  //
  // total_propensity is maintained as a running sum: every write to a
  // rule's propensity goes through set_rule_propensity, which credits the
  // delta to total_propensity.  This replaces the per-event O(R) sum at
  // the top of the SSA loop.  Periodic re-baseline (every K events, plus
  // a defensive re-sum on suspected absorbing-state fall-through) bounds
  // accumulated FP drift.
  static constexpr int64_t kPropensityRebaselineInterval = 4096;
  int64_t events_since_propensity_rebaseline = 0;

  // The periodic re-sum is not enough on its own (issue #150).  A write that
  // changes a propensity rounds twice, once in `new - old` and once adding
  // that to the total.  Each time it is off by at most half a spacing of
  // doubles at a value no larger than the largest total held since the last
  // re-sum.  So W such writes leave the total off by at most
  // epsilon * W * high_water, which scales with the high water, not with the
  // total now.  When a fast channel empties within one interval, that drift
  // becomes the whole of what a slow survivor is drawn against.  In #150,
  // `0 -> D` at 1e-6 beside an `A + B -> C` at 1e10 fired at 1.9e-6, one
  // spacing of doubles at 1e10.  At kf = 123456.7 it drew against a
  // leftover of 7e-11 and never fired.  The few events left in the run never
  // reached the next re-sum.
  //
  // So the main loop also re-sums whenever that bound exceeds this fraction
  // of the total.  While the total stays near its high water, the bound
  // reaches that only after about 450,000 writes, more than most models make
  // in one interval.  So the periodic re-sum mostly comes first, and the
  // guard fires when the total falls far below its high water.  Where it
  // fires often, it costs one pass over the rules per many events.  The
  // selection scan already makes one such pass every event.
  static constexpr double kPropensityDriftTolerance = 1e-10;
  double propensity_high_water = 0;
  int64_t propensity_writes_since_rebaseline = 0;

  bool propensity_drift_may_exceed_tolerance() const {
    return std::numeric_limits<double>::epsilon() *
               static_cast<double>(propensity_writes_since_rebaseline) * propensity_high_water >
           kPropensityDriftTolerance * total_propensity;
  }

  // A rate law must evaluate to a finite, non-negative number; anything else
  // is refused (issue #147).  BioNetGen 2.9.5's stochastic simulators refuse
  // a negative rate: run_network's SSA with "Negative rate detected in
  // rxn_rate()", NFsim 2.0.1 with "You cannot have a negative propensity".
  // At a NaN rate run_network's SSA never returns, and its ODE stops on a
  // CVODE error.  RuleMonkey used to clamp both to 0 with one warning and
  // carry on, so a malformed model ran to completion and looked valid.
  // `v >= 0` is false for NaN, so NaN is caught too.
  static bool valid_rate(double v) {
    return v >= 0 && v != std::numeric_limits<double>::infinity();
  }

  // Set by a refusal below: the event it interrupts is half applied.
  bool refused = false;

  // Makes `edit`, a change of the pool from outside the event loop together
  // with the rescans that bring the rates up to date.  Anything thrown part-way
  // leaves the molecules changed and some rules at their old rates, so the
  // engine must not run again (issue #256).  An edit checks its arguments
  // before it gets here: one refused for them has changed nothing.
  template <typename F> void edit_pool(F edit) {
    fixed_copies_.current = false;
    try {
      edit();
    } catch (...) {
      refused = true;
      throw;
    }
  }

  [[noreturn]] void refuse_rate(const Rule& rule, const std::string& what, double v) {
    refused = true;
    throw std::runtime_error("rule '" + rule.id + "' (" + rule.name + "): " + what +
                             " evaluated to " + format_number(v) +
                             " at t=" + format_number(current_time) +
                             "; a rate must be a finite, non-negative number");
  }

  // A bond `rule` makes on component `comp`, refused if `comp` is bound
  // already (issue #171).  BNG2 gives a component every bond a rule makes
  // on it, so a reactant that does not write the component free, as
  // A(b!?) + C(a) -> A(b!1).C(a!1) does, gives a bound one a second bond
  // (A(b!1!2)).  RM holds one bond per component, and the new bond would
  // overwrite the old one on this end while its old partner still named
  // it.  A rule that breaks the bond first, as in a bond swap, frees the
  // component before it gets here, and so does one that deletes the
  // partner molecule (see the AddBond case of fire_rule).  BNG2 writes
  // every pattern that holds such a component, and the loader refuses
  // those, so this is the one way a run can reach it.
  void refuse_second_bond(const Rule& rule, int comp) {
    if (pool.component(comp).bond_partner < 0)
      return;
    int const mid = pool.mol_of_comp(comp);
    const auto& mol = pool.molecule(mid);
    const auto& mt = model.molecule_types[mol.type_index];
    auto const ci =
        std::find(mol.comp_ids.begin(), mol.comp_ids.end(), comp) - mol.comp_ids.begin();
    refused = true;
    throw std::runtime_error("rule '" + rule.id + "' (" + rule.name + "): makes a bond on " +
                             mt.name + "(" + mt.components[ci].name + "), which is bound " +
                             "already, at t=" + format_number(current_time) +
                             "; a component with more than one bond (A(b!1!2) in BNGL) is not "
                             "supported. Write the component free on the reactant, " +
                             mt.name + "(" + mt.components[ci].name + "), to bind only a free one");
  }

  // `v`, the value of `rule`'s rate law, or `rule`'s rate-law function `fn`
  // where the law is local; refused unless it is a valid rate.
  double checked_rate(const Rule& rule, double v, const std::string& fn) {
    if (!valid_rate(v)) {
      std::string what = fn.empty() ? std::string("rate") : "rate function '" + fn + "'";
      // The loader's name for a factor of a rate law it took apart, one
      // factor per reactant pattern whose tags the law reads (issue #183).
      if (fn.rfind("__rm_", 0) == 0)
        what += ", a factor of the rule's rate law, which RM takes apart into one factor for "
                "each reactant pattern whose tags it reads,";
      refuse_rate(rule, what, v);
    }
    return v;
  }

  void set_rule_propensity(RuleState& rs, double new_value) {
    // A rule whose products can never be what it writes holds zero, so it
    // is never drawn (issue #105).  Every write comes through here.
    if (rs.never_fires)
      new_value = 0;
    if (!valid_rate(new_value)) {
      // rs is always inside rule_states (every call site indexes through
      // rule_states[ri] or iterates the vector), so pointer arithmetic to
      // recover the index is well-defined for vector elements.
      auto const ri = static_cast<size_t>(&rs - rule_states.data());
      auto const& rule = model.rules[ri];
      // A local rate law's propensity is a running sum of per-molecule
      // terms, each checked where it is evaluated (evaluate_local_rate).  A
      // sum of non-negative terms that reads below zero is rounding left
      // over from adding and removing them: AN, ANx and isingspin_localfcn
      // reach -1e-19 to -1e-15 where every term is 0.  It is 0, and
      // settle_local_sum adds such a sum up afresh before it gets here.
      bool const running_sum =
          rs.has_local_rates || rule.rate_law.type == RateLawType::FunctionProduct;
      if (running_sum && new_value < 0) {
        new_value = 0;
      } else if (rule.rate_law.type == RateLawType::MM && rule.rate_law.mm_Km < 0) {
        // compute_propensity answers NaN for Km < 0 (issue #46).  A Km
        // negative at load is refused there; this is one that set_param or a
        // scan moved below 0.
        refused = true;
        throw std::runtime_error("rule '" + rule.id + "' (" + rule.name +
                                 "): MM Km=" + format_number(rule.rate_law.mm_Km) +
                                 " is outside the rate law's domain (Km must be > 0)");
      } else {
        refuse_rate(rule, "propensity", new_value);
      }
    }
    double const old_value = rs.propensity;
    total_propensity += new_value - old_value;
    rs.propensity = new_value;
    // The drift bound (issue #150) counts every write that can round, and
    // every value the running total passes through, mid-event ones included.
    // A write that leaves the propensity as it was adds an exact 0, and is
    // most writes: 75-80% on AN and egfr_nf_iter5p12h10.
    if (new_value != old_value) {
      ++propensity_writes_since_rebaseline;
      propensity_high_water = std::max(propensity_high_water, total_propensity);
    }
  }
  void set_rule_propensity(int ri, double new_value) {
    set_rule_propensity(rule_states[ri], new_value);
  }

  void recompute_total_propensity() {
    double s = 0;
    for (auto& rs : rule_states)
      s += rs.propensity;
    total_propensity = s;
    propensity_high_water = s;
    propensity_writes_since_rebaseline = 0;
    events_since_propensity_rebaseline = 0;
  }

  // --- The clock (issue #110) ---
  //
  // run_ssa places events on a clock that starts at 0 where the call starts,
  // at `clock_origin`, and reads the model's clock off it as
  // origin + elapsed.  A waiting time is then added to the time since the
  // call started, not to the model's clock: from a late t_start the doubles
  // near t are too far apart to hold it, and t + tau rounded it away or up
  // to a whole spacing (at t = 1e13 they are 2e-3 apart).  The only
  // rounding left is in the clock a rate law reads, which BNG's network
  // simulate has too.

  // Move the clock to `e` past clock_origin.
  void set_elapsed(double e) {
    clock_elapsed = e;
    current_time = clock_origin + e;
    ++eval_vars_gen; // time moved → invalidate cached eval_vars_flat
  }

  // --- Clock-driven propensities (issue #86) ---
  //
  // Invariant: between calls to run_ssa's event loop, every rule in
  // clock_rules holds its propensity at `current_time`.  init_rule_states
  // establishes it, incremental_update keeps it after an event, and
  // next_clocked_event_time leaves the clock and these rules together
  // wherever it stops.  At the end of a call, to within an ulp: the rules
  // were evaluated at origin + (t_end - origin), and the clock is put at
  // t_end itself.

  // Re-evaluate one clock-driven rule's propensity at the current time.  A
  // local rate is rescanned in full, as incremental_update does for it after
  // every event: the clock moves every instance's rate at once.
  void refresh_clock_rule(int ri) {
    auto& rule = model.rules[ri];
    if (rule.rate_law.local_rate_tracks_global) {
      rescan_all_molecules_for_rule(ri);
      return;
    }
    auto& rs = rule_states[ri];
    double const rate = evaluate_rate(rule);
    set_rule_propensity(rs, compute_propensity(rs, rule, rate, percx_a(ri), percx_b(ri)));
  }

  // Move the clock to `s`, on the elapsed clock, and return the
  // clock-driven rules' summed propensity there.
  double clock_propensity_at(double s) {
    set_elapsed(s);
    double a = 0.0;
    for (int const ri : clock_rules) {
      refresh_clock_rule(ri);
      a += rule_states[ri].propensity;
    }
    return a;
  }

  // Place the next event when some propensity moves with the clock: the
  // time τ in (clock_elapsed, t_lim] at which the hazard integrated from
  // clock_elapsed reaches `E`, or +inf if it does not get there by t_lim,
  // both on the elapsed clock.  Leaves the clock at τ (at t_lim for +inf)
  // with every clock-driven rule evaluated there.  The rest of the
  // propensity is constant between events, so it is integrated exactly and
  // only the clock-driven part is sampled.  See HazardPanel for the scheme; the step control, its
  // tolerances and its two give-ups are bngsim's.
  double next_clocked_event_time(double E, double t_lim) {
    constexpr int kN = HazardPanel::kNodes;
    // Per-panel hazard tolerance.  A firing time is then off by far less
    // than the spread of the draw that places it.
    constexpr double kRtol = 1e-6;
    constexpr double kAtol = 1e-7;
    // A step at the floor that still fails the error test is a jump in a
    // rate (`if(time() > 1, k, 0)` at t = 1): no step resolves it, and one
    // of a few ulps of t crosses it with an error of that order.  Accepted,
    // a bounded number of times in a row; past that the rate is singular,
    // not discontinuous, and the run is refused.
    constexpr int kMaxFloorSteps = 100;
    // Likewise a run that makes no headway at all, a panel of an ulp or two
    // after another, is refused rather than left to spin.
    constexpr long kMaxTinyPanels = 1000000;
    HazardPanel const& hp = HazardPanel::get();

    double a_static = 0.0;
    double a0 = 0.0;
    for (int ri = 0; ri < static_cast<int>(rule_states.size()); ++ri)
      (is_clock_rule[ri] != 0 ? a0 : a_static) += rule_states[ri].propensity;

    double t = clock_elapsed;
    double hazard = 0.0;
    double h = std::min(clock_h, clock_hmax);
    int floor_steps = 0;
    long tiny_panels = 0;
    std::exception_ptr bad_rate; // the first one met past the clock
    double av[kN];
    double c[kN];
    while (t < t_lim) {
      // A few dozen ulps of t, on the elapsed clock.  No step is shorter, so
      // t + h always moves t rather than crediting hazard to a clock that
      // never moves, and a jump in a rate is crossed by a step this long.
      double const hmin =
          64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(t));
      // With no cap the panel could reach far past the event, whose place in
      // it would then be rounded.  Four times the wait at the present rate is
      // near enough, and nearly always one panel.
      double const a_now = a_static + a0;
      if (clock_rules_affine && a_now > 0)
        h = std::min(h, 4.0 * (E - hazard) / a_now);
      h = std::max(h, hmin);
      // One error-controlled panel [t, s1], hh = s1 - t long.
      av[0] = a0;
      double hh;
      double s1;
      double h_next;
      while (true) {
        bool const to_stop = h >= t_lim - t;
        s1 = to_stop ? t_lim : t + h;
        hh = s1 - t;
        // hh is rounded, and can be an ulp over an h that is the shortest.
        bool const shortest = h <= hmin || hh <= hmin;
        try {
          for (int q = 1; q < kN - 1; ++q)
            av[q] = clock_propensity_at(t + (hp.node[q] * hh));
          av[kN - 1] = clock_propensity_at(s1);
        } catch (const std::runtime_error&) {
          if (!refused)
            throw;
          // A rate that is negative or not finite ahead.  An event before it
          // may put that right, as the last A does for `k*(t0-time())*Atot`,
          // so come closer, and refuse only what the clock has to cross.  No
          // event is half applied, and the next node evaluates these rules
          // afresh.
          if (!bad_rate)
            bad_rate = std::current_exception();
          if (shortest)
            std::rethrow_exception(bad_rate);
          refused = false;
          h = std::max(0.2 * hh, hmin);
          continue;
        }
        double const lob = HazardPanel::lobatto(av, hh);
        double err = std::fabs(lob - HazardPanel::simpson(av, hh)) / 16.0 /
                     (kAtol + (kRtol * std::fabs(lob)));
        bool const finite = err <= 1e10; // false for NaN too
        if (!finite)
          err = 1e10; // shrink
        double const fac = err > 0.0 ? std::clamp(0.9 * std::pow(err, -0.2), 0.2, 5.0) : 5.0;
        bool const at_floor = shortest && finite;
        if (err <= 1.0 || (at_floor && floor_steps < kMaxFloorSteps)) {
          floor_steps = err <= 1.0 ? 0 : floor_steps + 1;
          h_next = std::min(clock_hmax, to_stop ? std::max(h, hh * fac) : hh * fac);
          break;
        }
        if (shortest) {
          std::ostringstream msg;
          msg << std::setprecision(17)
              << "a rate law that reads time() cannot be integrated past t=" << (clock_origin + t)
              << ": ";
          if (finite)
            msg << kMaxFloorSteps << " steps of " << std::setprecision(3) << hmin
                << " in a row failed the error test";
          else
            msg << "its propensity is not finite within " << std::setprecision(3) << hmin
                << " of there";
          msg << ", so the rate is singular there";
          throw std::runtime_error(msg.str());
        }
        h = std::max(hh * fac, hmin);
      }
      if (hh <= 2.0 * hmin && hh < t_lim - t) {
        if (++tiny_panels > kMaxTinyPanels) {
          std::ostringstream msg;
          msg << std::setprecision(17)
              << "a rate law that reads time() makes no headway at t=" << (clock_origin + t) << ": "
              << kMaxTinyPanels << " integration steps in a row shorter than "
              << std::setprecision(3) << 2.0 * hmin << ", so the rate is singular there";
          throw std::runtime_error(msg.str());
        }
      } else {
        tiny_panels = 0;
      }

      hp.fit(av, c);
      double const span = hh * (a_static + HazardPanel::integral(c, 1.0));
      if (hazard + span >= E) {
        // The hazard reaches E inside this panel: solve for θ by Newton,
        // kept inside a shrinking bracket (bisecting when a step leaves it).
        double const need = E - hazard;
        double lo = 0.0;
        double hi = 1.0;
        double th = need / span;
        bool const guess_inside = th > lo && th < hi; // false for NaN too
        if (!guess_inside)
          th = 0.5;
        double th_fire = hi;
        for (int it = 0; it < 100; ++it) {
          double const g = (hh * ((a_static * th) + HazardPanel::integral(c, th))) - need;
          if (std::fabs(g) <= 1e-15 * std::max(1.0, E)) {
            th_fire = th; // converged on the root itself
            break;
          }
          if (g > 0.0)
            hi = th;
          else
            lo = th;
          th_fire = hi;
          if (hi - lo <= 1e-15)
            break;
          double const dg = hh * (a_static + HazardPanel::value(c, th));
          // The next Newton step is below θ's resolution: g's own rounding
          // floor sits far above 1e-15 when a_static·hh is large.
          if (dg > 0.0 && std::fabs(g) <= 1e-14 * dg) {
            th_fire = th;
            break;
          }
          double nt = dg > 0.0 ? th - (g / dg) : 0.5 * (lo + hi);
          bool const step_inside = nt > lo && nt < hi; // false for NaN too
          if (!step_inside)
            nt = 0.5 * (lo + hi);
          th = nt;
        }
        double const tau = th_fire >= 1.0 ? s1 : t + (th_fire * hh);
        clock_propensity_at(tau);
        clock_h = h_next;
        return tau;
      }
      hazard += span;
      t = s1;
      a0 = av[kN - 1];
      h = h_next;
    }
    clock_h = h;
    return std::numeric_limits<double>::infinity();
  }

  // --- State save / restore ---

  // Binary mode: the file has LF line ends on every platform, and a
  // Ctrl-Z byte is not the end of it on Windows.  A CRLF file still reads,
  // since CR is whitespace between tokens.
  void save_state_to(const std::string& path) const {
    std::ofstream os(path, std::ios::binary);
    if (!os)
      throw std::runtime_error("Cannot open state file for writing: " + path);
    write_state(os);
    if (!os)
      throw std::runtime_error("Error writing state file: " + path);
  }

  void load_state_from(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is)
      throw std::runtime_error("Cannot open state file for reading: " + path);
    // A bad file is refused here, naming it, before anything in the engine
    // changes (issue #224).  The rebuild after it can still refuse a rate
    // law at the loaded state (issue #147); that error names the rule.
    try {
      read_state_contents(is);
    } catch (const std::runtime_error& e) {
      throw std::runtime_error("State file '" + path + "': " + e.what());
    }
    rebuild_after_load();
  }

  // The state file's contents, written to and read from any stream: a file
  // above, or memory for a parameter_scan carry-over chain.
  void write_state(std::ostream& os) const {
    ClassicStreamScope const classic(os);
    os << std::setprecision(17);
    // V2 (2026-04-30): added schema fingerprint between marker and time.
    os << "RM_STATE_V2\n";
    os << std::hex << compute_schema_fingerprint(model) << std::dec << "\n";
    os << current_time << "\n";
    os << event_count << "\n";
    os << null_event_count << "\n";
    pool.write_state(os);
    os << rng << "\n";
    os << "END\n";
  }

  void read_state(std::istream& is) {
    read_state_contents(is);
    fixed_copies_.current = false;
    rebuild_after_load();
  }

  // Parses and checks a whole state file, then replaces the clock, the
  // event counters, the pool and the RNG with it.  Every field is read with
  // a check (issue #224): bare `is >> x` reads left a field as it was when
  // the file ended early, and the pool then sized its tables from
  // uninitialized counts.  Throws std::runtime_error on any fault, before
  // anything changes.
  void read_state_contents(std::istream& is) {
    ClassicStreamScope const classic(is); // as write_state wrote it
    StateFileReader in(is);
    const std::string marker = in.token([] { return "the format marker"; });
    if (marker == "RM_STATE_V1") {
      // V1 has no schema fingerprint; an XML mismatch silently corrupts
      // the loaded run.  Reject loudly: callers should re-save against
      // V2 (any save_state from this build emits V2).
      throw std::runtime_error("State file is RM_STATE_V1 (pre-fingerprint format); re-save with "
                               "this RuleMonkey build to get an XML-mismatch-checked V2 file");
    }
    if (marker != "RM_STATE_V2")
      throw std::runtime_error("Invalid state file header: " + marker);

    // Schema fingerprint check.  Mismatch means the XML used at
    // save_state is structurally different from the one this simulator
    // was constructed from, so molecule/component indices in the pool
    // serialization don't refer to the same schema slots.  Refuse
    // rather than silently producing corrupt trajectories.
    uint64_t const saved_fp = in.hex64([] { return "the schema fingerprint"; });
    uint64_t const current_fp = compute_schema_fingerprint(model);
    if (saved_fp != current_fp) {
      std::ostringstream msg;
      msg.imbue(std::locale::classic()); // no digit grouping in the hex
      msg << "State file schema fingerprint mismatch: saved=" << std::hex << saved_fp
          << " current=" << current_fp << std::dec
          << " — the XML loaded into this simulator does not match the one "
             "used at save_state (molecule types, components, or allowed "
             "states differ)";
      throw std::runtime_error(msg.str());
    }

    constexpr long long kMaxCount = std::numeric_limits<int64_t>::max();
    double const time = in.real([] { return "the time"; });
    int64_t const events = in.integer(0, kMaxCount, [] { return "the event count"; });
    int64_t const null_events = in.integer(0, kMaxCount, [] { return "the null-event count"; });
    AgentPool::LoadedState loaded = pool.parse_state(is);
    std::mt19937_64 loaded_rng;
    const char* const rng_unreadable =
        "the random-number generator state is unreadable or ends early";
    try {
      if (!(is >> loaded_rng))
        throw std::runtime_error(rng_unreadable);
    } catch (const std::invalid_argument&) {
      // MSVC's <random> throws ("input stream corrupted") where libc++ and
      // libstdc++ set failbit.
      throw std::runtime_error(rng_unreadable);
    }
    {
      // A state whose words are all zero draws 0 forever (so does one with
      // only the low bits of its first word set, which the recurrence never
      // reads), and a loop that redraws a zero uniform never ends.  Skip one
      // block first, since a generator may hold words it has not handed out
      // yet.  Every draw after that is a new state word through a one-to-one
      // tempering, so a block of zero draws is a block of zero words and
      // every later draw is 0 too.  A sound state ends the loop at once.
      std::mt19937_64 probe = loaded_rng;
      probe.discard(std::mt19937_64::state_size);
      bool all_zero = true;
      for (std::size_t k = 0; k < 2 * std::mt19937_64::state_size && all_zero; ++k)
        all_zero = (probe() == 0);
      if (all_zero)
        throw std::runtime_error("the random-number generator state draws only zeros");
    }
    const std::string end = in.token([] { return "the END marker"; });
    if (end != "END")
      throw std::runtime_error("State file missing END marker, got: " + end);

    current_time = time;
    event_count = events;
    null_event_count = null_events;
    pool.adopt_state(std::move(loaded));
    // The restored pool has all-new complex ids; every cached label is
    // stale.  adopt_state already cleared pool.cxs_dirty_; drop the label
    // cache to match (plan §3.2 step 5 — the load_state trap).
    cx_label_cache_.clear();
    rng = loaded_rng;
  }

  // Rebuild derived state from the restored pool.
  void rebuild_after_load() {
    compute_observables();
    init_rule_states();
    init_incremental_observables();
    initialized = true;
  }

  // --- Initialization ---

  // One seed species with every per-copy decision already made: which
  // molecule types to create, which component slots to set to which
  // state index, and which component slots to bond.  Everything here is
  // a function of the SpeciesInit and the model alone, so it is the same
  // for all `count` copies — resolving it per copy is what made
  // `seed_component_mapping` (an unordered_map keyed by component name,
  // built and thrown away per molecule) about a sixth of session build
  // on a million-molecule pool (issue #67).
  struct SeedTemplate {
    struct Mol {
      int type_index = -1;
      // (component index in the molecule type, state index) — only the
      // slots the species actually pins.  A component the species leaves
      // unstated keeps the default add_molecule gives it.
      std::vector<std::pair<int, int>> states;
    };
    struct Bond {
      int mol_a = -1;
      int local_a = -1; // component index within mol_a's molecule type
      int mol_b = -1;
      int local_b = -1;
    };
    std::vector<Mol> molecules;
    std::vector<Bond> bonds;
    int count = 0; // copies to instantiate
  };

  // Resolve one seed species against the model.  The guards match the
  // per-copy code this replaced one for one: an unmapped component, a
  // state name the type does not declare, a bond endpoint outside the
  // species, and a component index outside the molecule type are all
  // dropped rather than diagnosed.  The loader refuses the first two
  // (check_seed_components, issue #209) and a bond that names no component
  // of its species (bond_ends, issue #169), and a mapped component's index
  // is always within its type, so a model loaded from XML reaches none of
  // these guards.
  SeedTemplate resolve_seed_template(const SpeciesInit& si, int count) const {
    SeedTemplate tmpl;
    tmpl.count = count;
    tmpl.molecules.reserve(si.molecules.size());
    // Species-XML component index -> molecule-type component index, per
    // molecule.  Kept only until the bonds below are resolved.
    std::vector<std::vector<int>> comp_mappings;
    comp_mappings.reserve(si.molecules.size());

    for (const auto& sim : si.molecules) {
      const auto& mtype = model.molecule_types[sim.type_index];
      auto const n_type_comps = static_cast<int>(mtype.components.size());
      auto cmap = seed_component_mapping(sim, mtype);

      SeedTemplate::Mol m;
      m.type_index = sim.type_index;
      for (int ci = 0; ci < static_cast<int>(sim.comp_states.size()); ++ci) {
        const auto& [cname, cstate] = sim.comp_states[ci];
        if (cstate.empty())
          continue;
        int const actual_ci = cmap[ci];
        if (actual_ci < 0)
          continue;
        int const state_idx = mtype.state_index(actual_ci, cstate);
        if (state_idx >= 0 && actual_ci < n_type_comps)
          m.states.emplace_back(actual_ci, state_idx);
      }
      tmpl.molecules.push_back(std::move(m));
      comp_mappings.push_back(std::move(cmap));
    }

    auto const n_mols = static_cast<int>(si.molecules.size());
    for (const auto& bond : si.bonds) {
      if (bond.mol_a >= n_mols || bond.mol_b >= n_mols || bond.comp_a < 0 || bond.comp_b < 0)
        continue;
      // A bond endpoint beyond the mapping is taken as already being a
      // molecule-type component index.
      int const local_a = (bond.comp_a < static_cast<int>(comp_mappings[bond.mol_a].size()))
                              ? comp_mappings[bond.mol_a][bond.comp_a]
                              : bond.comp_a;
      int const local_b = (bond.comp_b < static_cast<int>(comp_mappings[bond.mol_b].size()))
                              ? comp_mappings[bond.mol_b][bond.comp_b]
                              : bond.comp_b;
      auto const n_a = static_cast<int>(
          model.molecule_types[si.molecules[bond.mol_a].type_index].components.size());
      auto const n_b = static_cast<int>(
          model.molecule_types[si.molecules[bond.mol_b].type_index].components.size());
      if (local_a < 0 || local_b < 0 || local_a >= n_a || local_b >= n_b)
        continue;
      tmpl.bonds.push_back({bond.mol_a, local_a, bond.mol_b, local_b});
    }
    return tmpl;
  }

  void init_species() {
    fixed_copies_.current = false;
    std::vector<SeedTemplate> templates;
    templates.reserve(model.initial_species.size());
    // Seed totals, for the pool's capacity hint.  `long long` because
    // each is a count times a per-species molecule count.
    long long n_molecules = 0;
    long long n_components = 0;
    long long n_complexes = 0;
    std::vector<long long> per_type(model.molecule_types.size(), 0);

    for (auto& si : model.initial_species) {
      // Truncate-toward-zero (NFsim parity).  NFsim's NFinput.cpp:774
      // explicitly does `(int) convertToDouble(specCount)` with a
      // comment "always round the number down to the nearest whole
      // integer" — switching to `std::lround` here breaks parity on
      // any model with a non-integer concentration that lands above
      // .5 (e.g. basicTLBR's `NL = (L_conc*1e-9)*(NA*V) = 421.5498`
      // becomes 422 under round but 421 under truncate; the reference
      // ensemble was generated with NFsim's 421, and the new #29
      // hard-fail catches the 1-molecule degenerate-observable
      // mismatch).  seed_copies keeps the truncation; don't mask the FP
      // edge case with rounding.
      int const count = seed_copies(si.concentration, si.name); // truncates (NFsim parity)
      if (count <= 0)
        continue;
      templates.push_back(resolve_seed_template(si, count));
      {
        // Complexes a copy leaves behind: one per molecule, less one for
        // each bond that merges two of them.
        const auto& t = templates.back();
        auto const per_copy =
            static_cast<long long>(t.molecules.size()) - static_cast<long long>(t.bonds.size());
        n_complexes += count * (per_copy > 1 ? per_copy : 1);
      }
      for (const auto& m : templates.back().molecules) {
        if (m.type_index < 0 || m.type_index >= static_cast<int>(per_type.size()))
          continue; // capacity accounting only — the walk itself is unchanged
        n_molecules += count;
        n_components +=
            count * static_cast<long long>(model.molecule_types[m.type_index].components.size());
        per_type[m.type_index] += count;
      }
    }

    pool.reserve_for_seed(n_molecules, n_components, n_complexes, per_type);

    std::vector<int> mol_ids; // one instance's molecules; reused across copies
    for (const auto& tmpl : templates) {
      mol_ids.reserve(tmpl.molecules.size());
      for (int n = 0; n < tmpl.count; ++n) {
        mol_ids.clear();
        for (const auto& m : tmpl.molecules) {
          int const mid = pool.add_molecule(m.type_index);
          // Reference into the molecule arena: nothing below adds a
          // molecule before it is done with, so it cannot dangle.
          const auto& mol = pool.molecule(mid);
          for (const auto& [local_ci, state_idx] : m.states)
            pool.set_state(mol.comp_ids[local_ci], state_idx);
          mol_ids.push_back(mid);
        }
        for (const auto& b : tmpl.bonds) {
          int const cid_a = pool.molecule(mol_ids[b.mol_a]).comp_ids[b.local_a];
          int const cid_b = pool.molecule(mol_ids[b.mol_b]).comp_ids[b.local_b];
          pool.add_bond(cid_a, cid_b);
        }
      }
    }
  }

  // Instantiate one concrete copy of an exact species `pat` into the
  // pool (issue #9 §1 add_species).  `pat` comes from
  // parse_species_pattern: every molecule lists every component (in
  // listed order) with a concrete state, and pat.bonds gives the edges
  // by flat component index.  This is the parse-side analogue of
  // init_species's per-instance inner loop.
  void instantiate_pattern_complex(const Pattern& pat) {
    // flat component index -> the pool component id just created for it
    std::vector<int> flat_to_cid;
    flat_to_cid.reserve(pat.flat_comp_count());
    for (const auto& pm : pat.molecules) {
      int const mid = pool.add_molecule(pm.type_index);
      const auto& mol = pool.molecule(mid);
      for (const auto& pc : pm.components) {
        // comp_type_index addresses the physical component; comp_ids is
        // indexed by molecule-type declaration order, exactly as
        // pool.add_molecule allocates it.
        int const cid = mol.comp_ids[pc.comp_type_index];
        if (pc.required_state_index >= 0)
          pool.set_state(cid, pc.required_state_index);
        flat_to_cid.push_back(cid);
      }
    }
    for (const auto& b : pat.bonds)
      pool.add_bond(flat_to_cid[b.comp_flat_a], flat_to_cid[b.comp_flat_b]);
  }

  // Resync all derived state after a structural pool mutation that is
  // not localized to one molecule type (add_species / remove_species,
  // issue #9 §1).  Unlike add_molecules' targeted rescan, every rule is
  // rescanned: a multi-molecule species touches several types at once,
  // and these are rare paused-session calls, so a full recompute is
  // both correct and simple.
  void resync_all_after_structural_change() {
    // The tracker comes before the rules, as in Engine::initialize: a rescan
    // reads local rates off obs_mol_contrib, where a molecule in a reused
    // slot still has the deleted molecule's entry (issue #238).
    init_incremental_observables();
    compute_observables(/*skip_tracked=*/use_incremental_obs);
    // A species added through the API can put a type into a complex for the
    // first time, which can move a whole-species delete onto the
    // per-complex count; rebuilding the rule states rescans them all too.
    if (refresh_type_joins_complexes()) {
      auto fired = rule_fire_counts; // a diagnostic tally, not rule state
      init_rule_states();
      rule_fire_counts = std::move(fired);
    } else {
      for (int ri = 0; ri < static_cast<int>(model.rules.size()); ++ri)
        rescan_all_molecules_for_rule(ri);
      for (auto& w : global_dep_local_rules)
        w.primed = false;
    }
    recompute_total_propensity();
    // Every pure-context tally was just rebuilt from the live pool, so the
    // moves this mutation logged have nothing left to say.  Draining them at
    // the next event would be harmless (percx_sync is idempotent) but would
    // let the list grow across a paused session that adds many species.  The
    // edit log is in the same position: the rebuild re-elected every
    // canonical representative from the pool as it now stands.
    pool.cx_moves_.clear();
    pool.cx_edits_.clear();
  }

  // Embedding overcounting is now corrected at count time: inside
  // count_embeddings_single via its `reacting_local` parameter for a
  // single-molecule slot (rs.seed_dedup_a/_b), and on whole matches by
  // count_slot_instances for a multi-molecule one (issue #88).  The
  // previous compile-time pattern-automorphism correction
  // (compute_embedding_correction[_multimol]) duplicated that work and
  // halved the rate when both fired, so it has been removed.
  // embedding_correction_a / _b are kept at 1.0 throughout.

  // Which molecule types can share a complex with another molecule: bonded
  // in a seed species or in the pool as it stands, or at either end of a
  // rule's AddBond.  A type outside the set is a monomer for the whole run
  // (add_species is the one way round that, and it refreshes this).
  std::vector<char> type_joins_complexes_;

  // Recompute type_joins_complexes_; true when it changed.
  bool refresh_type_joins_complexes() {
    std::vector<char> joins(model.molecule_types.size(), 0);
    auto mark = [&](int t) {
      if (t >= 0 && t < static_cast<int>(joins.size()))
        joins[t] = 1;
    };
    for (const auto& sp : model.initial_species)
      if (sp.molecules.size() > 1)
        for (const auto& m : sp.molecules)
          mark(m.type_index);
    for (const auto& rule : model.rules) {
      auto mol_of_flat = [&](int flat) {
        int base = 0;
        for (const auto& pm : rule.reactant_pattern.molecules) {
          int const nc = static_cast<int>(pm.components.size());
          if (flat < base + nc)
            return pm.type_index;
          base += nc;
        }
        return -1;
      };
      auto product_type = [&](int pmi) {
        return (pmi >= 0 && pmi < static_cast<int>(rule.product_pattern.molecules.size()))
                   ? rule.product_pattern.molecules[pmi].type_index
                   : -1;
      };
      for (const auto& op : rule.operations) {
        if (op.type != OpType::AddBond)
          continue;
        mark(op.comp_flat_a >= 0 ? mol_of_flat(op.comp_flat_a) : product_type(op.product_mol_a));
        mark(op.comp_flat_b >= 0 ? mol_of_flat(op.comp_flat_b) : product_type(op.product_mol_b));
      }
    }
    for (int m = 0; m < pool.molecule_count(); ++m)
      if (pool.molecule(m).active && pool.molecules_in_complex(pool.complex_of(m)).size() > 1)
        mark(pool.molecule(m).type_index);
    bool const changed = joins != type_joins_complexes_;
    type_joins_complexes_ = std::move(joins);
    return changed;
  }

  // Add to `mask` (bit ci of a type's entry for its component ci; all bits
  // for a type with more than 64) the components whose state the molecules
  // [begin, end) of `pat` test on a piece the pattern's bonds do not join to
  // its molecule `seed`.  Such a piece can sit anywhere in the seed's
  // complex, so a change of one of those states can change the count at a
  // seed any distance away (issues #216, #237).
  void mark_remote_states(const Pattern& pat, int begin, int end, int seed,
                          std::vector<uint64_t>& mask) const {
    std::vector<char> seed_piece(pat.molecules.size(), 0);
    if (seed >= begin && seed < end)
      seed_piece = slot_bonded_to(pat, begin, end, seed);
    for (int mi = begin; mi < end; ++mi) {
      const auto& pm = pat.molecules[mi];
      if (seed_piece[mi] != 0 || pm.type_index < 0 ||
          pm.type_index >= static_cast<int>(mask.size()))
        continue;
      const auto& mtype = model.molecule_types[pm.type_index];
      int const n_comps = static_cast<int>(mtype.components.size());
      for (const auto& pc : pm.components) {
        if (pc.required_state.empty())
          continue;
        if (n_comps > 64) {
          mask[pm.type_index] = ~uint64_t{0};
          continue;
        }
        for (int ci = 0; ci < n_comps; ++ci)
          if (pattern_component_fits(mtype, pc, ci))
            mask[pm.type_index] |= uint64_t{1} << ci;
      }
    }
  }

  // Did this event change, on a molecule of `affected`, a component `mask`
  // flags?  Reads what fire_rule marked; a type whose bits are all set
  // answers yes for any change to a molecule of it.
  bool event_changed_flagged(const MolSet& affected, const std::vector<uint64_t>& mask) const {
    return std::any_of(affected.begin(), affected.end(), [&](int mid) {
      if (mid < 0 || mid >= pool.molecule_count() ||
          mid >= static_cast<int>(event_mol_change_epoch.size()) ||
          event_mol_change_epoch[mid] != event_epoch)
        return false;
      uint64_t const m = mask[pool.molecule(mid).type_index];
      return m == ~uint64_t{0} || (event_mol_change_mask[mid] & m) != 0;
    });
  }

  // Every active molecule of the complexes `affected` touches.  A molecule
  // the event deleted stays in the set: it has no complex to expand, but the
  // updates have to see it to take its counts out of their totals (issue
  // #148).
  // They go into `out`, which must be another set.
  void whole_complexes(const MolSet& affected, MolSet& out) const {
    out.clear();
    for (int const mid : affected) {
      if (mid >= pool.molecule_count())
        continue;
      if (!pool.molecule(mid).active) {
        out.insert(mid);
        continue;
      }
      if (out.contains(mid))
        continue; // came with its complex
      for (int const m : pool.molecules_in_complex(pool.complex_of(mid)))
        if (pool.molecule(m).active)
          out.insert(m);
    }
  }

  // Add to `mols` the active molecules within `depth` bonds of an active one
  // in it.
  void expand_over_bonds(MolSet& mols, int depth) const {
    std::size_t next = 0;
    for (int d = 0; d < depth; ++d) {
      std::size_t const reached = mols.size(); // those at most d bonds away
      for (; next < reached; ++next) {
        int const mid = mols[next];
        if (mid >= pool.molecule_count() || !pool.molecule(mid).active)
          continue;
        for (int const cid : pool.molecule(mid).comp_ids) {
          int const partner = pool.component(cid).bond_partner;
          if (partner < 0)
            continue;
          int const neighbor = pool.mol_of_comp(partner);
          if (pool.molecule(neighbor).active)
            mols.insert(neighbor);
        }
      }
    }
  }

  // Is reactant slot `slot` counted once per matching complex?  Pure context
  // is (issue #33).  So is a whole species the rule deletes, whose reaction
  // center is the species — but only where a complex can hold two matches
  // of it.  Where the slot's seed type is always a monomer, a complex holds
  // at most one, the per-molecule count already is the per-complex one, and
  // the tally would only add a wide row per molecule and upkeep per event to
  // every `X() -> 0` degradation rule in a model.
  bool counts_per_complex(const Rule& rule, const ReactantTransforms& rt, int slot,
                          int seed) const {
    if (rt.is_context(static_cast<size_t>(slot)))
      return true;
    if (!rt.deletes_species(static_cast<size_t>(slot)) || seed < 0 ||
        seed >= static_cast<int>(rule.reactant_pattern.molecules.size()))
      return false;
    int const t = rule.reactant_pattern.molecules[seed].type_index;
    return t >= 0 && t < static_cast<int>(type_joins_complexes_.size()) &&
           type_joins_complexes_[t] != 0;
  }

  void init_rule_states() {
    refresh_type_joins_complexes();
    int const n_rules = static_cast<int>(model.rules.size());
    rule_states.resize(n_rules);
    bind_infos.resize(n_rules);
    rule_fire_counts.assign(n_rules, 0);
    rule_local_rate_evals.assign(n_rules, 0);
    // Before any propensity is set: set_rule_propensity reads it.
    for (int ri = 0; ri < n_rules; ++ri) {
      auto const& rule = model.rules[ri];
      rule_states[ri].never_fires = rule.products_never_join || rule.products_never_split;
    }

    // Precompute local_obs_indices: the observable slots that any local
    // function evaluates at its tag, resolved via observable_index.  MUST
    // run before the per-rule rescan loop below —
    // rescan_all_molecules_for_rule evaluates local-rate / FunctionProduct
    // propensities through evaluate_local_factor, which localizes exactly
    // these observable slots.  If this set were empty at rescan time, those
    // observables would be read globally and the initial propensity would
    // be wildly wrong (e.g. a free monomer's local count read as the
    // whole-system count).
    //
    // The loader classifies each of a local function's observables as
    // tagged or bare (issue #38); only the tagged ones belong here.
    {
      local_obs_scope_conflict_ = false;
      fn_local_obs_mask_.clear();
      std::unordered_set<int> idx_set;
      auto resolve = [&](const std::string& obs_name) {
        auto it = model.observable_index.find(obs_name);
        return it != model.observable_index.end() ? it->second : -1;
      };
      for (auto& gf : model.functions) {
        if (!gf.is_local())
          continue;
        for (auto& obs_name : gf.local_observable_names) {
          int const oi = resolve(obs_name);
          if (oi >= 0)
            idx_set.insert(oi);
        }
      }
      local_obs_indices.assign(idx_set.begin(), idx_set.end());

      // One slot per observable means the union can only stand in for the
      // per-function sets while they agree.  If some local function reads
      // an observable bare that another localizes, the override would
      // reach into the function that wants the global value; note it and
      // record the per-function sets so evaluate_local_factor can re-scope
      // around each function in the chain.
      for (auto& gf : model.functions) {
        if (!gf.is_local())
          continue;
        for (auto& obs_name : gf.global_observable_names) {
          int const oi = resolve(obs_name);
          if (oi >= 0 && idx_set.count(oi))
            local_obs_scope_conflict_ = true;
        }
      }
      if (local_obs_scope_conflict_) {
        fn_local_obs_mask_.assign(model.functions.size(),
                                  std::vector<char>(local_obs_indices.size(), 0));
        for (int i = 0; i < static_cast<int>(model.functions.size()); ++i) {
          auto& gf = model.functions[i];
          if (!gf.is_local())
            continue;
          for (auto& obs_name : gf.local_observable_names) {
            int const oi = resolve(obs_name);
            for (size_t k = 0; k < local_obs_indices.size(); ++k) {
              if (local_obs_indices[k] == oi)
                fn_local_obs_mask_[i][k] = 1;
            }
          }
        }
      }
    }

    for (int ri = 0; ri < n_rules; ++ri) {
      auto& rule = model.rules[ri];
      bind_infos[ri] = find_bind_info(rule);

      // Compute embedding overcounting corrections per reactant pattern
      auto& rs = rule_states[ri];
      int const start_a =
          (!rule.reactant_pattern_starts.empty()) ? rule.reactant_pattern_starts[0] : 0;
      int const end_a = (rule.reactant_pattern_starts.size() > 1)
                            ? rule.reactant_pattern_starts[1]
                            : static_cast<int>(rule.reactant_pattern.molecules.size());

      // Each slot's reaction center and the seed it is counted from (issue
      // #88 — see SlotCenter and slot_seed).  The seed is the slot's first
      // molecule unless that molecule is context.
      int const n_rp_mols = static_cast<int>(rule.reactant_pattern.molecules.size());
      rs.center_a = slot_center(rule, start_a, end_a);
      rs.seed_pat_a = (start_a < n_rp_mols)
                          ? slot_seed(start_a, end_a, rs.center_a, rule.rate_law.local_tag_mol)
                          : start_a;
      rs.center_b = SlotCenter{};
      rs.seed_pat_b = -1;
      if (rule.molecularity >= 2 && rule.reactant_pattern_starts.size() > 1) {
        int const start_b = rule.reactant_pattern_starts[1];
        int const end_b =
            (rule.reactant_pattern_starts.size() > 2) ? rule.reactant_pattern_starts[2] : n_rp_mols;
        rs.center_b = slot_center(rule, start_b, end_b);
        rs.seed_pat_b = slot_seed(start_b, end_b, rs.center_b, rule.rate_law.local_tag_mol_b);
      }

      // A pure-context slot whose molecules are not all joined by its own
      // bonds (issue #216), or are through a choice of sites (issue #236), is
      // drawn over complete embeddings; see ctx_walk_a.  Uni- and bimolecular
      // rules only: nary_setup decides for the n-ary path.
      {
        auto walks = [&](const SlotCenter& c, int start, int end, int seed) {
          return c.empty() && end - start > 1 &&
                 (!nary_slot_connected(rule.reactant_pattern, start, end) ||
                  slot_has_partner_choice(model, rule.reactant_pattern, start, end, seed));
        };
        bool const two_slot = rule.reactant_pattern_starts.size() <= 2 && rule.molecularity <= 2;
        rs.ctx_walk_a =
            two_slot && rule.molecularity >= 1 && walks(rs.center_a, start_a, end_a, rs.seed_pat_a);
        rs.ctx_walk_b =
            two_slot && rule.molecularity == 2 && rule.reactant_pattern_starts.size() == 2 &&
            walks(rs.center_b, rule.reactant_pattern_starts[1], n_rp_mols, rs.seed_pat_b);
      }
      rs.product_a = SlotProduct{};
      rs.product_b = SlotProduct{};
      if (rule.molecularity >= 1)
        rs.product_a = build_slot_product(rule, start_a, end_a, rs.seed_pat_a, rs.center_a);
      if (rule.molecularity == 2 && rule.reactant_pattern_starts.size() == 2)
        rs.product_b = build_slot_product(rule, rule.reactant_pattern_starts[1], n_rp_mols,
                                          rs.seed_pat_b, rs.center_b);

      // Collect reacting-component LOCAL indices within the seed molecules of
      // each reactant pattern.  These drive embedding deduplication in
      // count_embeddings_single so that multiple injective mappings which
      // send the same reacting pattern components to the same molecule
      // components collapse to one physical reaction.  See the comment on
      // count_embeddings_single for the motivation (NFsim's checkForEquality).
      // A multi-molecule slot collapses whole matches on its whole center
      // instead (count_slot_instances).
      auto seed_reacting = [](const SlotCenter& c, int seed) {
        std::vector<int> out;
        for (const auto& [mi, local] : c.comps)
          if (mi == seed)
            out.push_back(local);
        std::sort(out.begin(), out.end());
        return out;
      };
      rs.reacting_local_a = seed_reacting(rs.center_a, rs.seed_pat_a);
      rs.reacting_local_b = seed_reacting(rs.center_b, rs.seed_pat_b);
      rs.seed_in_center_a = rs.center_a.has_mol(rs.seed_pat_a);
      rs.seed_in_center_b = rs.seed_pat_b >= 0 && rs.center_b.has_mol(rs.seed_pat_b);

      // Pure-context reactant patterns (issue #33).  A reactant pattern that
      // NO operation in this rule touches is context: every embedding of it
      // yields the identical reaction, so BNG's network expansion emits one
      // reaction instance per matching COMPLEX rather than one per matching
      // molecule.  A pattern whose whole species the rule deletes is counted
      // the same way: BNG2 makes the species its reaction center, so every
      // match into one species is one reaction — `A() -> 0` fires at k on an
      // A.A dimer, not 2k — where RM, like NFsim, used to count one per
      // match of the pattern's first molecule, which also made
      // `A().B() -> 0` and `B().A() -> 0` differ by 2x on an A.B.A.  The
      // derivation is shared with the loader, which reads the same fact to
      // decide whether an MM rule's symmetry_factor can be attributed to a
      // slot (issue #37) — see reactant_pattern_transforms in model.hpp,
      // including why an unresolved endpoint disables it.
      {
        ReactantTransforms const rt = reactant_pattern_transforms(rule);
        rs.per_complex_a = counts_per_complex(rule, rt, 0, rs.seed_pat_a);
        rs.per_complex_b = counts_per_complex(rule, rt, 1, rs.seed_pat_b);
        // These two flags are the TWO-SLOT path's, and only its: they gate
        // bookkeeping (mol_data, percx_a/percx_b) that a rule with three or
        // more reactant patterns never builds, because
        // rescan_all_molecules_for_rule hands such a rule to nary_rescan
        // first.  An n-ary rule's context slots are classified from the same
        // ReactantTransforms in nary_setup and carried on NaryState, one per
        // slot (issue #42).  Clearing here is what keeps a pure-context n-ary
        // slot from half-entering the two-slot path, where an empty tally read
        // as a count would take the rule to zero propensity.
        if (rule.reactant_pattern_starts.size() > 2 || rule.molecularity > 2) {
          rs.per_complex_a = false;
          rs.per_complex_b = false;
        }
        // Does the collapse also have to decide a RATE (issue #52)?  Only
        // when the slot's local factor is evaluated per molecule and is not
        // the constant 1 the DOR1 normalization puts on the untagged side: a
        // complex-wide tag reads the same observable at every molecule of the
        // complex, so every instance it collapsed prices identically and the
        // cheap lowest-id representative is as good as any.
        rs.percx_canon_a = rs.per_complex_a && rule.rate_law.is_local &&
                           !rule.rate_law.unity_factor_a && rule.rate_law.local_arg_is_molecule;
        rs.percx_canon_b = rs.per_complex_b && rule.rate_law.type == RateLawType::FunctionProduct &&
                           rule.rate_law.is_local_b && !rule.rate_law.unity_factor_b &&
                           rule.rate_law.local_arg_is_molecule_b;
      }

      // For multi-molecule patterns, use full-match counting (scoped to
      // each reactant): count_multi_mol_fast collapses a slot's whole
      // matches on its reaction center (count_slot_instances, issue #88).
      // This subsumes the old pattern-automorphism correction for sym
      // non-reacting components — applying both would halve the rate.
      rs.fm_a = FastMatchSlot{};
      rs.fm_b = FastMatchSlot{};
      rs.use_multi_mol_count = (end_a - start_a > 1);
      if (rs.use_multi_mol_count) {
        rs.embedding_correction_a = 1.0;
        rs.pat_adj_a = build_pattern_adjacency(rule.reactant_pattern, start_a, end_a);
        // Candidate-B eligibility: only for the 2-mol-1-bond-fc template and
        // only for rules that don't need complex-expansion.  Disjoint patterns
        // are explicitly excluded.
        {
          std::string fm_reason;
          build_fastmatch_slot(rule.reactant_pattern, start_a, end_a, rs.seed_pat_a, rs.pat_adj_a,
                               model, rs.fm_a, kSelectReactantsProfile ? &fm_reason : nullptr);
          if (rs.fm_a.enabled && !fastmatch_counts_instances(rs.fm_a, rs.center_a, model)) {
            rs.fm_a.enabled = false;
            fm_reason = "center_collapses_seed_candidates";
          }
          if constexpr (kSelectReactantsProfile) {
            if (!rs.fm_a.enabled) {
              int const n_mols = end_a - start_a;
              int n_bonds = 0;
              for (int mi = start_a; mi < end_a; ++mi) {
                if (mi < static_cast<int>(rs.pat_adj_a.adj.size()))
                  n_bonds += static_cast<int>(rs.pat_adj_a.adj[mi].size());
              }
              n_bonds /= 2;
              fprintf(stderr, "[fm_reject A] rule=%zu name=%s mols=%d bonds=%d reason=%s\n",
                      static_cast<size_t>(&rule - model.rules.data()), rule.name.c_str(), n_mols,
                      n_bonds, fm_reason.empty() ? "unknown" : fm_reason.c_str());
            }
          }
        }

        // Detect disjoint patterns: BFS from seed through pattern adjacency.
        // If any pattern molecule in [start_a, end_a) is unreachable, the
        // pattern has disjoint molecules whose count_a depends on full complex
        // contents — incremental_update must expand affected_mols for this rule.
        {
          std::vector<bool> reached(end_a, false);
          reached[rs.seed_pat_a] = true;
          std::queue<int> q;
          q.push(rs.seed_pat_a);
          while (!q.empty()) {
            int const cur = q.front();
            q.pop();
            for (auto& e : rs.pat_adj_a.adj[cur]) {
              if (e.other_mol >= start_a && e.other_mol < end_a && !reached[e.other_mol]) {
                reached[e.other_mol] = true;
                q.push(e.other_mol);
              }
            }
          }
          rs.needs_complex_expansion = false;
          for (int mi = start_a; mi < end_a; ++mi) {
            if (!reached[mi]) {
              rs.needs_complex_expansion = true;
              break;
            }
          }
        }
      } else {
        // Single-mol patterns: embedding deduplication is done at count time
        // via count_embeddings_single's reacting_local parameter, which
        // subsumes the old pattern-automorphism correction and also handles
        // shorthand patterns like L(s!+,s) on molecules with more components
        // than the pattern specifies.
        rs.embedding_correction_a = 1.0;
      }

      if (rule.molecularity >= 2 && rule.reactant_pattern_starts.size() > 1) {
        int const start_b = rule.reactant_pattern_starts[1];
        int const end_b = static_cast<int>(rule.reactant_pattern.molecules.size());
        rs.use_multi_mol_count_b = (end_b - start_b > 1);
        if (rs.use_multi_mol_count_b) {
          rs.embedding_correction_b = 1.0;
          rs.pat_adj_b = build_pattern_adjacency(rule.reactant_pattern, start_b, end_b);
          // Slot B's count depends on the whole complex the same way slot A's
          // does when its molecules are not all bonded (issue #216).  Two-slot
          // rules only: past two slots, [start_b, end_b) runs on through every
          // later slot, and the n-ary path refuses a disconnected slot anyway.
          if (rule.reactant_pattern_starts.size() == 2 &&
              !nary_slot_connected(rule.reactant_pattern, start_b, end_b))
            rs.needs_complex_expansion = true;
          {
            std::string fm_reason;
            build_fastmatch_slot(rule.reactant_pattern, start_b, end_b, rs.seed_pat_b, rs.pat_adj_b,
                                 model, rs.fm_b, kSelectReactantsProfile ? &fm_reason : nullptr);
            if (rs.fm_b.enabled && !fastmatch_counts_instances(rs.fm_b, rs.center_b, model)) {
              rs.fm_b.enabled = false;
              fm_reason = "center_collapses_seed_candidates";
            }
            if constexpr (kSelectReactantsProfile) {
              if (!rs.fm_b.enabled) {
                int const n_mols = end_b - start_b;
                int n_bonds = 0;
                for (int mi = start_b; mi < end_b; ++mi) {
                  if (mi < static_cast<int>(rs.pat_adj_b.adj.size()))
                    n_bonds += static_cast<int>(rs.pat_adj_b.adj[mi].size());
                }
                n_bonds /= 2;
                fprintf(stderr, "[fm_reject B] rule=%zu name=%s mols=%d bonds=%d reason=%s\n",
                        static_cast<size_t>(&rule - model.rules.data()), rule.name.c_str(), n_mols,
                        n_bonds, fm_reason.empty() ? "unknown" : fm_reason.c_str());
              }
            }
          }
        } else {
          rs.embedding_correction_b = 1.0;
        }
      }

      nary_setup(ri);

      // The rescan below already elects representatives, so the election's
      // rank tables have to exist before it runs (issue #53).  Built at the
      // first rule that elects, which means a model without the construct
      // never builds them at all.
      if ((rs.percx_canon_a || rs.percx_canon_b) && canon_type_rank_.empty())
        build_canon_ranks();

      rescan_all_molecules_for_rule(ri);
    }

    // Build type→rule index
    int const n_types = static_cast<int>(model.molecule_types.size());
    type_to_rules.assign(n_types, {});
    dynamic_synthesis_rules.clear();
    dynamic_rate_rules.clear();
    global_dep_local_rules.clear();
    clock_rules.clear();
    clock_rules_affine = true;
    is_clock_rule.assign(n_rules, 0);
    for (int ri = 0; ri < n_rules; ++ri) {
      auto& rule = model.rules[ri];
      if (rule.rate_law.rate_tracks_time) {
        clock_rules.push_back(ri);
        clock_rules_affine = clock_rules_affine && rule.rate_law.rate_affine_in_time;
        is_clock_rule[ri] = 1;
      }
      if (rule.molecularity == 0) {
        if (rule.rate_law.is_dynamic)
          dynamic_synthesis_rules.push_back(ri);
        continue;
      }
      // Non-synthesis rules with dynamic (function/expression) rates need
      // propensity recomputation whenever rate-dependent observables change,
      // regardless of which molecule types were directly affected.
      if (rule.rate_law.is_dynamic && !rule.rate_law.is_local)
        dynamic_rate_rules.push_back(ri);
      // Local-rate counterpart (issue #38).  A local rate that reads a
      // moving global — bare observable, time, a global function over
      // either — changes for EVERY instance when that global moves, and no
      // molecule is marked affected by it.  Marking the rule needed is not
      // enough: incremental_update only revisits molecules in the affected
      // set, so each untouched instance would keep its stale per-molecule
      // rate.  These rules take a full rescan instead — on the events where
      // one of those globals really did move (issue #40); the watch starts
      // unprimed, so the first event after any init_rule_states rescans and
      // establishes the baseline.
      if (rule.rate_law.local_rate_tracks_global) {
        GlobalDepWatch w;
        w.rule_index = ri;
        w.always_dirty = rule.rate_law.global_dep_time || rule.rate_law.global_dep_opaque;
        w.obs_slots = rule.rate_law.global_dep_observables;
        w.last.assign(w.obs_slots.size(), 0.0);
        global_dep_local_rules.push_back(std::move(w));
      }
      int const seed_a = rule_states[ri].seed_pat_a;
      if (seed_a >= static_cast<int>(rule.reactant_pattern.molecules.size()))
        continue;
      int const type_a = rule.reactant_pattern.molecules[seed_a].type_index;
      if (type_a >= 0 && type_a < n_types)
        type_to_rules[type_a].push_back(ri);

      if (rule.molecularity >= 2 && rule.reactant_pattern_starts.size() > 1) {
        int const seed_b = rule_states[ri].seed_pat_b;
        if (seed_b >= 0 && seed_b < static_cast<int>(rule.reactant_pattern.molecules.size())) {
          int const type_b = rule.reactant_pattern.molecules[seed_b].type_index;
          if (type_b != type_a && type_b >= 0 && type_b < n_types)
            type_to_rules[type_b].push_back(ri);
        }
      }

      // Slots 2..n-1 of an n-ary rule (issue #24).  Without this a change to
      // a molecule matching only the third pattern would never reach the
      // rule, leaving its propensity stale.
      const auto& ns = rule_states[ri].nary;
      if (ns.enabled) {
        for (int slot = 2; slot < ns.n_slots; ++slot) {
          int const t = ns.slot_type_index[slot];
          if (t < 0 || t >= n_types)
            continue;
          auto& lst = type_to_rules[t];
          if (std::find(lst.begin(), lst.end(), ri) == lst.end())
            lst.push_back(ri);
        }
      }
    }
    rule_needed_buf.resize(n_rules, 0);
    build_site_index();

    // Compute max pattern diameter across all rules for BFS expansion limit
    max_pattern_depth = 0;
    for (int ri = 0; ri < n_rules; ++ri) {
      int const d = pattern_diameter(model.rules[ri].reactant_pattern);
      max_pattern_depth = std::max(d, max_pattern_depth);
    }

    // Bucket the pure-context slots by seed molecule type (issue #33), so the
    // per-event complex-move drain can skip a molecule whose type no rule
    // counts per complex — which in a model with no pure-context reactant at
    // all is every molecule, making the whole mechanism free there.
    percx_slots_by_type.assign(model.molecule_types.size(), {});
    any_percx = false;
    percx_canon_slots.clear();
    for (int ri = 0; ri < n_rules; ++ri) {
      auto& rule = model.rules[ri];
      auto& rs = rule_states[ri];
      // An n-ary rule carries its context slots on NaryState, and any number
      // of them (issue #42); the two-slot path carries at most the two.  The
      // drain reads the same bucket for both and dispatches on nary.enabled.
      if (rs.nary.enabled) {
        for (int slot = 0; slot < rs.nary.n_slots; ++slot) {
          if (rs.nary.slot_context[slot] == 0)
            continue;
          int const ti = rs.nary.slot_type_index[slot];
          if (ti < 0 || ti >= static_cast<int>(percx_slots_by_type.size()))
            continue;
          percx_slots_by_type[ti].emplace_back(ri, slot);
          any_percx = true;
        }
        continue;
      }
      for (int slot = 0; slot < 2; ++slot) {
        if (!(slot == 0 ? rs.per_complex_a : rs.per_complex_b))
          continue;
        int const seed = (slot == 0) ? rs.seed_pat_a : rs.seed_pat_b;
        if (seed < 0 || seed >= static_cast<int>(rule.reactant_pattern.molecules.size()))
          continue;
        int const ti = rule.reactant_pattern.molecules[seed].type_index;
        if (ti < 0 || ti >= static_cast<int>(percx_slots_by_type.size()))
          continue;
        percx_slots_by_type[ti].emplace_back(ri, slot);
        any_percx = true;
        if (slot == 0 ? rs.percx_canon_a : rs.percx_canon_b)
          percx_canon_slots.emplace_back(ri, slot);
      }
    }
    // Only now, with the canonical slots known, does the pool start logging
    // per-complex edits — the list has no reader in any other model, and the
    // mark it hangs off is on every structural mutator.
    pool.track_cx_edits_ = !percx_canon_slots.empty();
    // The pool appends to its move side-channel unconditionally; if nothing
    // reads it, drop whatever accumulated during seeding.
    pool.cx_moves_.clear();
    pool.cx_edits_.clear();

    // Precompute have_local_rules_ flag (Fix 3)
    have_local_rules_ = false;
    for (auto& rs : rule_states) {
      if (rs.has_local_rates) {
        have_local_rules_ = true;
        break;
      }
    }

    // Precompute any_needs_complex_expansion_ flag, and the components whose
    // state change alone has to expand the event to whole complexes: those
    // a disjoint slot tests a state of on a piece its seed's bonds do not
    // reach.  Flipping the E(s~0) of a complex changes `E(s~1).E(s~0)`'s
    // count at every E(s~1) of it, however far apart they sit (issue #216).
    // A state the seed's own piece tests is within max_pattern_depth of
    // every seed it can change, so the depth-limited recount covers it.
    any_needs_complex_expansion_ = false;
    cx_state_mask_.assign(model.molecule_types.size(), 0);
    for (int ri = 0; ri < n_rules; ++ri) {
      auto& rs = rule_states[ri];
      if (!rs.needs_complex_expansion)
        continue;
      any_needs_complex_expansion_ = true;
      const Rule& rule = model.rules[ri];
      // Past two slots slot_end(rule, 1) runs on through every later slot;
      // the n-ary path refuses a disconnected slot, so only A is looked at.
      int const n_slots = rule.reactant_pattern_starts.size() > 2 ? 1 : 2;
      for (int slot = 0; slot < n_slots; ++slot) {
        int const begin = slot_begin(rule, slot);
        int const end = slot_end(rule, slot);
        if (begin < 0 || end - begin <= 1 || nary_slot_connected(rule.reactant_pattern, begin, end))
          continue;
        mark_remote_states(rule.reactant_pattern, begin, end,
                           slot == 0 ? rs.seed_pat_a : rs.seed_pat_b, cx_state_mask_);
      }
    }

    // Establish a clean baseline for the delta-updated total_propensity.
    // The per-rule rescans above already credited each rs.propensity to
    // total_propensity via set_rule_propensity, but a fresh sum here makes
    // the post-init invariant unambiguous (and absorbs any prior stale
    // total left over from a re-init).
    recompute_total_propensity();
  }

  // --- N-ary reactant path (issues #24, #26) -------------------------------

  // Decide whether rule `rule_idx` takes the n-ary path, and if so build its
  // NaryState.  Uni- and bimolecular rules are left untouched on the
  // existing two-slot machinery.
  //
  // The path covers rules whose every reactant pattern is one connected
  // piece — `A + A + A`, `A + B + C`, `A(s,d!1).D(d!1) + A(s) + A(s)`, and so
  // on.  Shapes left out are refused at load time by scan_unsupported rather
  // than silently mis-simulated:
  //
  //   * a reactant pattern whose `.`-joined molecules are not bonded to each
  //     other (`A().B() + C + D`), which the sampler cannot place — see
  //     nary_slot_connected;
  //   * MM (NFsim itself requires exactly 2 reactants), local-function and
  //     FunctionProduct rate laws, all of which are defined on 1-2 slots.
  void nary_setup(int rule_idx) {
    auto& rule = model.rules[rule_idx];
    auto& ns = rule_states[rule_idx].nary;
    ns = NaryState{};

    int const n = rule.molecularity;
    if (n < 3)
      return;

    // Safety net for issue #24's actual failure mode.  A rule of >= 3
    // reactant patterns that does NOT get an n-ary state falls through to
    // the two-slot machinery, where slot B swallows patterns 2..n into one
    // bond-free pattern that scores zero embeddings — the rule holds zero
    // propensity and never fires, with mass still conserved, so the
    // trajectory looks valid.  That is precisely the silence this issue was
    // about.
    //
    // scan_unsupported() is expected to have refused such a model at load,
    // but it reaches that verdict from the raw XML while the decision here
    // is made on the parsed Rule.  Rather than trust the two to agree
    // forever, say so on stderr unconditionally: if the load-time check
    // ever misses a shape, the run is still loud instead of quietly wrong.
    // (A throw would be wrong — it would break the documented
    // --ignore-unsupported contract of running with the rule inert.)
    if (!nary_shape_supported(rule)) {
      fprintf(stderr,
              "WARN: rule '%s' (%s) has %d reactant patterns in a shape the "
              "engine does not implement — it will never fire. The rest of "
              "the model still simulates, and mass stays conserved, so the "
              "trajectory will look valid. See issue #24.\n",
              rule.id.c_str(), rule.name.c_str(), n);
      return;
    }

    int const n_mols = static_cast<int>(rule.reactant_pattern.molecules.size());

    ns.enabled = true;
    ns.n_slots = n;
    ns.counts.assign(n, {});
    ns.slot_start.assign(n, 0);
    ns.slot_end.assign(n, 0);
    ns.slot_seed.assign(n, 0);
    ns.slot_multi.assign(n, 0);
    ns.slot_walk.assign(n, 0);
    ns.slot_adj.assign(n, PatternAdj{});
    ns.slot_type_index.assign(n, -1);
    ns.center.assign(n, SlotCenter{});
    ns.reacting_local.assign(n, {});
    ns.seed_in_center.assign(n, 0);
    ns.subset_totals.assign(std::size_t{1} << n, 0.0);
    ns.slot_context.assign(n, 0);
    ns.percx.assign(n, PerCxTally{});
    ns.raw.assign(n, {});
    ns.cx_of.assign(n, {});
    ns.slot_totals.assign(n, 0.0);
    ns.partitions = build_nary_partitions(n);
    ns.fenwick.resize(n);
    ns.use_fenwick.assign(n, 0);

    for (int slot = 0; slot < n; ++slot) {
      ns.slot_start[slot] = rule.reactant_pattern_starts[slot];
      ns.slot_end[slot] = (slot + 1 < n) ? rule.reactant_pattern_starts[slot + 1] : n_mols;
      if (ns.slot_end[slot] - ns.slot_start[slot] > 1) {
        ns.slot_multi[slot] = 1;
        // Bond adjacency for the slot's own sub-range, as the two-slot path
        // builds pat_adj_a/_b.  Drives both count_multi_mol_fast and the
        // sampler's resolve_pattern_context.  (The 2-mol-1-bond FastMatchSlot
        // specialization is deliberately not wired up here: n-ary rules are
        // not a hot path, and the generic counter is the reference the
        // specialization is checked against.)
        ns.slot_adj[slot] =
            build_pattern_adjacency(rule.reactant_pattern, ns.slot_start[slot], ns.slot_end[slot]);
      }
    }

    // Each slot's reaction center, its seed (issue #88 — see slot_seed; an
    // n-ary rule carries no local function, so no tag), and the reacting
    // components on that seed, mirroring the two-slot path.  The reacting
    // components drive embedding deduplication in count_embeddings_single
    // for a single-molecule slot; a multi-molecule slot collapses whole
    // matches on its center instead.
    for (int slot = 0; slot < n; ++slot) {
      ns.center[slot] = slot_center(rule, ns.slot_start[slot], ns.slot_end[slot]);
      int const mi = slot_seed(ns.slot_start[slot], ns.slot_end[slot], ns.center[slot], -1);
      ns.slot_seed[slot] = mi;
      ns.slot_type_index[slot] = rule.reactant_pattern.molecules[mi].type_index;
      for (const auto& [cmi, local] : ns.center[slot].comps)
        if (cmi == mi)
          ns.reacting_local[slot].push_back(local);
      std::sort(ns.reacting_local[slot].begin(), ns.reacting_local[slot].end());
      ns.seed_in_center[slot] = ns.center[slot].has_mol(mi) ? 1 : 0;
      ns.slot_walk[slot] =
          ns.slot_multi[slot] != 0 && ns.center[slot].empty() &&
                  slot_has_partner_choice(model, rule.reactant_pattern, ns.slot_start[slot],
                                          ns.slot_end[slot], mi)
              ? 1
              : 0;
    }

    // Which slots are counted per complex — pure context (issue #42), or a
    // whole species the rule deletes.  Read from the same derivation the
    // two-slot path uses, which already answers for every reactant pattern
    // rather than just the first two — engine.cpp simply refused to act on
    // slots 2..n-1 until this state existed to hold the answer.
    // counts_per_complex is false for a rule whose operations could not all
    // be resolved to a reactant pattern, so an unresolved endpoint keeps the
    // conservative per-molecule count rather than halving a real rate.
    {
      ReactantTransforms const rt = reactant_pattern_transforms(rule);
      for (int slot = 0; slot < n; ++slot) {
        if (!counts_per_complex(rule, rt, slot, ns.slot_seed[slot]))
          continue;
        ns.slot_context[slot] = 1;
        ns.any_context = true;
      }
    }
  }

  // Does the match a multi-molecule reactant pattern resolved to actually
  // stand up?  resolve_pattern_context walks bonds greedily out of the seed
  // and does not re-check a molecule it has already placed, so a pattern
  // with a ring can come back with a bond unsatisfied; nor does it require
  // the pattern's molecules to be distinct from one another.
  // count_multi_mol_fast checks both while counting, so checking them here
  // too keeps the set of acceptable seed embeddings the same size as the
  // count that weighted the draw — which is what makes the realized rate
  // exact.  Used by both the bimolecular and the n-ary sampler; `start` /
  // `end` bound the pattern's own molecules.
  bool slot_match_valid(const Rule& rule, int start, int end, const ReactionMatch& m) const {
    for (int i = start; i < end; ++i) {
      if (m.mol_ids[i] < 0)
        return false;
      for (int j = i + 1; j < end; ++j)
        if (m.mol_ids[i] == m.mol_ids[j])
          return false;
    }
    // Every pattern bond inside the slot must be realized between the
    // components the match picked.  The skip-then-test loop reads more
    // clearly than std::all_of over a lambda with two range guards.
    int const flat_start = rule.reactant_pattern.flat_index(start, 0);
    int const flat_end = rule.reactant_pattern.flat_index(end, 0);
    for (const auto& bond : rule.reactant_pattern.bonds) { // NOLINT(readability-use-anyofallof)
      if (bond.comp_flat_a < flat_start || bond.comp_flat_a >= flat_end)
        continue;
      if (bond.comp_flat_b < flat_start || bond.comp_flat_b >= flat_end)
        continue;
      int const ca = m.comp_ids[bond.comp_flat_a];
      int const cb = m.comp_ids[bond.comp_flat_b];
      if (ca < 0 || cb < 0 || pool.component(ca).bond_partner != cb)
        return false;
    }
    return true;
  }

  // Embeddings of slot `slot`'s reactant pattern seeded at molecule `mid`.
  // Single-molecule slots take the plain per-molecule counter; a `.`-joined
  // complex takes the same multi-molecule counter the bimolecular path uses
  // for its own slots (issue #26).
  int nary_slot_count(const Rule& rule, const NaryState& ns, int slot, int mid) {
    int const seed = ns.slot_seed[slot];
    if (ns.slot_multi[slot] == 0)
      return count_embeddings_single(pool, mid, rule.reactant_pattern.molecules[seed], model,
                                     nullptr, ns.seed_dedup(slot));
    if (ns.slot_walk[slot] != 0)
      return count_ctx_walk(pool, mid, rule.reactant_pattern, model, ns.slot_start[slot],
                            ns.slot_end[slot], seed, ns.slot_adj[slot], ns.slot_context[slot] != 0);
    return count_multi_mol_fast(pool, mid, rule.reactant_pattern, model, ns.slot_start[slot],
                                ns.slot_end[slot], seed, ns.slot_adj[slot], &cm_profile_,
                                &cmm_fc_profile_, /*fm=*/nullptr, &ns.center[slot]);
  }

  // --- Per-complex tallies for an n-ary rule's context slots (issue #42) ---
  //
  // The same tally and the same representative rule as the two-slot path,
  // against different storage: an n-ary rule never builds `mol_data` —
  // rescan_all_molecules_for_rule hands it straight to nary_rescan, before
  // that bookkeeping starts — so a slot's match count and its membership
  // record live in NaryState's own per-slot vectors instead.  `rate_sum` has
  // no counterpart at all: nary_shape_supported refuses a local function, so
  // there is no DOR case here to arbitrate.

  static void nary_percx_grow(NaryState& ns, int slot, int mid) {
    if (mid >= static_cast<int>(ns.raw[slot].size()))
      ns.raw[slot].resize(mid + 1, 0);
    if (mid >= static_cast<int>(ns.cx_of[slot].size()))
      ns.cx_of[slot].resize(mid + 1, -1);
  }

  // Is `mid` the representative of the complex this slot credits it to?  This
  // is c_j(mid) for a context slot — see the NaryState comment for why the
  // per-complex count is carried as an indicator on one molecule.
  static int nary_percx_indicator(const NaryState& ns, int slot, int mid) {
    if (mid < 0 || mid >= static_cast<int>(ns.cx_of[slot].size()))
      return 0;
    int const cx = ns.cx_of[slot][mid];
    if (cx < 0)
      return 0;
    auto it = ns.percx[slot].entries.find(cx);
    return (it != ns.percx[slot].entries.end() && it->second.rep == mid) ? 1 : 0;
  }

  // Lowest molecule id this slot counts inside `cx`.  Membership is read off
  // the tally's own record, exactly as percx_find_rep reads it, so a molecule
  // that has already been retired from the slot cannot be elected.
  int nary_percx_find_rep(const NaryState& ns, int slot, int cx) const {
    int best = -1;
    for (int const m : pool.molecules_in_complex(cx)) {
      if (m >= static_cast<int>(ns.cx_of[slot].size()))
        continue;
      if (ns.cx_of[slot][m] != cx)
        continue;
      if (best < 0 || m < best)
        best = m;
    }
    return best;
  }

  // Bring one context slot's tally in line with the pool for `mid`, appending
  // every molecule whose representative status changed to `moved` — the
  // caller owes those molecules a re-fold, since the indicator IS the count.
  // The raw match count is read, not recomputed: the complex-move drain calls
  // this for molecules a merge or split relocated without touching a bond of
  // theirs, and those still match exactly what they matched before.
  void nary_percx_sync(NaryState& ns, int slot, int mid, std::vector<int>& moved) const {
    nary_percx_grow(ns, slot, mid);
    PerCxTally& t = ns.percx[slot];
    int& cur = ns.cx_of[slot][mid];
    bool const live = mid < pool.molecule_count() && pool.molecule(mid).active;
    int const want = (live && ns.raw[slot][mid] > 0) ? pool.complex_of(mid) : -1;
    if (cur == want)
      return;

    if (cur >= 0) {
      int const from = cur;
      cur = -1; // before find_rep, which reads it — see percx_sync
      auto it = t.entries.find(from);
      if (it != t.entries.end()) {
        int const old_rep = it->second.rep;
        if (--it->second.hits > 0) {
          if (old_rep == mid) {
            it->second.rep = nary_percx_find_rep(ns, slot, from);
            moved.push_back(mid);
            if (it->second.rep >= 0)
              moved.push_back(it->second.rep);
          }
        } else {
          // Complex holds no match any more: swap-erase it out of the dense
          // list so the count stays list.size().
          int const pos = it->second.pos;
          int const back = t.list.back();
          t.list[pos] = back;
          t.list.pop_back();
          auto bit = t.entries.find(back);
          if (bit != t.entries.end())
            bit->second.pos = pos;
          t.entries.erase(from);
          if (old_rep >= 0)
            moved.push_back(old_rep);
        }
      }
    }

    cur = want;
    if (want < 0)
      return;

    PerCxTally::Entry& e = t.entries[want];
    if (e.hits == 0) {
      e.pos = static_cast<int>(t.list.size());
      t.list.push_back(want);
      e.rep = -1;
    }
    ++e.hits;
    if (e.rep < 0 || mid < e.rep) {
      if (e.rep >= 0)
        moved.push_back(e.rep);
      e.rep = mid;
      moved.push_back(mid);
    }
  }

  // Subtract / add one molecule's contribution to every subset total.  Every
  // count change is bracketed by these two, one molecule at a time, so a
  // representative moving between two molecules is two separate brackets and
  // never a half-applied one.
  static void nary_totals_sub(NaryState& ns, int mid) {
    uint32_t const n_masks = uint32_t{1} << ns.n_slots;
    for (uint32_t mask = 1; mask < n_masks; ++mask)
      ns.subset_totals[mask] -= nary_mol_product(ns, mid, mask);
  }
  static void nary_totals_add(NaryState& ns, int mid) {
    uint32_t const n_masks = uint32_t{1} << ns.n_slots;
    for (uint32_t mask = 1; mask < n_masks; ++mask)
      ns.subset_totals[mask] += nary_mol_product(ns, mid, mask);
  }

  // Write one slot count, keeping that slot's Fenwick sampler in step.
  static void nary_set_count(NaryState& ns, int slot, int mid, int new_count) {
    int const old_count = ns.counts[slot][mid];
    if (new_count == old_count)
      return;
    ns.counts[slot][mid] = new_count;
    if (ns.use_fenwick[slot] == 0)
      return;
    // Growing the tree in place would leave new ancestor nodes at zero,
    // silently truncating prefix sums — rebuild from the counts, as the a/b
    // path does.
    if (mid >= ns.fenwick[slot].n) {
      int const new_n = std::max(mid + 1, ns.fenwick[slot].n * 2);
      ns.fenwick[slot].init(new_n);
      for (int m = 0; m < static_cast<int>(ns.counts[slot].size()); ++m)
        if (ns.counts[slot][m] > 0)
          ns.fenwick[slot].update(m, ns.counts[slot][m]);
      return;
    }
    ns.fenwick[slot].update(mid, new_count - old_count);
  }

  // Re-derive every context slot's indicator at one molecule and fold the
  // change into the subset totals.  Used for the molecules a representative
  // change moved, which are not otherwise part of the event at all.
  static void nary_refold_context(NaryState& ns, int mid) {
    if (mid < 0)
      return;
    for (int slot = 0; slot < ns.n_slots; ++slot)
      if (mid >= static_cast<int>(ns.counts[slot].size()))
        ns.counts[slot].resize(mid + 1, 0);
    nary_totals_sub(ns, mid);
    for (int slot = 0; slot < ns.n_slots; ++slot)
      if (ns.slot_context[slot] != 0)
        nary_set_count(ns, slot, mid, nary_percx_indicator(ns, slot, mid));
    nary_totals_add(ns, mid);
    for (int slot = 0; slot < ns.n_slots; ++slot)
      ns.slot_totals[slot] = ns.subset_totals[uint32_t{1} << slot];
  }

  // A molecule the pool moved between complexes, for every context slot its
  // type can seed on this rule.  The n-ary half of percx_sync_all_slots.
  // Returns whether any slot count moved, which is when the propensity can.
  bool nary_percx_moved(int rule_idx, int slot, int mid) {
    auto& ns = rule_states[rule_idx].nary;
    nary_moved_scratch_.clear();
    nary_percx_sync(ns, slot, mid, nary_moved_scratch_);
    bool const moved = !nary_moved_scratch_.empty();
    for (int const m : nary_moved_scratch_)
      nary_refold_context(ns, m);
    nary_moved_scratch_.clear();
    return moved;
  }

  std::vector<int> nary_moved_scratch_;

  // Full rescan of every slot's per-molecule counts, rebuilding the subset
  // totals from scratch.  Called from rescan_all_molecules_for_rule.
  void nary_rescan(int rule_idx) {
    auto& rule = model.rules[rule_idx];
    auto& rs = rule_states[rule_idx];
    auto& ns = rs.nary;

    int const pool_size = pool.molecule_count();
    for (int slot = 0; slot < ns.n_slots; ++slot)
      ns.counts[slot].assign(pool_size, 0);
    std::fill(ns.subset_totals.begin(), ns.subset_totals.end(), 0.0);
    std::fill(ns.slot_totals.begin(), ns.slot_totals.end(), 0.0);
    if (ns.any_context) {
      for (int slot = 0; slot < ns.n_slots; ++slot) {
        if (ns.slot_context[slot] == 0)
          continue;
        ns.percx[slot].clear();
        ns.raw[slot].assign(pool_size, 0);
        ns.cx_of[slot].assign(pool_size, -1);
      }
    }

    for (int slot = 0; slot < ns.n_slots; ++slot) {
      for (int const mid : pool.molecules_of_type(ns.slot_type_index[slot])) {
        if (mid < 0 || mid >= pool_size || !pool.molecule(mid).active)
          continue;
        int const c = nary_slot_count(rule, ns, slot, mid);
        if (ns.slot_context[slot] == 0) {
          ns.counts[slot][mid] = c;
          continue;
        }
        // Context slot: the embedding count decides tally membership, and
        // membership decides who represents the complex.  Counts are written
        // once the whole slot has been walked, since the representative is
        // not settled until then.
        ns.raw[slot][mid] = c;
        nary_percx_sync(ns, slot, mid, nary_moved_scratch_);
      }
      nary_moved_scratch_.clear();
      if (ns.slot_context[slot] == 0)
        continue;
      for (int const cx : ns.percx[slot].list) {
        auto it = ns.percx[slot].entries.find(cx);
        if (it != ns.percx[slot].entries.end() && it->second.rep >= 0)
          ns.counts[slot][it->second.rep] = 1;
      }
    }

    // T_B = Σ_m Π_{i∈B} c_i(m) over every non-empty subset.
    uint32_t const n_masks = uint32_t{1} << ns.n_slots;
    for (int mid = 0; mid < pool_size; ++mid) {
      for (uint32_t mask = 1; mask < n_masks; ++mask)
        ns.subset_totals[mask] += nary_mol_product(ns, mid, mask);
    }
    for (int slot = 0; slot < ns.n_slots; ++slot)
      ns.slot_totals[slot] = ns.subset_totals[uint32_t{1} << slot];

    // Per-slot Fenwick samplers for large populations, matching the
    // FENWICK_THRESHOLD policy the two-slot path uses.
    for (int slot = 0; slot < ns.n_slots; ++slot) {
      ns.fenwick[slot].clear();
      ns.use_fenwick[slot] = 0;
      if (static_cast<int>(pool.molecules_of_type(ns.slot_type_index[slot]).size()) <=
          FENWICK_THRESHOLD)
        continue;
      ns.fenwick[slot].init(std::max(pool_size, 1));
      ns.use_fenwick[slot] = 1;
      for (int const mid : pool.molecules_of_type(ns.slot_type_index[slot])) {
        if (mid < 0 || mid >= pool_size || !pool.molecule(mid).active)
          continue;
        if (ns.counts[slot][mid] > 0)
          ns.fenwick[slot].update(mid, ns.counts[slot][mid]);
      }
    }
  }

  // Π_{i ∈ mask} c_i(mid).
  static double nary_mol_product(const NaryState& ns, int mid, uint32_t mask) {
    double p = 1.0;
    for (int slot = 0; slot < ns.n_slots; ++slot) {
      if ((mask & (uint32_t{1} << slot)) == 0)
        continue;
      int const c = ns.count_for(slot, mid);
      if (c == 0)
        return 0.0;
      p *= c;
    }
    return p;
  }

  // Recompute every slot count for one molecule and fold the delta into the
  // subset totals.  This is the incremental counterpart of nary_rescan; cost
  // is 2^n multiply-adds rather than a pool scan.
  void nary_update_mol(int rule_idx, int mid) {
    auto& rule = model.rules[rule_idx];
    auto& rs = rule_states[rule_idx];
    auto& ns = rs.nary;
    if (mid < 0)
      return;

    for (int slot = 0; slot < ns.n_slots; ++slot) {
      if (mid >= static_cast<int>(ns.counts[slot].size()))
        ns.counts[slot].resize(mid + 1, 0);
    }

    bool const live = (mid < pool.molecule_count()) && pool.molecule(mid).active;

    // Context slots settle their tallies first (issue #42).  The count this
    // molecule carries for such a slot is not its embedding count but whether
    // it represents its complex, and that is not knowable until membership is
    // in: a molecule that stops matching hands the representation to another
    // molecule, which is not part of this event and would otherwise keep a
    // stale zero.  Collect those here, apply them below.
    nary_moved_scratch_.clear();
    if (ns.any_context) {
      for (int slot = 0; slot < ns.n_slots; ++slot) {
        if (ns.slot_context[slot] == 0)
          continue;
        nary_percx_grow(ns, slot, mid);
        ns.raw[slot][mid] = (live && pool.molecule(mid).type_index == ns.slot_type_index[slot])
                                ? nary_slot_count(rule, ns, slot, mid)
                                : 0;
        nary_percx_sync(ns, slot, mid, nary_moved_scratch_);
      }
    }

    nary_totals_sub(ns, mid);
    for (int slot = 0; slot < ns.n_slots; ++slot) {
      int new_count = 0;
      if (ns.any_context && ns.slot_context[slot] != 0)
        new_count = nary_percx_indicator(ns, slot, mid);
      else if (live && pool.molecule(mid).type_index == ns.slot_type_index[slot])
        new_count = nary_slot_count(rule, ns, slot, mid);
      nary_set_count(ns, slot, mid, new_count);
    }
    nary_totals_add(ns, mid);

    for (int const m : nary_moved_scratch_)
      if (m != mid)
        nary_refold_context(ns, m);
    nary_moved_scratch_.clear();

    for (int slot = 0; slot < ns.n_slots; ++slot)
      ns.slot_totals[slot] = ns.subset_totals[uint32_t{1} << slot];
  }

  // Draw one molecule for `slot`, weighted by its embedding count.
  int nary_sample_slot(const NaryState& ns, int slot) {
    double const total = ns.slot_totals[slot];
    if (total <= 0)
      return -1;

    if (ns.use_fenwick[slot] != 0) {
      double const r = uniform() * total;
      int const mid = ns.fenwick[slot].find(r);
      if (mid >= 0 && mid < pool.molecule_count() && pool.molecule(mid).active &&
          ns.count_for(slot, mid) > 0)
        return mid;
      // Fenwick can land off the end on rounding; fall through to the scan.
    }

    double r = uniform() * total;
    for (int const mid : pool.molecules_of_type(ns.slot_type_index[slot])) {
      if (mid < 0 || mid >= pool.molecule_count() || !pool.molecule(mid).active)
        continue;
      double const w = ns.count_for(slot, mid);
      if (w <= 0)
        continue;
      r -= w;
      if (r <= 0)
        return mid;
    }
    // Floating-point drift past the end: return the last eligible molecule.
    for (auto it = pool.molecules_of_type(ns.slot_type_index[slot]).rbegin();
         it != pool.molecules_of_type(ns.slot_type_index[slot]).rend(); ++it) {
      int const mid = *it;
      if (mid >= 0 && mid < pool.molecule_count() && pool.molecule(mid).active &&
          ns.count_for(slot, mid) > 0)
        return mid;
    }
    return -1;
  }

  // --- Pure-context per-complex tallies (issue #33) -------------------------
  //
  // Every mutation of a pure-context slot's membership funnels through
  // percx_sync(), which compares the tally's own record of where a molecule is
  // counted (PerMolRuleData::percx_cx_*) against where it should be counted
  // now.  Both callers — a recomputed match count, and a molecule whose
  // complex changed underneath it — are the same operation from the tally's
  // point of view, so there is one path and not two.

  // Which (rule, slot) pairs count per complex, bucketed by the slot's seed
  // molecule type.  Empty for every type in a model whose rules all transform
  // their reactants, which is what keeps the drain below free there.
  std::vector<std::vector<std::pair<int, int>>> percx_slots_by_type;
  bool any_percx = false;
  std::vector<int> percx_moved_scratch;

  // The (rule, slot) pairs whose representative comes from the complex's
  // canonical form (issue #52).  Empty for every model that does not put a
  // per-molecule local function tag on a pure-context reactant pattern, and
  // that emptiness is what keeps the canonicalizer off the event loop there.
  std::vector<std::pair<int, int>> percx_canon_slots;
  std::vector<int> percx_edit_scratch;

  // The canonicalizer's integer entry point and everything it needs
  // (issue #53).  Electing a representative asks the canonicalizer for one
  // permutation and throws the rest away; going through ComplexGraph to get
  // it meant building a std::string per molecule and per bonded component
  // and interning them through a std::map, on every edit of a tagged
  // complex.  These describe the same complex in ranks instead, so the
  // election costs no allocation at all once the buffers are warm.
  //
  // The ranks are NOT the engine's own indices: they have to sort the way
  // the color strings do or the two entry points would elect different
  // molecules.  canonical::rank_* is what derives them, and it is deliberately
  // the only place that correspondence is written down.  Built by
  // build_canon_ranks() when the first canonical slot is registered, and
  // read-only afterwards — molecule types cannot change mid-session.
  std::vector<int> canon_type_rank_;  // model type_index -> rank
  std::vector<int> canon_comp_first_; // model type_index -> base into the two below
  std::vector<int> canon_comp_name_rank_;
  std::vector<int> canon_state_first_;    // flat comp index -> base into ranks
  std::vector<int> canon_state_rank_;     // flat (comp, state_index) -> rank
  int canon_stateless_rank_ = 0;          // the rank of "", for a stateless component
  mutable canonical::Workspace canon_ws_; // reused refinement buffers
  mutable canonical::RankedComplex canon_rc_;
  mutable std::vector<int> canon_order_;
  mutable std::vector<int> canon_comp_slot_; // global comp id -> index within canon_rc_

  // The rebuild below elects representatives the cheap way and lets
  // percx_resum_rates canonicalize each complex once at the end, rather than
  // once per molecule that joins the tally on the way there.
  bool percx_rebuilding = false;

  static PerCxTally& tally_of(RuleState& rs, int slot) {
    return (slot != 0) ? rs.percx_b : rs.percx_a;
  }
  static int& percx_cx_of(PerMolRuleAux& ax, int slot) {
    return (slot != 0) ? ax.percx_cx_b : ax.percx_cx_a;
  }
  static bool percx_canon_of(const RuleState& rs, int slot) {
    return (slot != 0) ? rs.percx_canon_b : rs.percx_canon_a;
  }
  static int count_of(const PerMolRuleData& md, int slot) {
    return (slot != 0) ? md.count_b : md.count_a;
  }
  // The local rate priced for this molecule on this slot.  Zero for a rule
  // with no local function, which keeps rate_sum trivially 0 there.
  static double percx_rate_of(const RuleState& rs, const PerMolRuleAux& ax, int slot) {
    if (!rs.has_local_rates)
      return 0.0;
    return (slot != 0) ? ax.local_rate_b : ax.local_rate;
  }

  // Re-sum `cx`'s representative rate into rate_sum.  Called on every rep
  // change and whenever the sitting rep's local rate is recomputed.
  static void percx_refresh_rate(RuleState& rs, int slot, int cx) {
    PerCxTally& t = tally_of(rs, slot);
    auto it = t.entries.find(cx);
    if (it == t.entries.end())
      return;
    double const nv = (it->second.rep >= 0 && it->second.rep < static_cast<int>(rs.mol_aux.size()))
                          ? percx_rate_of(rs, rs.mol_aux[it->second.rep], slot)
                          : 0.0;
    t.rate_sum += nv - it->second.rep_rate;
    rs.percx_drift[slot].wrote(t.rate_sum);
    it->second.rep_rate = nv;
  }

  // Is molecule `m` one of the matches this slot currently credits to `cx`?
  // Membership is read off the tally's own record rather than off the match
  // count, so a molecule that has moved but not yet been re-synced cannot be
  // promoted into a complex it is no longer credited to.
  static bool percx_holds(RuleState& rs, int slot, int cx, int m) {
    return m >= 0 && m < static_cast<int>(rs.mol_aux.size()) &&
           percx_cx_of(rs.mol_aux[m], slot) == cx;
  }

  // Rank every name in the model the way the canonical color strings order
  // them, so the election can describe a complex in integers (issue #53).
  // Model-wide rather than per-complex: only the RELATIVE order of the
  // ranks matters, and a table that covers every name covers every subset
  // of them.  Run once, off the event loop.
  void build_canon_ranks() {
    int const n_types = static_cast<int>(model.molecule_types.size());
    std::vector<std::string> type_names;
    type_names.reserve(n_types);
    for (const auto& mt : model.molecule_types)
      type_names.push_back(mt.name);
    canon_type_rank_ = canonical::rank_molecule_type_names(type_names);

    // Component names and state strings both flatten across the whole model:
    // two molecule types sharing a component name compare their states
    // against each other inside one color string, so the state universe has
    // to be global too.  "" goes in last and is the stateless rank.
    canon_comp_first_.assign(n_types + 1, 0);
    std::vector<std::string> comp_names;
    std::vector<std::string> state_names;
    std::vector<int> state_first;
    for (int ti = 0; ti < n_types; ++ti) {
      canon_comp_first_[ti] = static_cast<int>(comp_names.size());
      for (const auto& ct : model.molecule_types[ti].components) {
        comp_names.push_back(ct.name);
        state_first.push_back(static_cast<int>(state_names.size()));
        for (const auto& s : ct.allowed_states)
          state_names.push_back(s);
      }
    }
    canon_comp_first_[n_types] = static_cast<int>(comp_names.size());
    state_first.push_back(static_cast<int>(state_names.size()));
    state_names.emplace_back(); // the stateless "" — ranks first, by construction

    canon_comp_name_rank_ = canonical::rank_component_names(comp_names);
    canon_state_rank_ = canonical::rank_state_names(state_names);
    canon_stateless_rank_ = canon_state_rank_.back();
    canon_state_first_ = std::move(state_first);
  }

  // Restate `mol_ids` — one connected complex — as a RankedComplex, in
  // buffers the next call reuses.  The integer twin of extract_complex; the
  // two must describe isomorphic graphs, or the election would answer for a
  // different complex than the label does.
  void build_ranked_complex(const std::vector<int>& mol_ids) const {
    canon_rc_.clear();
    // Grown, never refilled: the slot of a component outside this complex is
    // never read, so stale entries cost nothing, and growing leaves the
    // vector's geometric reallocation to absorb a pool that keeps expanding.
    if (static_cast<int>(canon_comp_slot_.size()) < pool.component_slot_count())
      canon_comp_slot_.resize(pool.component_slot_count(), -1);
    for (int const mid : mol_ids) {
      const auto& mol = pool.molecule(mid);
      int const base = canon_comp_first_[mol.type_index];
      canon_rc_.molecules.push_back({canon_type_rank_[mol.type_index], canon_rc_.component_count(),
                                     static_cast<int>(mol.comp_ids.size())});
      for (int li = 0; li < static_cast<int>(mol.comp_ids.size()); ++li) {
        int const cid = mol.comp_ids[li];
        int const si = pool.component(cid).state_index;
        int const sbase = canon_state_first_[base + li];
        int const state_rank = (si >= 0 && sbase + si < canon_state_first_[base + li + 1])
                                   ? canon_state_rank_[sbase + si]
                                   : canon_stateless_rank_;
        canon_comp_slot_[cid] = canon_rc_.component_count();
        canon_rc_.components.push_back({canon_comp_name_rank_[base + li], state_rank, -1});
      }
    }
    // Every component of the complex now has a slot, so the bond pass can
    // resolve both endpoints without a lookup table — a complex is closed
    // under its own bonds.  Each bond is written once, from its lower-id end.
    for (int const mid : mol_ids) {
      for (int const cid : pool.molecule(mid).comp_ids) {
        int const partner = pool.component(cid).bond_partner;
        if (partner > cid) {
          int const a = canon_comp_slot_[cid];
          int const b = canon_comp_slot_[partner];
          canon_rc_.components[a].partner = b;
          canon_rc_.components[b].partner = a;
        }
      }
    }
  }

  // Lowest live molecule id this slot counts inside `cx`.
  int percx_lowest_rep(RuleState& rs, int slot, int cx) const {
    int best = -1;
    for (int const m : pool.molecules_in_complex(cx)) {
      if (!percx_holds(rs, slot, cx, m))
        continue;
      if (best < 0 || m < best)
        best = m;
    }
    return best;
  }

  // The molecule that represents `cx` for this slot.  Only runs when the
  // sitting rep drops out or the complex is edited, which is rare next to the
  // count updates.
  //
  // Lowest live matching id, unless the slot prices per molecule — then which
  // one is observable, and the answer has to be a property of the species
  // rather than of pool history, so it comes from the complex's canonical
  // ordering (issue #52).  `mol_order` walks the complex in the order the
  // canonical label writes it, so the first member it names that this slot
  // still holds is the canonically-first match; that is the molecule BNG2's
  // network expansion evaluates the tagged observable at.
  //
  // `hits` is the caller's count of matches inside `cx`.  At one match there
  // is no election to hold — the two rules name the same molecule — so the
  // canonicalizer is not asked, which is what keeps a single-subunit context
  // pattern (the common shape) on the integer path even when the rule prices
  // per molecule.
  int percx_find_rep(RuleState& rs, int slot, int cx, int hits) const {
    if (hits <= 1 || !percx_canon_of(rs, slot))
      return percx_lowest_rep(rs, slot, cx);
    const auto& members = pool.molecules_in_complex(cx);
    // The integer entry point answers whenever refinement alone separates
    // the complex's molecules, which is all but the genuinely symmetric ones
    // (issue #53).  Where it declines — a ring, a homo-oligomer — the
    // canonical order is the one belonging to the lexicographically minimal
    // render, so only the strings can pick it and the ComplexGraph path
    // stands; the two answer identically either way.
    build_ranked_complex(members);
    if (!canonical::canonical_order_fast(canon_rc_, canon_ws_, canon_order_))
      canon_order_ = canonical::canonical_order(extract_complex(pool, model, members));
    for (int const pos : canon_order_) {
      if (pos < 0 || pos >= static_cast<int>(members.size()))
        continue;
      if (percx_holds(rs, slot, cx, members[pos]))
        return members[pos];
    }
    return -1;
  }

  void percx_add(RuleState& rs, int slot, int cx, int mid) const {
    PerCxTally& t = tally_of(rs, slot);
    PerCxTally::Entry& e = t.entries[cx];
    if (e.hits == 0) {
      e.pos = static_cast<int>(t.list.size());
      t.list.push_back(cx);
      e.rep = -1;
      e.rep_rate = 0.0;
    }
    ++e.hits;
    if (percx_canon_of(rs, slot) && !percx_rebuilding && e.hits > 1) {
      // Canonical order is not id order, so a joiner can displace the sitting
      // rep from either side and there is no cheap compare to make: re-derive.
      int const r = percx_find_rep(rs, slot, cx, e.hits);
      if (r != e.rep) {
        e.rep = r;
        percx_refresh_rate(rs, slot, cx);
      }
      return;
    }
    if (e.rep < 0 || mid < e.rep) {
      e.rep = mid;
      percx_refresh_rate(rs, slot, cx);
    }
  }

  void percx_remove(RuleState& rs, int slot, int cx, int mid) const {
    PerCxTally& t = tally_of(rs, slot);
    auto it = t.entries.find(cx);
    if (it == t.entries.end())
      return;
    if (--it->second.hits > 0) {
      if (it->second.rep == mid) {
        // The representative dropped out.  Re-derive it from the complex's
        // remaining members; this is the only O(complex) step in the tally,
        // and it runs on rep loss rather than on every count change.
        it->second.rep = percx_find_rep(rs, slot, cx, it->second.hits);
        percx_refresh_rate(rs, slot, cx);
      }
      return;
    }
    // Complex no longer holds a match: drop it out of the dense list with a
    // swap-erase so the uniform draw stays O(1).  Values are copied out first
    // — the map write below may rehash and invalidate `it`.
    int const pos = it->second.pos;
    double const rate = it->second.rep_rate;
    int const back = t.list.back();
    t.list[pos] = back;
    t.list.pop_back();
    auto bit = t.entries.find(back);
    if (bit != t.entries.end())
      bit->second.pos = pos;
    t.rate_sum -= rate;
    rs.percx_drift[slot].wrote(t.rate_sum);
    t.entries.erase(cx);
  }

  // Bring the tally's record for (rule slot, molecule) in line with the pool.
  // Returns whether the record moved.
  bool percx_sync(int ri, int slot, int mid) {
    auto& rs = rule_states[ri];
    if (mid < 0 || mid >= static_cast<int>(rs.mol_data.size()) ||
        mid >= static_cast<int>(rs.mol_aux.size()))
      return false;
    auto& md = rs.mol_data[mid];
    int& cur = percx_cx_of(rs.mol_aux[mid], slot);
    bool const live = mid < pool.molecule_count() && pool.molecule(mid).active;
    int const want = (live && count_of(md, slot) > 0) ? pool.complex_of(mid) : -1;
    if (cur == want)
      return false;
    if (cur >= 0) {
      // Retire the molecule's own membership record BEFORE the tally
      // re-derives the representative.  percx_find_rep decides who is
      // eligible by reading exactly this record, so leaving it standing lets
      // the molecule on its way out be re-elected representative of the
      // complex it is leaving.  Nothing then corrects it: the count is still
      // right (the complex does hold another match), so the slot keeps its
      // propensity, but every draw returns a molecule that no longer matches
      // and null-events, and that complex silently stops reacting until a
      // full rescan.  Measured at 1.8x too slow on a catalytic rule whose
      // dimeric enzyme loses its lower-id subunit to a state change.
      int const from = cur;
      cur = -1;
      percx_remove(rs, slot, from, mid);
    }
    cur = want;
    if (want >= 0)
      percx_add(rs, slot, want, mid);
    return true;
  }

  // A molecule whose complex membership changed, for every pure-context slot
  // its type can seed.
  //
  // A rule whose tally moves here is marked needed, so incremental_update
  // recomputes its propensity this event.  Nothing else would: the rule is
  // otherwise marked only when a molecule of one of its own types is in the
  // event's affected set, and a merge or split changes the complex of every
  // molecule on one side of the bond, however far from it they are.  On
  // E-A-B-B-A-E, breaking B-B takes the E-complex count from 1 to 2 while
  // the affected set, `max_pattern_depth` = 1 bond out from the B's, holds
  // no E.  The propensity then kept the old count until an E was next
  // touched (tests/bng_oracle/models/context_remote_move.bngl).
  void percx_sync_all_slots(int mid) {
    if (mid < 0 || mid >= pool.molecule_count())
      return;
    // A dead molecule keeps its last type_index, which is what we want: its
    // stale hit still has to come out of the slots that were counting it.
    int const ti = pool.molecule(mid).type_index;
    if (ti < 0 || ti >= static_cast<int>(percx_slots_by_type.size()))
      return;
    for (auto& [ri, slot] : percx_slots_by_type[ti]) {
      bool const moved = rule_states[ri].nary.enabled ? nary_percx_moved(ri, slot, mid)
                                                      : percx_sync(ri, slot, mid);
      if (moved)
        rule_needed_buf[ri] = 1;
    }
  }

  // Drain the pool's complex-move side-channel.  Runs once per event, before
  // any propensity is read, and after incremental_update has cleared
  // rule_needed_buf, which it marks.
  void percx_drain_moves() {
    if (!any_percx) {
      pool.cx_moves_.clear();
      pool.cx_edits_.clear();
      return;
    }
    pool.consume_cx_moves(percx_moved_scratch);
    for (int const mid : percx_moved_scratch)
      percx_sync_all_slots(mid);
    percx_moved_scratch.clear();
    percx_reelect_edited();
  }

  // Re-elect the representative of every complex this event edited, on the
  // slots whose representative is canonical (issue #52).
  //
  // The membership drain above cannot stand in for this.  A state change
  // inside a complex — the `m~0 -> m~1` of the issue's reproducer — moves no
  // molecule between complexes and need not change which molecules match, yet
  // it reorders the canonical form and so hands the complex to a different
  // representative.  Nothing else in the event loop would notice: the count
  // is unchanged, so the tally is never asked a question.
  //
  // Costs one canonicalization per (edited complex, canonical slot) pair per
  // event, and runs at all only for a model that has such a slot.  That is
  // the same order as the work `have_local_rules_` already does for such a
  // model, which re-evaluates a local function at every member of every
  // edited complex.
  void percx_reelect_edited() {
    if (percx_canon_slots.empty()) {
      pool.cx_edits_.clear();
      return;
    }
    pool.consume_cx_edits(percx_edit_scratch);
    std::sort(percx_edit_scratch.begin(), percx_edit_scratch.end());
    percx_edit_scratch.erase(std::unique(percx_edit_scratch.begin(), percx_edit_scratch.end()),
                             percx_edit_scratch.end());
    for (auto& [ri, slot] : percx_canon_slots) {
      auto& rs = rule_states[ri];
      PerCxTally& t = tally_of(rs, slot);
      for (int const cx : percx_edit_scratch) {
        auto it = t.entries.find(cx);
        if (it == t.entries.end())
          continue; // no match of this slot lives there
        if (it->second.hits <= 1)
          continue; // one candidate: the edit cannot have changed the answer
        int const r = percx_find_rep(rs, slot, cx, it->second.hits);
        if (r == it->second.rep)
          continue;
        it->second.rep = r;
        percx_refresh_rate(rs, slot, cx);
      }
    }
    percx_edit_scratch.clear();
  }

  // Rebuild one slot's tally from the current pool and match counts.
  void percx_rebuild(int ri, int slot) {
    auto& rs = rule_states[ri];
    PerCxTally& t = tally_of(rs, slot);
    t.clear();
    for (auto& ax : rs.mol_aux)
      percx_cx_of(ax, slot) = -1;
    auto& rule = model.rules[ri];
    int const seed = (slot != 0) ? rs.seed_pat_b : rs.seed_pat_a;
    if (seed < 0 || seed >= static_cast<int>(rule.reactant_pattern.molecules.size()))
      return;
    // Seed membership with the cheap representative and let percx_resum_rates
    // canonicalize each complex once at the end.  Electing canonically here
    // instead would canonicalize once per molecule that joins — the same
    // complex, once per subunit — for the identical answer.
    percx_rebuilding = true;
    for (int const mid : pool.molecules_of_type(rule.reactant_pattern.molecules[seed].type_index))
      percx_sync(ri, slot, mid);
    percx_rebuilding = false;
  }

  // Re-sum every complex's representative rate.  The from-scratch rescan
  // computes per-molecule local rates AFTER it rebuilds membership, so
  // rate_sum has to be settled once those are in hand; the incremental path
  // keeps it current through percx_refresh_rate instead.
  //
  // This is also where a canonical slot's representatives are elected after a
  // rebuild — one canonicalization per matching complex, which is what the
  // rebuild deferred to here.  Rebuild and resum are always called as a pair
  // on the canonical slots: percx_canon_a/_b imply a local-rate law, and
  // every branch of rescan_all_molecules_for_rule that reads a local rate
  // resums the slots it rebuilt.
  void percx_resum_rates(int ri, int slot) {
    auto& rs = rule_states[ri];
    PerCxTally& t = tally_of(rs, slot);
    bool const canon = percx_canon_of(rs, slot);
    t.rate_sum = 0.0;
    for (int const cx : t.list) {
      auto& e = t.entries[cx];
      if (canon && e.hits > 1)
        e.rep = percx_find_rep(rs, slot, cx, e.hits);
      e.rep_rate = (e.rep >= 0 && e.rep < static_cast<int>(rs.mol_aux.size()))
                       ? percx_rate_of(rs, rs.mol_aux[e.rep], slot)
                       : 0.0;
      t.rate_sum += e.rep_rate;
    }
    rs.percx_drift[slot].reset(t.rate_sum, t.list.size());
  }

  // A two-slot rule's count of its multi-molecule slot `slot` (0 = A,
  // 1 = B) at molecule `mid`.  A pure-context slot that a breadth-first walk
  // could miss a match of (see ctx_walk_a) is counted by the walk its sampler
  // draws from (count_ctx_walk, issues #216 and #236); one of two unjoined
  // pieces as a product (issue #174); every other slot by count_multi_mol_fast.
  int count_multi_slot(const Rule& rule, const RuleState& rs, int slot, int mid) {
    bool const b = slot != 0;
    if ((b ? rs.product_b : rs.product_a).enabled)
      return count_slot_product(rule, rs, slot, mid);
    int const seed = b ? rs.seed_pat_b : rs.seed_pat_a;
    const PatternAdj& adj = b ? rs.pat_adj_b : rs.pat_adj_a;
    if (b ? rs.ctx_walk_b : rs.ctx_walk_a)
      return count_ctx_walk(pool, mid, rule.reactant_pattern, model, slot_begin(rule, slot),
                            slot_end(rule, slot), seed, adj,
                            b ? rs.per_complex_b : rs.per_complex_a);
    return count_multi_mol_fast(pool, mid, rule.reactant_pattern, model, slot_begin(rule, slot),
                                slot_end(rule, slot), seed, adj, &cm_profile_, &cmm_fc_profile_,
                                b ? &rs.fm_b : &rs.fm_a, b ? &rs.center_b : &rs.center_a);
  }

  // The count of a slot that is a SlotProduct, at molecule `mid`.
  int count_slot_product(const Rule& rule, const RuleState& rs, int slot, int mid) {
    const SlotProduct& sp = slot != 0 ? rs.product_b : rs.product_a;
    int const own = count_slot_piece(pool, mid, sp.own, model);
    int const count = own == 0 ? 0 : own * rest_in_complex(sp.rest, slot, mid);
    if constexpr (kSlotProductInvariant) {
      int const walked = count_slot_instances(
          pool, mid, rule.reactant_pattern, model, slot_begin(rule, slot), slot_end(rule, slot),
          slot != 0 ? rs.seed_pat_b : rs.seed_pat_a, slot != 0 ? rs.pat_adj_b : rs.pat_adj_a,
          slot != 0 ? rs.center_b : rs.center_a);
      if (walked != count) {
        std::fprintf(stderr,
                     "[SlotProduct mismatch] rule=%s slot=%d seed_mol=%d product=%d walked=%d\n",
                     rule.name.c_str(), slot, mid, count, walked);
        std::abort();
      }
    }
    return count;
  }

  // The matches of `rest` in the complex of molecule `mid`, counted once per
  // complex until rest_epoch_ moves on.
  int rest_in_complex(const SlotPiece& rest, int slot, int mid) {
    const auto& members = pool.molecules_in_complex(pool.complex_of(mid));
    auto& counts = rest_counts_[slot];
    if (static_cast<int>(counts.size()) < pool.molecule_count())
      counts.resize(pool.molecule_count());
    RestCount& c = counts[members.front()];
    if (c.epoch != rest_epoch_) {
      c.epoch = rest_epoch_;
      c.count = 0;
      int const type = rest.pat.molecules[rest.seed].type_index;
      for (int const m : members)
        if (pool.molecule(m).type_index == type)
          c.count += count_slot_piece(pool, m, rest, model);
    }
    return c.count;
  }

  // Effective reactant counts for compute_propensity: the complex count for a
  // pure-context slot, -1 (meaning "use the per-molecule total") otherwise.
  double percx_a(int ri) const {
    return rule_states[ri].per_complex_a ? static_cast<double>(rule_states[ri].percx_a.size())
                                         : -1.0;
  }
  double percx_b(int ri) const {
    return rule_states[ri].per_complex_b ? static_cast<double>(rule_states[ri].percx_b.size())
                                         : -1.0;
  }

  // Match count of rule `ri`'s reactant pattern `slot` (0-based) — the same
  // number compute_propensity multiplies the rate by, so a rate law that
  // reads `reactant_N()` and one that does not are priced off one count
  // (issue #59).  Out-of-range slots read 0; the loader refuses a rule whose
  // rate law asks for more reactants than it has, so that is a floor and not
  // a reachable answer.
  double reactant_slot_count(int ri, int slot) const {
    const auto& rs = rule_states[ri];
    if (slot < 0 || slot >= model.rules[ri].molecularity)
      return 0.0;
    if (rs.nary.enabled)
      return (slot < static_cast<int>(rs.nary.slot_totals.size())) ? rs.nary.slot_totals[slot]
                                                                   : 0.0;
    if (slot == 0) {
      double const cx = percx_a(ri);
      return (cx >= 0.0) ? cx : (rs.a_total / rs.embedding_correction_a);
    }
    double const cx = percx_b(ri);
    return (cx >= 0.0) ? cx : (rs.b_total / rs.embedding_correction_b);
  }

  // Write rule `ri`'s reactant counts into the `reactant_N()` slots, so the
  // next expression evaluation resolves them.  Passing ri = -1 clears them,
  // which is what the settle pass leaves behind: outside a rule the
  // placeholder stands for nothing.
  void bind_reactant_counts(int ri) {
    for (auto const& [n, slot] : eval_reactant_slots)
      eval_vars_flat[slot] = (ri >= 0) ? reactant_slot_count(ri, n - 1) : 0.0;
  }

  // Does this rule's shape ever touch a PerMolRuleAux field?  The union of
  // what writes each of the three groups:
  //   - `molecularity >= 2` is the only thing that needs the
  //     shared-component split (a_only / b_only / ab_both).  refresh_mol_row
  //     also writes it on a one-reactant rule's row, where nothing reads it;
  //   - a local rate law writes local_rate / local_propensity, and the
  //     FunctionProduct (DOR2) law writes the _b pair as well;
  //   - a pure-context slot writes percx_cx_a / percx_cx_b.
  // Read once per rescan, before either table is sized.
  static bool rule_needs_mol_aux(const Rule& rule, const RuleState& rs) {
    return rule.molecularity >= 2 || rule.rate_law.is_local ||
           rule.rate_law.type == RateLawType::FunctionProduct || rs.per_complex_a ||
           rs.per_complex_b;
  }

  // Grow both per-molecule tables to cover `mid`, with zero rows, keeping
  // `mol_aux` exactly as long as `mol_data` for a rule that has one.
  static void grow_mol_tables(RuleState& rs, int mid) {
    rs.mol_data.resize(mid + 1);
    if (rs.needs_mol_aux)
      rs.mol_aux.resize(mid + 1, PerMolRuleAux{});
  }

  // Work out everything the engine keeps for one rule from the pool alone:
  // every per-molecule row, the totals over them, the Fenwick samplers, the
  // per-complex tallies and the propensity.
  //
  // For the rows and what is summed from them, this is the from-scratch
  // counterpart of refresh_mol_row, which brings one row up to date after an
  // event.  They are two copies of one computation, and have drifted before:
  // in issue #34 they priced a bimolecular rule with one local function
  // differently, and it fired once and stopped.  A change to what a row holds
  // has to be made in both.  They differ in four ways:
  //
  //   - Order.  This one works in passes, each over every molecule of a seed
  //     type: A counts, B counts, the shared-component split, the samplers,
  //     the tallies, then the local rates.  refresh_mol_row does all of it
  //     for one molecule.
  //   - Which rules get local rates.  Outside a FunctionProduct, this one
  //     requires `molecularity <= 1` and refresh_mol_row does not.  The
  //     loader makes a bimolecular rule with a local rate a FunctionProduct,
  //     so that leaves three or more reactants, which it refuses.  Under
  //     --ignore-unsupported such a rule holds no propensity until an event
  //     touches a molecule its first reactant matches, and draws only null
  //     events after.
  //   - The per-complex rate cache.  This one evaluates the rate at every
  //     matching molecule.  refresh_mol_row evaluates a complex-wide rate
  //     once per complex (`local_rate_cache`), for the same value.
  //   - `a_only` of a one-reactant rule that has an aux row.  This one leaves
  //     it 0 and refresh_mol_row sets it to `count_a`, so the stored value,
  //     and a_only_total, depend on which ran last.  Nothing reads either:
  //     compute_propensity uses the split only for two reactants.
  void rescan_all_molecules_for_rule(int rule_idx) {
    auto& rule = model.rules[rule_idx];
    auto& rs = rule_states[rule_idx];
    auto& bi = bind_infos[rule_idx];

    // >= 3 reactant patterns (issue #24): the two-slot bookkeeping below
    // cannot represent this rule — slot B would swallow patterns 2..n — so
    // the n-ary path owns its counts and propensity outright.
    if (rs.nary.enabled) {
      nary_rescan(rule_idx);
      double const rate = evaluate_rate(rule);
      set_rule_propensity(rs, compute_propensity(rs, rule, rate));
      return;
    }

    ++rest_epoch_;
    rs.a_total = 0;
    rs.b_total = 0;
    rs.a_only_total = 0;
    rs.b_only_total = 0;
    rs.ab_both_total = 0;
    rs.self_pair_total = 0;

    // Seed molecules for reactant patterns A and B (see slot_seed)
    int const seed_a = rs.seed_pat_a;
    int const seed_b = rs.seed_pat_b;

    if (seed_a >= static_cast<int>(rule.reactant_pattern.molecules.size())) {
      // No reactant pattern molecule to seed on, so this rule has no
      // per-molecule state at all — leave mol_data empty rather than
      // sizing and zeroing one 80-byte entry per molecule in the pool
      // for a table nothing will read (373 MB on a 4.7e6-molecule pool,
      // per rule of this shape, at every session build).  The n-ary
      // early-out above already returns without building mol_data on
      // the same reasoning.  Every indexed read of mol_data elsewhere
      // either bounds-checks against its size or resizes first, so an
      // empty table is the same "no entry for this molecule" answer a
      // zeroed one gives.
      rs.mol_data.clear();
      rs.mol_aux.clear();
      rs.needs_mol_aux = false;
      // Synthesis rule (molecularity=0): propensity is just the rate
      if (rule.molecularity == 0) {
        double const rate = evaluate_rate(rule);
        set_rule_propensity(rs, rate);
      } else {
        set_rule_propensity(rs, 0);
      }
      return;
    }

    // Settle the shape predicate before either table is sized: it decides
    // whether the wide half is allocated at all, and every later site that
    // grows one table reads it to decide whether to grow the other.
    rs.needs_mol_aux = rule_needs_mol_aux(rule, rs);

    rs.mol_data.assign(pool.molecule_count(), PerMolRuleData{});
    if (rs.needs_mol_aux)
      rs.mol_aux.assign(pool.molecule_count(), PerMolRuleAux{});
    else
      rs.mol_aux.clear();

    auto& pm_a = rule.reactant_pattern.molecules[seed_a];

    // Scan all molecules of the matching type
    for (int const mid : pool.molecules_of_type(pm_a.type_index)) {
      if (!pool.molecule(mid).active)
        continue;
      if (mid >= static_cast<int>(rs.mol_data.size()))
        grow_mol_tables(rs, mid);

      int count_a;
      if (rs.use_multi_mol_count) {
        count_a = count_multi_slot(rule, rs, 0, mid);
      } else {
        count_a = count_embeddings_single(pool, mid, pm_a, model, nullptr, rs.seed_dedup_a());
      }
      rs.mol_data[mid].count_a = count_a;
      rs.a_total += count_a;
    }

    // For bimolecular rules, scan second reactant pattern
    if (rule.molecularity >= 2 && seed_b >= 0 &&
        seed_b < static_cast<int>(rule.reactant_pattern.molecules.size())) {
      auto& pm_b = rule.reactant_pattern.molecules[seed_b];

      for (int const mid : pool.molecules_of_type(pm_b.type_index)) {
        if (!pool.molecule(mid).active)
          continue;
        if (mid >= static_cast<int>(rs.mol_data.size()))
          grow_mol_tables(rs, mid);

        int count_b;
        if (rs.use_multi_mol_count_b) {
          count_b = count_multi_slot(rule, rs, 1, mid);
        } else {
          count_b = count_embeddings_single(pool, mid, pm_b, model, nullptr, rs.seed_dedup_b());
        }
        rs.mol_data[mid].count_b = count_b;
        rs.b_total += count_b;
      }

      // Compute shared components for overcounting
      // Need to scan all molecule types that could match either pattern
      std::unordered_set<int> scanned;
      for (int const mid : pool.molecules_of_type(pm_a.type_index)) {
        if (!pool.molecule(mid).active)
          continue;
        auto& md = rs.mol_data[mid];
        auto& ax = rs.mol_aux[mid];
        if (md.count_a > 0 && md.count_b > 0) {
          compute_shared_components(pool, mid, rule, model, seed_a, seed_b, bi.bind_local_a,
                                    bi.bind_local_b, bi.seed_mol_a, bi.seed_mol_b, ax.a_only,
                                    ax.b_only, ax.ab_both);
        } else {
          ax.a_only = md.count_a;
          ax.b_only = md.count_b;
          ax.ab_both = 0;
        }
        rs.a_only_total += ax.a_only;
        rs.b_only_total += ax.b_only;
        rs.ab_both_total += ax.ab_both;
        if (rule.same_components)
          rs.self_pair_total += static_cast<double>(md.count_a) * md.count_b;
        scanned.insert(mid);
      }
      // Also scan type B molecules not already scanned
      if (pm_a.type_index != pm_b.type_index) {
        for (int const mid : pool.molecules_of_type(pm_b.type_index)) {
          if (scanned.count(mid) || !pool.molecule(mid).active)
            continue;
          auto& md = rs.mol_data[mid];
          auto& ax = rs.mol_aux[mid];
          ax.a_only = md.count_a;
          ax.b_only = md.count_b;
          ax.ab_both = 0;
          rs.a_only_total += ax.a_only;
          rs.b_only_total += ax.b_only;
        }
      }
    }

    // Initialize Fenwick trees for large-population types
    rs.use_fenwick_a = false;
    rs.use_fenwick_b = false;
    rs.fenwick_a.clear();
    rs.fenwick_b.clear();
    if (static_cast<int>(pool.molecules_of_type(pm_a.type_index).size()) > FENWICK_THRESHOLD) {
      int const cap = pool.molecule_count();
      rs.fenwick_a.init(cap);
      rs.use_fenwick_a = true;
      for (int const mid : pool.molecules_of_type(pm_a.type_index)) {
        if (!pool.molecule(mid).active)
          continue;
        if (mid < static_cast<int>(rs.mol_data.size()) && rs.mol_data[mid].count_a > 0)
          rs.fenwick_a.update(mid, rs.mol_data[mid].count_a);
      }
    }
    if (rule.molecularity >= 2 && seed_b >= 0 &&
        seed_b < static_cast<int>(rule.reactant_pattern.molecules.size())) {
      auto& pm_b_fw = rule.reactant_pattern.molecules[seed_b];
      if (static_cast<int>(pool.molecules_of_type(pm_b_fw.type_index).size()) > FENWICK_THRESHOLD) {
        int const cap = pool.molecule_count();
        rs.fenwick_b.init(cap);
        rs.use_fenwick_b = true;
        for (int const mid : pool.molecules_of_type(pm_b_fw.type_index)) {
          if (!pool.molecule(mid).active)
            continue;
          if (mid < static_cast<int>(rs.mol_data.size()) && rs.mol_data[mid].count_b > 0)
            rs.fenwick_b.update(mid, rs.mol_data[mid].count_b);
        }
      }
    }

    // Compute propensity
    rs.has_local_rates = rule.rate_law.is_local;
    // Pure-context slots price complexes, so their tallies have to be standing
    // before the propensity is read.  Rebuilt rather than delta-updated here:
    // this whole routine is already a from-scratch O(N) rescan.
    if (rs.per_complex_a)
      percx_rebuild(rule_idx, 0);
    if (rs.per_complex_b)
      percx_rebuild(rule_idx, 1);
    rs.local_nonzero[0] = rs.local_nonzero[1] = 0;
    double new_propensity;
    if (rule.rate_law.type == RateLawType::FunctionProduct) {
      // FunctionProduct (DOR2): propensity = S1·S2 where S1 = Σ_a w_a·f1(a)
      // over reactant-A matches and S2 = Σ_b w_b·f2(b) over reactant-B
      // matches.  This is the local-rate analogue of an ordinary bimolecular
      // rule's `a_eff·b_eff·k`; same-molecule pairs are rejected by the
      // sampler as null events (exact for distinct-type reactants).
      rs.local_propensity_total = 0;   // S1 (A side)
      rs.local_propensity_b_total = 0; // S2 (B side)
      auto& pm_a_loc = rule.reactant_pattern.molecules[seed_a];
      for (int const mid : pool.molecules_of_type(pm_a_loc.type_index)) {
        if (!pool.molecule(mid).active)
          continue;
        if (mid >= static_cast<int>(rs.mol_data.size()))
          continue;
        auto& md = rs.mol_data[mid];
        auto& ax = rs.mol_aux[mid];
        if (md.count_a > 0) {
          ax.local_rate = evaluate_local_rate(rule_idx, mid);
          ax.local_propensity = (md.count_a / rs.embedding_correction_a) * ax.local_rate;
        } else {
          ax.local_rate = 0;
          ax.local_propensity = 0;
        }
        rs.local_propensity_total += ax.local_propensity;
        rs.local_nonzero[0] += static_cast<int64_t>(ax.local_propensity != 0);
      }
      if (seed_b >= 0 && seed_b < static_cast<int>(rule.reactant_pattern.molecules.size())) {
        auto& pm_b_loc = rule.reactant_pattern.molecules[seed_b];
        for (int const mid : pool.molecules_of_type(pm_b_loc.type_index)) {
          if (!pool.molecule(mid).active)
            continue;
          if (mid >= static_cast<int>(rs.mol_data.size()))
            continue;
          auto& md = rs.mol_data[mid];
          auto& ax = rs.mol_aux[mid];
          if (md.count_b > 0) {
            ax.local_rate_b = evaluate_local_rate_b(rule_idx, mid);
            ax.local_propensity_b = (md.count_b / rs.embedding_correction_b) * ax.local_rate_b;
          } else {
            ax.local_rate_b = 0;
            ax.local_propensity_b = 0;
          }
          rs.local_propensity_b_total += ax.local_propensity_b;
          rs.local_nonzero[1] += static_cast<int64_t>(ax.local_propensity_b != 0);
        }
      }
      {
        if (rs.per_complex_a)
          percx_resum_rates(rule_idx, 0);
        if (rs.per_complex_b)
          percx_resum_rates(rule_idx, 1);
        double const s1 = rs.per_complex_a ? rs.percx_a.rate_sum : rs.local_propensity_total;
        double const s2 = rs.per_complex_b ? rs.percx_b.rate_sum : rs.local_propensity_b_total;
        new_propensity = s1 * s2 * dor_symmetry(rule);
      }
    } else if (rs.has_local_rates && rule.molecularity <= 1) {
      // Local-rate rule: propensity = sum of per-molecule (count_a * local_rate)
      rs.local_propensity_total = 0;
      auto& pm_a_loc = rule.reactant_pattern.molecules[seed_a];
      for (int const mid : pool.molecules_of_type(pm_a_loc.type_index)) {
        if (!pool.molecule(mid).active)
          continue;
        if (mid >= static_cast<int>(rs.mol_data.size()))
          continue;
        auto& md = rs.mol_data[mid];
        auto& ax = rs.mol_aux[mid];
        if (md.count_a > 0) {
          ax.local_rate = evaluate_local_rate(rule_idx, mid);
          ax.local_propensity = (md.count_a / rs.embedding_correction_a) * ax.local_rate;
        } else {
          ax.local_rate = 0;
          ax.local_propensity = 0;
        }
        rs.local_propensity_total += ax.local_propensity;
        rs.local_nonzero[0] += static_cast<int64_t>(ax.local_propensity != 0);
      }
      if (rs.per_complex_a) {
        percx_resum_rates(rule_idx, 0);
        new_propensity = rs.percx_a.rate_sum * dor_symmetry(rule);
      } else {
        new_propensity = rs.local_propensity_total * dor_symmetry(rule);
      }
    } else {
      double const rate = evaluate_rate(rule);
      new_propensity = compute_propensity(rs, rule, rate, percx_a(rule_idx), percx_b(rule_idx));
    }
    rs.local_drift[0].reset(rs.local_propensity_total, rs.mol_data.size());
    rs.local_drift[1].reset(rs.local_propensity_b_total, rs.mol_data.size());
    set_rule_propensity(rs, new_propensity);
  }

  // --- Rate evaluation ---

  // The rule's rate law, refused unless it is a valid rate (issue #147).
  double evaluate_rate(const Rule& rule) {
    return checked_rate(rule, timed_rate(rule), rule.rate_law.function_name);
  }

  // evaluate_rate_impl, timed on a sample of calls in a dev-profile build.
  double timed_rate(const Rule& rule) {
    if constexpr (kExprEvalProfile) {
      expr_eval_profile_.evaluate_rate_calls++;
      if (rule.rate_law.is_dynamic) {
        expr_eval_profile_.evaluate_rate_dynamic++;
        if (expr_eval_profile_.evaluate_rate_dynamic % kExprEvalProfileSampleEvery == 0) {
          expr_eval_profile_.sampled_rate_calls++;
          auto const t0 = std::chrono::steady_clock::now();
          double const r = evaluate_rate_impl(rule);
          expr_eval_profile_.evaluate_rate_ns +=
              static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count());
          return r;
        }
      }
    }
    return evaluate_rate_impl(rule);
  }

  double evaluate_rate_impl(const Rule& rule) {
    if (!rule.rate_law.is_dynamic)
      return rule.rate_law.rate_value;

    update_eval_vars();

    if (!rule.rate_law.function_name.empty()) {
      auto fit = model.function_index.find(rule.rate_law.function_name);
      if (fit != model.function_index.end()) {
        int const gi = fit->second;
        // `reactant_N()` stands for this rule's own reactant counts, so the
        // rate law is evaluated against them (issue #59).  `rule` is always
        // an element of model.rules — every call site indexes through it —
        // so recovering its index by pointer arithmetic is well-defined
        // here, the same trick set_rule_propensity uses on rule_states.
        if (rule.rate_law.max_reactant_count_index > 0)
          return evaluate_against_rule(static_cast<int>(&rule - model.rules.data()), gi,
                                       [&] { return rate_function_value(rule, gi); });
        return rate_function_value(rule, gi);
      }
    }

    return rule.rate_law.rate_value;
  }

  // The value of function `gi` as `rule`'s rate law, against the layout as
  // it stands.
  double rate_function_value(const Rule& rule, int gi) {
    auto& gf = model.functions[gi];
    if (gf.is_tfun && gf.tfun) {
      double const ctr_val = get_tfun_counter_value(gf);
      double const tfun_val = gf.tfun->evaluate(ctr_val);
      if (gf_expr_id_[gi] >= 0) {
        // Patch the magic __tfun_NAME__ slot for this rule's
        // own tfun result (update_eval_vars wrote it from the
        // function's own counter, but BNG2 emits the rate-law
        // wrapper expecting it pre-patched on each call).
        eval_vars_flat[eval_gf_tfun_slot[gi]] = tfun_val;
        return expr_eval_.evaluate(gf_expr_id_[gi]);
      }
      return tfun_val;
    }
    if (gf_expr_id_[gi] >= 0)
      return expr_eval_.evaluate(gf_expr_id_[gi]);
    // The placeholder itself as the whole rate law, `reactant_1() TotalRate`,
    // which BNG2 names as the rate function directly: the count bound into
    // its slot (issue #59).  It has no expression, so this read the rule's
    // static rate, zero.
    if (gf.reactant_count_index > 0)
      return eval_vars_flat[eval_gf_main_slot[gi]];
    return rule.rate_law.rate_value;
  }

  // Run `eval` with rule `ri`'s reactant counts bound and function `gi`'s
  // placeholder chain (gf_reactant_chain_) re-settled against them, then put
  // the table back as it was: the chain's functions at their settled values
  // and the placeholders at zero.  A rate law that reads `reactant_N()` through a
  // helper reads the helper's slot, so binding the counts alone left it
  // reading whatever the helper was last settled against, zero outside a
  // rule, and the rule never fired (issue #59).  The chain is re-evaluated
  // on every call because the counts move within one generation of the
  // cached layout: firing a rule changes match counts without moving the
  // clock or, unless an observable counts them, the observables.  ri = -1
  // evaluates against no rule, every placeholder zero.
  template <typename Eval> double evaluate_against_rule(int ri, int gi, const Eval& eval) {
    auto const& chain = gf_reactant_chain_[gi];
    for (std::size_t k = 0; k < chain.size(); ++k)
      reactant_chain_save_[k] = eval_vars_flat[eval_gf_main_slot[chain[k]]];
    auto const restore = [&] {
      for (std::size_t k = 0; k < chain.size(); ++k)
        eval_vars_flat[eval_gf_main_slot[chain[k]]] = reactant_chain_save_[k];
      bind_reactant_counts(-1);
    };
    bind_reactant_counts(ri);
    double value = 0.0;
    try {
      for (int const j : chain)
        settle_function(j);
      value = eval();
    } catch (...) {
      restore();
      throw;
    }
    restore();
    return value;
  }

  // The value a TFUN's table is read at.  A function counter is read off the
  // settled layout, not re-evaluated: evaluate_rate refreshes the layout on
  // entry, and rebuild_eval_vars settles the counter ahead of every table
  // that reads it (eval_settle_order_).  Refreshing the layout from here
  // re-entered the rebuild that called it, without end (issue #111).
  double get_tfun_counter_value(const GlobalFunction& gf) {
    switch (gf.tfun_counter_source) {
    case TfunCounterSource::Time:
      return current_time;
    case TfunCounterSource::Parameter: {
      auto it = model.function_parameters.find(gf.tfun_counter_name);
      return (it != model.function_parameters.end()) ? it->second : 0.0;
    }
    case TfunCounterSource::Observable: {
      for (int i = 0; i < static_cast<int>(model.observables.size()); ++i) {
        if (model.observables[i].name == gf.tfun_counter_name)
          return (i < static_cast<int>(obs_values.size())) ? obs_values[i] : 0.0;
      }
      return 0.0;
    }
    case TfunCounterSource::Function: {
      auto fit = model.function_index.find(gf.tfun_counter_name);
      return (fit != model.function_index.end()) ? eval_vars_flat[eval_gf_main_slot[fit->second]]
                                                 : 0.0;
    }
    default:
      return 0.0;
    }
  }

  // Refresh the flat variable layout against the current model state.
  // Short-circuits when the cached layout is already up to date for
  // the current generation — within a single event's
  // incremental_update there are typically many evaluate_rate calls
  // and the global state doesn't change between them, so all but the
  // first are no-ops.  Parameters are NOT refreshed here: they're
  // constant for the lifetime of the engine and were written into
  // eval_vars_flat once by init_eval_layout.
  //
  // Functions are settled in eval_settle_order_, so each one is settled
  // before any function that reads it and every function counter before
  // the tables it indexes.  The seen-gen update is deferred to AFTER the
  // loop, so a rebuild that throws part way leaves the layout marked stale.
  void update_eval_vars() {
    if constexpr (kExprEvalProfile)
      expr_eval_profile_.update_eval_vars_calls++;
    if (eval_vars_seen_gen == eval_vars_gen)
      return;
    if constexpr (kExprEvalProfile) {
      expr_eval_profile_.update_eval_vars_rebuilds++;
      if (expr_eval_profile_.update_eval_vars_rebuilds % kExprEvalProfileSampleEvery == 0) {
        expr_eval_profile_.sampled_uev_calls++;
        auto const t0 = std::chrono::steady_clock::now();
        rebuild_eval_vars();
        expr_eval_profile_.update_eval_vars_ns +=
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count());
        return;
      }
    }
    rebuild_eval_vars();
  }

  // The rebuild body of update_eval_vars: runs only on a generation-cache
  // miss.  Split out so the K-sampled chrono in update_eval_vars brackets
  // the real work and not the (common) short-circuit return.
  void rebuild_eval_vars() {
    eval_vars_flat[eval_time_slot] = current_time;

    for (int i = 0; i < static_cast<int>(model.observables.size()); ++i) {
      eval_vars_flat[eval_obs_slot[i]] =
          (i < static_cast<int>(obs_values.size())) ? obs_values[i] : 0.0;
    }

    for (int const i : eval_settle_order_) {
      // A function that reads `reactant_N()`, itself or through a helper,
      // is only meaningful against a rule, so settle it against the rule
      // that owns it, its helpers with it, rather than against whatever
      // was last bound (issue #59).  The placeholders themselves have no
      // value outside a rule and are left at zero, so a settled function
      // table reads the same however the rules happen to be ordered.
      if (gf_reads_reactant_[i] == 0 || model.functions[i].reactant_count_index > 0) {
        settle_function(i);
        continue;
      }
      int owner = gf_reactant_owner_rule_[i];
      if (owner >= static_cast<int>(rule_states.size()))
        owner = -1;
      evaluate_against_rule(owner, i, [&] {
        settle_function(i);
        return 0.0;
      });
    }

    eval_vars_seen_gen = eval_vars_gen;
  }

  // Settle function `i` into its slot against the layout as it stands: the
  // settle pass's step for one function, which evaluate_against_rule also
  // takes for each function of a placeholder chain.
  void settle_function(int i) {
    auto& gf = model.functions[i];
    if (gf.is_tfun && gf.tfun) {
      if constexpr (kExprEvalProfile)
        expr_eval_profile_.tfun_evals++;
      double const val = gf.tfun->evaluate(get_tfun_counter_value(gf));
      eval_vars_flat[eval_gf_tfun_slot[i]] = val;
      // The function's value is its expression around the table value,
      // `k*__TFUN_VAL__` say, as evaluate_rate computes it; only a table
      // with no expression is the bare value.  A function reading this
      // one reads that value.
      if (gf_expr_id_[i] < 0) {
        eval_vars_flat[eval_gf_main_slot[i]] = val;
        return;
      }
    } else if (gf_expr_id_[i] < 0) {
      return;
    }
    if constexpr (kExprEvalProfile)
      expr_eval_profile_.global_fn_ast_evals++;
    try {
      eval_vars_flat[eval_gf_main_slot[i]] = expr_eval_.evaluate(gf_expr_id_[i]);
    } catch (...) {
      eval_vars_flat[eval_gf_main_slot[i]] = 0.0;
    }
  }

  // Settle every function against the current observable values and
  // return the subset exposed to embedders (global, i.e. non-local,
  // functions in declaration order).  Bumps eval_vars_gen so the settle
  // runs even when the cached layout looks current: the caller — a
  // sample point or an explicit get_function_values() query — needs
  // values reflecting the just-refreshed obs_values, and the debug
  // invariant path of refresh_observables_for_sample does not bump the
  // generation itself.  The settle order matches update_eval_vars, so
  // functions that reference earlier functions see settled inputs.
  std::vector<double> compute_function_values() {
    if (output_function_indices.empty())
      return {};
    ++eval_vars_gen;
    update_eval_vars();
    std::vector<double> vals;
    vals.reserve(output_function_indices.size());
    for (int const fi : output_function_indices)
      vals.push_back(eval_vars_flat[eval_gf_main_slot[fi]]);
    return vals;
  }

  // Evaluate an arbitrary BNGL expression against the current session
  // state (issue #9 §1).  A fresh ExprTkEvaluator is built per call:
  // this is a paused-session query so the compile cost is acceptable,
  // and `extra` may carry names outside the model's symbol namespace
  // that the engine's shared `expr_eval_` does not bind.
  double evaluate_expression(const std::string& expr,
                             const std::unordered_map<std::string, double>& extra) {
    // Refresh derived state so observables / functions reflect the
    // current (possibly between-event) pool — same staleness reasoning
    // as get_observable_values() / get_function_values().
    compute_observables();
    ++eval_vars_gen;
    update_eval_vars();

    // Collect every resolvable name, model symbols first, `extra` last
    // (so an explicit override shadows a model symbol on a name clash).
    std::unordered_map<std::string, double> values;
    for (const auto& name : model.parameter_names_ordered)
      values[name] = model.function_parameters.at(name);
    values["t"] = current_time;
    for (int i = 0; i < static_cast<int>(model.observables.size()); ++i)
      values[model.observables[i].name] = eval_vars_flat[eval_obs_slot[i]];
    for (int const fi : output_function_indices)
      values[model.functions[fi].name] = eval_vars_flat[eval_gf_main_slot[fi]];
    for (const auto& [name, val] : extra)
      values[name] = val;

    // Bind each name by address into a fresh evaluator.  `slots` is
    // sized up front and never grows, so the addresses stay valid for
    // the compile / evaluate below.
    bngsim::ExprTkEvaluator ev;
    ev.set_time_ptr(&current_time);
    std::vector<double> slots;
    std::vector<std::string> names;
    slots.reserve(values.size());
    names.reserve(values.size());
    for (const auto& [name, val] : values) {
      names.push_back(name);
      slots.push_back(val);
    }
    for (size_t i = 0; i < names.size(); ++i)
      ev.define_variable(names[i], &slots[i]);

    int id = -1;
    try {
      expr::refuse_bng2_numbers(expr);
      id = ev.compile(expr);
    } catch (const std::exception& e) {
      throw std::runtime_error("evaluate_expression: cannot compile '" + expr + "': " + e.what());
    }
    return ev.evaluate(id);
  }

  // --- Observable evaluation ---

  // Compute all observables (for output sampling and initialization).
  // Compute observable values.  `skip_tracked` is used by the sample
  // path: tracked obs (Species dirty-cx + Molecules per-mid) are kept
  // in sync incrementally and must not be overwritten here.  Untracked
  // obs fall through to the existing full-walk evaluator.
  void compute_observables(bool skip_tracked = false) {
    // A full walk writes obs_values and not the tracker's tables, so changes
    // still waiting for a sample would be added on top of it later.
    recount_deferred_observables();
    ++eval_vars_gen; // obs_values about to change → invalidate cached eval_vars_flat
    obs_values.resize(model.observables.size(), 0.0);
    if constexpr (kRecordAtProfile) {
      if (rap_profile_.obs.size() != model.observables.size()) {
        rap_profile_.obs.assign(model.observables.size(), RecordAtProfile::PerObs{});
        for (int oi = 0; oi < static_cast<int>(model.observables.size()); ++oi) {
          auto& po = rap_profile_.obs[oi];
          const auto& ob = model.observables[oi];
          po.name = ob.name;
          po.type = ob.type;
          po.pat_count = static_cast<int>(ob.patterns.size());
          if (!ob.patterns.empty() && !ob.patterns[0].relation.empty() &&
              ob.patterns[0].quantity >= 0) {
            po.has_quantity = true;
            po.quantity_relation = ob.patterns[0].relation;
            po.quantity_value = ob.patterns[0].quantity;
          }
        }
      }
    }
    for (int oi = 0; oi < static_cast<int>(model.observables.size()); ++oi) {
      if (skip_tracked && oi < static_cast<int>(incr_obs_is_tracked.size()) &&
          incr_obs_is_tracked[oi]) {
        continue;
      }
      if constexpr (kRecordAtProfile) {
        if (rap_profile_.inside_record_at) {
          rap_profile_.active_oi = oi;
          rap_profile_.obs[oi].evaluate_calls++;
          auto eo_t0 = std::chrono::steady_clock::now();
          obs_values[oi] = evaluate_observable(model.observables[oi]);
          auto eo_t1 = std::chrono::steady_clock::now();
          rap_profile_.obs[oi].evaluate_ns +=
              std::chrono::duration_cast<std::chrono::nanoseconds>(eo_t1 - eo_t0).count();
        } else {
          obs_values[oi] = evaluate_observable(model.observables[oi]);
        }
      } else {
        obs_values[oi] = evaluate_observable(model.observables[oi]);
      }
    }
    if constexpr (kRecordAtProfile)
      rap_profile_.active_oi = -1;
  }

  // Sample-time observable refresh.  Flushes Species-tracked dirty
  // complexes, then full-walks only the untracked observables.  When
  // the invariant gate is on, verifies tracked obs_values by
  // re-computing full-walk into a reference vector and aborts on
  // mismatch (P6/P7-style gate).
  void refresh_observables_for_sample() {
    recount_deferred_observables();
    flush_species_incr_observables();
    if constexpr (kSpeciesIncrObsInvariant) {
      std::vector<double> ref(obs_values); // starts with incremental values
      for (int oi = 0; oi < static_cast<int>(model.observables.size()); ++oi) {
        ref[oi] = evaluate_observable(model.observables[oi]);
      }
      for (int oi = 0; oi < static_cast<int>(model.observables.size()); ++oi) {
        if (oi >= static_cast<int>(incr_obs_is_tracked.size()))
          break;
        if (!incr_obs_is_tracked[oi])
          continue;
        if (obs_values[oi] != ref[oi]) {
          auto& ob = model.observables[oi];
          fprintf(stderr,
                  "[species_incr_invariant] mismatch at t=%.17g oi=%d "
                  "name=%s type=%s incr=%.17g full_walk=%.17g\n",
                  current_time, oi, ob.name.c_str(), ob.type.c_str(), obs_values[oi], ref[oi]);
          if (incr_obs_is_species[oi]) {
            fprintf(stderr, "[species_incr_invariant] cx_passed dump:\n");
            int const n_pat = static_cast<int>(ob.patterns.size());
            for (int pi = 0; pi < n_pat; ++pi) {
              auto& pass_map = obs_cx_passed[oi][pi];
              auto& mc_map = obs_cx_match_count[oi][pi];
              auto& pat = ob.patterns[pi];
              int const pm_type = pat.molecules[0].type_index;
              // Print all stored cx entries
              for (auto& kv : pass_map) {
                int const cx = kv.first;
                int const stored_mc = mc_map.count(cx) ? mc_map[cx] : -1;
                auto members = pool.molecules_in_complex(cx);
                int live_total = 0;
                for (int const m : members) {
                  if (!pool.molecule(m).active)
                    continue;
                  if (pool.molecule(m).type_index != pm_type)
                    continue;
                  int const c = count_multi_molecule_embeddings(pool, m, pat, model);
                  live_total += c;
                }
                bool const live_pass = species_quantity_passes(pat, live_total);
                if ((kv.second != 0) != live_pass) {
                  fprintf(stderr,
                          "  pi=%d cx=%d stored_pass=%d stored_mc=%d "
                          "live_total=%d live_pass=%d members=%zu\n",
                          pi, cx, static_cast<int>(kv.second), stored_mc, live_total,
                          static_cast<int>(live_pass), members.size());
                }
              }
            }
          }
          std::abort();
        }
      }
      // Non-tracked obs need their full-walk values copied in.
      for (int oi = 0; oi < static_cast<int>(model.observables.size()); ++oi) {
        if (oi < static_cast<int>(incr_obs_is_tracked.size()) && incr_obs_is_tracked[oi])
          continue;
        obs_values[oi] = ref[oi];
      }
    } else {
      compute_observables(/*skip_tracked=*/use_incremental_obs);
    }
  }

  // Compute only rate-dependent observables (after each SSA event).
  void compute_rate_dependent_observables() {
    ++eval_vars_gen;
    obs_values.resize(model.observables.size(), 0.0);
    for (int oi = 0; oi < static_cast<int>(model.observables.size()); ++oi) {
      if (model.observables[oi].rate_dependent)
        obs_values[oi] = evaluate_observable(model.observables[oi]);
    }
  }

  // Apply a Species pattern's quantity predicate to a complex-wide
  // match count, as BNG2's Observable::match does for every species: a
  // pattern with no relation passes where it matches, and one with a
  // relation passes where the count satisfies it -- a count of zero
  // included (issue #218).  So `R()<1`, `R()<=1`, `R()==0` and `R()>=0`
  // pass on a complex the pattern does not match at all, one holding no
  // R among them.
  static bool species_quantity_passes(const Pattern& pat, int match_count) {
    if (pat.relation.empty() || pat.quantity < 0)
      return match_count > 0;
    if (pat.relation == "==")
      return match_count == pat.quantity;
    if (pat.relation == ">=")
      return match_count >= pat.quantity;
    if (pat.relation == "<=")
      return match_count <= pat.quantity;
    if (pat.relation == ">")
      return match_count > pat.quantity;
    if (pat.relation == "<")
      return match_count < pat.quantity;
    return false;
  }

  // Whether a Species pattern passes on a complex it does not match.  Such
  // a pattern counts complexes no walk here visits -- every walk starts from
  // molecules of the pattern's first type -- so each count adds the
  // complexes it did not visit, from the pool's complex count.
  static bool species_quantity_admits_zero(const Pattern& pat) {
    return species_quantity_passes(pat, 0);
  }

  // Initialize incremental observable tracking.  Every observable that
  // uses single-mol patterns is eligible; Molecules obs take the
  // per-mid delta path and Species obs take the per-cx dirty-set path.
  // Rate-dependent and sample-output obs are both tracked.
  void init_incremental_observables() {
    int const n_obs = static_cast<int>(model.observables.size());
    int const n_mols = pool.molecule_count();

    // Reset all tracker state.
    rate_dep_obs_indices.clear();
    incr_tracked_obs_indices.clear();
    incr_obs_is_species.assign(n_obs, 0);
    incr_obs_is_tracked.assign(n_obs, 0);
    incr_obs_pat_trivial.clear();
    incr_obs_pat_trivial.resize(n_obs);
    obs_mol_contrib.clear();
    obs_mol_contrib.resize(n_obs);
    obs_cx_match_count.clear();
    obs_cx_match_count.resize(n_obs);
    obs_cx_passed.clear();
    obs_cx_passed.resize(n_obs);
    obs_dirty_cx.clear();
    obs_dirty_cx.resize(n_obs);
    obs_species_matched_value.assign(n_obs, 0.0);
    obs_species_pat_zero.clear();
    obs_species_pat_zero.resize(n_obs);
    obs_species_pat_contrib.clear();
    obs_species_pat_contrib.resize(n_obs);
    species_mid_prev_cx.clear();
    species_incr_any_tracked = false;
    species_incr_rate_dep = false;
    use_incremental_obs = false;
    obs_max_pattern_depth = 0;
    obs_span_.assign(n_obs, ObsSpan::kNone);
    any_obs_each_event_ = false;
    any_obs_each_sample_ = false;
    obs_deferred_mols_.clear();
    obs_cx_state_mask_.assign(model.molecule_types.size(), 0);
    obs_rows_.clear();
    obs_site_index_.clear();
    obs_indexed_.assign(n_obs, 0);
    obs_indexed_species_.clear();
    obs_pat_fm.clear();
    obs_pat_fm.resize(n_obs);

    // Classify each observable.
    //   Molecules path: per-mid contribs summed into obs_values.
    //   Species path: per-pattern per-cx aggregation via pattern-seeded
    //                  contribs, flushed from a dirty-cx set.
    // Either path takes any number of patterns of any molecule count.
    //
    // The observables a local function reads at its tag are not marked
    // rate_dependent, though a rate reads them after every event.  Taken
    // from the model: local_obs_indices is not built yet on the first call.
    std::unordered_set<std::string> read_locally;
    for (const auto& gf : model.functions)
      if (gf.is_local())
        read_locally.insert(gf.local_observable_names.begin(), gf.local_observable_names.end());
    // What is left for the rate-dep full-walk fallback is an observable
    // of neither type, or one carrying a pattern with no molecules to
    // seed on — both tables here are indexed from `pat.molecules[0]`.
    for (int oi = 0; oi < n_obs; ++oi) {
      auto& obs = model.observables[oi];
      if (obs.patterns.empty())
        continue;
      // A pattern with no molecules has no seed type, so it has no
      // per-mid contribution to track.  `evaluate_observable` skips such
      // a pattern outright; the tracker cannot, because every one of its
      // tables is keyed off the seed molecule.  Leave the whole
      // observable to the full walk rather than tracking it in part.
      bool seedable = true;
      for (auto& pat : obs.patterns) {
        if (pat.molecules.empty()) {
          seedable = false;
          break;
        }
      }
      if (!seedable) {
        if (obs.rate_dependent)
          rate_dep_obs_indices.push_back(oi);
        continue;
      }

      // A `{MatchOnce}` pattern counts per complex, not per molecule
      // (issue #165).  A Molecules observable made only of such patterns
      // counts exactly as a Species observable does, and takes the Species
      // path.  One that mixes them with plain patterns fits neither path,
      // so it is left to the full walk, which counts each pattern its own
      // way.
      int n_match_once = 0;
      for (auto& pat : obs.patterns)
        n_match_once += pat.match_once ? 1 : 0;
      bool const molecules_plain = obs.type == "Molecules" && n_match_once == 0;
      bool const per_complex =
          obs.type == "Species" ||
          (obs.type == "Molecules" && n_match_once == static_cast<int>(obs.patterns.size()));

      if (molecules_plain) {
        // Tracked via the per-mid delta path; obs_values stays fresh
        // after every event.  Any number of patterns, each multi-mol
        // or single-mol — Molecules aggregates per-mid via a straight
        // sum, so the incremental update is exact regardless of
        // pattern shape.
        incr_obs_is_species[oi] = 0;
        incr_obs_is_tracked[oi] = 1;
        incr_tracked_obs_indices.push_back(oi);
      } else if (per_complex && kSpeciesIncrObs) {
        // Trivial Species obs (every pattern a bare `T()` with no
        // components or bonds) are skipped: rm_tlbr_rings declares 300
        // `Size_N R()=N` histogram observables with identical
        // structure, and per-event tracking across all 300 costs more
        // than the per-sample full-walk (< 0.3 s for 100 samples at
        // Step 1's baseline).  Full-walk is the cheaper path for this
        // class of obs.
        //
        // Not when a rate law reads it (issue #79).  For a rate-dependent
        // obs the fallback is not the per-sample full-walk — it is
        // compute_rate_dependent_observables, which full-walks after
        // EVERY event, so `Species Rtot rho()` over a pool of N cost
        // O(N) per event and the run went quadratic.  Tracking is
        // strictly cheaper the moment the walk is per-event, trivial
        // pattern or not.
        bool trivial_pat = true;
        for (auto& pat : obs.patterns) {
          if (pat.molecules.size() != 1 || !pat.molecules[0].components.empty() ||
              !pat.bonds.empty()) {
            trivial_pat = false;
            break;
          }
        }
        if (trivial_pat && !obs.rate_dependent) {
          continue; // fall back to sample-time full-walk
        }
        incr_obs_is_species[oi] = 1;
        incr_obs_is_tracked[oi] = 1;
        incr_tracked_obs_indices.push_back(oi);
        species_incr_any_tracked = true;
        // A tracked Species obs only settles when its dirty complexes are
        // flushed; being read by a rate law is what forces that flush to
        // run after every event rather than once per sample.
        if (obs.rate_dependent)
          species_incr_rate_dep = true;
      } else if (obs.rate_dependent) {
        // Rate-dependent obs that doesn't fit either path — keep the
        // existing rate_dep full-walk fallback.
        rate_dep_obs_indices.push_back(oi);
      }

      // Trivial-pattern detection (kept for tracked obs only).  Avoids
      // a per-event per-mid count_multi_molecule_embeddings call when
      // the pattern has no structural constraints (R(), L(), ...).
      // Per pattern, not per observable: a multi-pattern obs can mix
      // trivial and constrained patterns, and each one's contribution is
      // computed on its own.
      if (incr_obs_is_tracked[oi]) {
        int const n_pat = static_cast<int>(obs.patterns.size());
        incr_obs_pat_trivial[oi].assign(n_pat, 0);
        for (int pi = 0; pi < n_pat; ++pi) {
          auto& pat = obs.patterns[pi];
          if (pat.molecules.size() == 1 && pat.molecules[0].components.empty() && pat.bonds.empty())
            incr_obs_pat_trivial[oi][pi] = 1;
        }
      }
    }

    if (incr_tracked_obs_indices.empty() && rate_dep_obs_indices.empty()) {
      return;
    }
    use_incremental_obs = true;

    if constexpr (kObsIncrProfile) {
      obs_incr_profile_ = ObsIncrProfile{}; // reset
      obs_incr_profile_.obs.assign(n_obs, ObsIncrProfile::PerObs{});
      for (int const oi : incr_tracked_obs_indices) {
        auto& po = obs_incr_profile_.obs[oi];
        auto& ob = model.observables[oi];
        po.name = ob.name;
        po.type = ob.type;
        po.pat_count = static_cast<int>(ob.patterns.size());
        if (!ob.patterns.empty() && !ob.patterns[0].molecules.empty()) {
          po.seed_type_index = ob.patterns[0].molecules[0].type_index;
        }
        std::ostringstream sig;
        for (size_t pi = 0; pi < ob.patterns.size(); ++pi) {
          if (pi)
            sig << "||";
          sig << pattern_signature(ob.patterns[pi]);
        }
        po.pat_signature = sig.str();
      }
    }

    // Compute the max pattern diameter across tracked obs.  This
    // tells incremental_update_observables how far to BFS from each
    // directly-affected mid before per-mid contribs stabilise.  It bounds
    // only the piece of a pattern the seed's bonds reach; a pattern with
    // another piece needs whole complexes (see obs_span_).
    for (int const oi : incr_tracked_obs_indices) {
      for (auto& pat : model.observables[oi].patterns) {
        int const n_pm = static_cast<int>(pat.molecules.size());
        if (nary_slot_connected(pat, 0, n_pm))
          continue;
        const auto& obs = model.observables[oi];
        if (obs.rate_dependent || read_locally.count(obs.name) != 0) {
          obs_span_[oi] = ObsSpan::kEachEvent;
          any_obs_each_event_ = true;
          mark_remote_states(pat, 0, n_pm, /*seed=*/0, obs_cx_state_mask_);
        } else {
          obs_span_[oi] = ObsSpan::kEachSample;
          any_obs_each_sample_ = true;
        }
      }
    }

    // Per-pattern FastMatchSlot for the 2-mol-1-bond-fc specialization
    // on the obs-tracking path.  Eligibility matches the rule-side P6
    // template; ineligible patterns leave fm.enabled=false and fall
    // through to the generic BFS at dispatch time.
    if constexpr (kObsFastMatch) {
      for (int const oi : incr_tracked_obs_indices) {
        auto& obs = model.observables[oi];
        int const n_pat = static_cast<int>(obs.patterns.size());
        obs_pat_fm[oi].assign(n_pat, FastMatchSlot{});
        for (int pi = 0; pi < n_pat; ++pi) {
          auto& pat = obs.patterns[pi];
          int const n_pm = static_cast<int>(pat.molecules.size());
          if (n_pm != 2)
            continue;
          PatternAdj const pa = build_pattern_adjacency(pat, 0, n_pm);
          build_fastmatch_slot(pat, 0, n_pm, /*seed_pat_idx=*/0, pa, model, obs_pat_fm[oi][pi]);
        }
      }
    }

    // Seed per-mol contribs for every tracked obs, through the same
    // routines the per-event delta path uses — so seeding gets the
    // trivial-pattern and 2-mol-1-bond shortcuts too, and the two can
    // never answer differently.
    //
    // Molecules obs walk the distinct seed types of the observable's
    // patterns rather than one pass per pattern: `tracked_obs_contrib`
    // already sums a molecule's contribution across every pattern it can
    // seed, so visiting a molecule once is both necessary and
    // sufficient.  Species obs keep the patterns apart, so they walk
    // each pattern's own seed type into that pattern's own row.
    std::vector<int> seed_types;
    for (int const oi : incr_tracked_obs_indices) {
      auto& obs = model.observables[oi];
      int const n_pat = static_cast<int>(obs.patterns.size());
      if (incr_obs_is_species[oi] != 0) {
        auto& pat_contribs = obs_species_pat_contrib[oi];
        pat_contribs.assign(n_pat, std::vector<double>());
        for (int pi = 0; pi < n_pat; ++pi) {
          pat_contribs[pi].assign(n_mols, 0.0);
          int const t = obs.patterns[pi].molecules[0].type_index;
          for (int const mid : pool.molecules_of_type(t)) {
            if (!pool.molecule(mid).active)
              continue;
            pat_contribs[pi][mid] = tracked_obs_pattern_contrib(oi, pi, mid);
          }
        }
        continue;
      }
      obs_mol_contrib[oi].assign(n_mols, 0.0);
      seed_types.clear();
      for (auto& pat : obs.patterns) {
        int const t = pat.molecules[0].type_index;
        if (std::find(seed_types.begin(), seed_types.end(), t) == seed_types.end())
          seed_types.push_back(t);
      }
      for (int const t : seed_types) {
        for (int const mid : pool.molecules_of_type(t)) {
          if (!pool.molecule(mid).active)
            continue;
          obs_mol_contrib[oi][mid] = tracked_obs_contrib(oi, mid);
        }
      }
    }

    // For Species-tracked obs, seed per-cx totals and pass flags from
    // the per-mol contribs above.  These pass flags are also what
    // seed_tracked_obs_values() counts to settle the observable's
    // initial value, so the two are consistent by construction rather
    // than by two independent walks agreeing.
    if (species_incr_any_tracked) {
      for (int const oi : incr_tracked_obs_indices) {
        if (!incr_obs_is_species[oi])
          continue;
        auto& obs = model.observables[oi];
        int const n_pat = static_cast<int>(obs.patterns.size());
        obs_cx_match_count[oi].resize(n_pat);
        obs_cx_passed[oi].resize(n_pat);
        obs_species_pat_zero[oi].assign(n_pat, 0);
        for (int pi = 0; pi < n_pat; ++pi) {
          auto& pat = obs.patterns[pi];
          auto& pm = pat.molecules[0];
          obs_species_pat_zero[oi][pi] = species_quantity_admits_zero(pat) ? 1 : 0;
          auto& mc_map = obs_cx_match_count[oi][pi];
          auto& pass_map = obs_cx_passed[oi][pi];
          auto& contribs = obs_species_pat_contrib[oi][pi];
          // Walk each live complex that contains a type-matching mol.
          // Visited complexes are marked by stamping their member
          // molecules, the same allocation-free dedupe the Species full
          // walk in evaluate_observable uses (issue #62) — a fresh
          // unordered_set of complex ids here cost one hash node per
          // complex at every session build.
          ++obs_walk_cx_gen;
          if (obs_walk_cx_stamp.size() < static_cast<size_t>(pool.molecule_count()))
            obs_walk_cx_stamp.resize(pool.molecule_count(), 0);
          for (int const mid : pool.molecules_of_type(pm.type_index)) {
            if (!pool.molecule(mid).active)
              continue;
            if (obs_walk_cx_stamp[mid] == obs_walk_cx_gen)
              continue;
            int const cx = pool.complex_of(mid);
            obs_walk_cx_stamp[mid] = obs_walk_cx_gen;
            int total = 0;
            for (int const m : pool.molecules_in_complex(cx)) {
              if (m >= 0 && m < static_cast<int>(obs_walk_cx_stamp.size()))
                obs_walk_cx_stamp[m] = obs_walk_cx_gen;
              if (!pool.molecule(m).active)
                continue;
              if (pool.molecule(m).type_index != pm.type_index)
                continue;
              total += static_cast<int>(contribs[m]);
            }
            // A complex the pattern does not match leaves no entry at
            // all, whether or not its relation passes on a count of zero:
            // the maps hold the matched complexes only, and the unmatched
            // ones are counted from the pool's complex count instead (see
            // obs_species_pat_zero).  The flush erases such entries too.
            if (total == 0)
              continue;
            mc_map[cx] = total;
            pass_map[cx] = species_quantity_passes(pat, total) ? 1 : 0;
          }
        }
      }

      // Seed per-mid cx snapshot for every active mol.  Tracking
      // applies to all types (not just obs-seed types): a mid of an
      // unrelated type moving between complexes can still strand
      // type-matching peers whose cx membership thereby changes.
      species_mid_prev_cx.assign(n_mols, -1);
      for (int mid = 0; mid < n_mols; ++mid) {
        if (!pool.molecule(mid).active)
          continue;
        species_mid_prev_cx[mid] = pool.complex_of(mid);
      }
    }

    build_obs_site_index();
    seed_tracked_obs_values();
  }

  // Sort the tracked observables into the site index.  A pattern that names
  // no component counts a molecule for being there, so its row is listed
  // under `all` only.  What is left out sets obs_max_pattern_depth.
  void build_obs_site_index() {
    using Far = TypeObsIndex::Far;
    int const n_types = static_cast<int>(model.molecule_types.size());
    obs_site_index_.assign(n_types, {});
    for (int t = 0; t < n_types; ++t) {
      obs_site_index_[t].by_site.resize(model.molecule_types[t].components.size());
      obs_site_index_[t].far_by_site.resize(model.molecule_types[t].components.size());
    }
    obs_routes_.clear();
    obs_max_pattern_depth = 0;
    auto add = [](std::vector<int>& rows, int row) {
      if (rows.empty() || rows.back() != row)
        rows.push_back(row);
    };
    // Entries of one row follow each other, so a repeat is near the end.
    auto add_far = [](std::vector<Far>& list, Far const& f) {
      for (auto it = list.rbegin(); it != list.rend() && it->row == f.row; ++it)
        if (*it == f)
          return;
      list.push_back(f);
    };
    std::vector<IndexedSlot> slots;
    for (int const oi : incr_tracked_obs_indices) {
      const auto& pats = model.observables[oi].patterns;
      int const n_pat = static_cast<int>(pats.size());
      slots.assign(n_pat, {});
      bool indexed = true;
      bool multi = false;
      for (int pi = 0; pi < n_pat && indexed; ++pi) {
        int const n_mols = static_cast<int>(pats[pi].molecules.size());
        multi = multi || n_mols > 1;
        indexed = index_pattern(pats[pi], 0, n_mols, 0, pats[pi].bonded, slots[pi]) &&
                  std::all_of(slots[pi].mols.begin(), slots[pi].mols.end(), [&](const auto& m) {
                    return model.molecule_types[m.type].components.size() <= 64;
                  });
      }
      if (!indexed) {
        for (const auto& pat : pats)
          obs_max_pattern_depth = std::max(pattern_diameter(pat), obs_max_pattern_depth);
        continue;
      }
      obs_indexed_[oi] = 1;
      bool const is_species = incr_obs_is_species[oi] != 0;
      if (is_species)
        obs_indexed_species_.push_back(oi);
      for (int pi = 0; pi < n_pat; ++pi) {
        if (is_species)
          obs_rows_.push_back({oi, pi, pats[pi].molecules.size() > 1});
        else if (pi == 0)
          obs_rows_.push_back({oi, -1, multi});
        int const row = static_cast<int>(obs_rows_.size()) - 1;
        for (const auto& m : slots[pi].mols) {
          auto& idx = obs_site_index_[m.type];
          for (int const ci : m.sites)
            idx.sites |= uint64_t{1} << ci;
          if (m.steps.empty()) {
            add(idx.all, row);
            for (int const ci : m.sites)
              add(idx.by_site[ci], row);
          } else {
            Far const f{row, obs_routes_.route_for(m.type, m.steps)};
            add_far(idx.far_all, f);
            for (int const ci : m.sites)
              add_far(idx.far_by_site[ci], f);
          }
        }
      }
    }
    obs_row_visit_.assign(obs_rows_.size(), 0);
    obs_visit_ = 0;
    obs_rows_sized_ = pool.molecule_count();
  }

  // A Species-tracked observable's value out of the tracker's tables: the
  // (pattern, matched complex) pairs that pass, plus, for each pattern
  // whose relation a count of zero satisfies, every complex the pattern
  // does not match (issue #218).  The maps hold only matched complexes,
  // and the flush retires a complex from them as soon as it dies or stops
  // matching, so after a flush their size is the number of live complexes
  // the pattern matches.
  double species_tracked_value(int oi) const {
    double value = obs_species_matched_value[oi];
    auto const n_cx = static_cast<double>(pool.complexes().size());
    auto const& zero = obs_species_pat_zero[oi];
    for (size_t pi = 0; pi < zero.size(); ++pi)
      if (zero[pi] != 0)
        value += n_cx - static_cast<double>(obs_cx_match_count[oi][pi].size());
    return value;
  }

  // Settle obs_values for the tracked observables out of the tables
  // init_incremental_observables has just built, so Engine::initialize
  // does not have to full-walk them a second time.  The tables already
  // hold the walk's own terms: obs_mol_contrib is its per-molecule
  // embedding count, and obs_cx_passed is its per-complex verdict.  On a
  // million-molecule pool the duplicate walk was about half of session
  // build (issue #65).
  //
  // The equality this rests on is checked rather than asserted:
  // `kLocalObsTrackInvariant` (Debug and ASan builds) re-derives every
  // tracked observable from scratch here and aborts on a mismatch.
  void seed_tracked_obs_values() {
    if (incr_tracked_obs_indices.empty())
      return;
    ++eval_vars_gen;
    obs_values.resize(model.observables.size(), 0.0);
    for (int const oi : incr_tracked_obs_indices) {
      double value = 0.0;
      if (incr_obs_is_species[oi] != 0) {
        // Species: one per (pattern, complex) whose match count passed
        // that pattern's quantity predicate — the full walk's own sum,
        // which counts a complex once for each pattern it satisfies —
        // plus, for a pattern that passes on a count of zero, the
        // complexes it does not match.
        double matched = 0.0;
        for (const auto& pass_map : obs_cx_passed[oi])
          for (const auto& kv : pass_map)
            if (kv.second != 0)
              matched += 1.0;
        obs_species_matched_value[oi] = matched;
        value = species_tracked_value(oi);
      } else {
        // Molecules: the straight sum over per-molecule contribs, which
        // is what the full walk accumulates, pattern by pattern.
        for (double const contrib : obs_mol_contrib[oi])
          value += contrib;
      }
      obs_values[oi] = value;

      if constexpr (kLocalObsTrackInvariant) {
        double const from_scratch = evaluate_observable(model.observables[oi]);
        if (value != from_scratch) {
          fprintf(stderr,
                  "[local_obs_selfcheck] seeded obs_values disagrees with the "
                  "full walk at init: oi=%d name=%s type=%s seeded=%.17g "
                  "full_walk=%.17g\n",
                  oi, model.observables[oi].name.c_str(), model.observables[oi].type.c_str(), value,
                  from_scratch);
          std::abort();
        }
      }
    }
  }

  // A molecule an event deleted, and the type it had.  The type is kept
  // because a later step of the same event can give the slot to a molecule
  // of another type, and pool.molecule(mid).type_index is then the new one.
  struct DeletedMolecule {
    int mid;
    int type_index;
  };

  // One molecule's contribution to a tracked observable: the number of
  // embeddings of the observable's patterns seeded at `mid`, summed over
  // patterns.
  //
  // Both the init seeding walk and the per-event delta path want exactly
  // this number, so they share the routine rather than each writing out
  // the dispatch.  The dispatch is the part worth not duplicating (see
  // `tracked_obs_pattern_contrib`): a structurally unconstrained pattern
  // (`T()`) contributes one per molecule of its type with no matching at
  // all, a 2-molecule/1-bond pattern goes through the
  // `count_2mol_1bond_fc` specialization, and only what is left falls to
  // the generic BFS.  Seeding used to call the generic BFS
  // unconditionally while the per-event path took the shortcuts — half
  // of what session build had left after the duplicate observable walk
  // went away (issue #65).
  double tracked_obs_contrib(int oi, int mid) {
    double total = 0.0;
    int const n_pat = static_cast<int>(model.observables[oi].patterns.size());
    for (int pi = 0; pi < n_pat; ++pi)
      total += tracked_obs_pattern_contrib(oi, pi, mid);
    return total;
  }

  // One molecule's contribution to one pattern of a tracked observable.
  // The Molecules path wants these summed across the observable's
  // patterns (`tracked_obs_contrib` above), because that sum is the
  // observable.  The Species path wants them one pattern at a time: each
  // pattern carries its own quantity relation and its own per-complex
  // verdict, so the tallies never merge.
  double tracked_obs_pattern_contrib(int oi, int pi, int mid) {
    auto& mol = pool.molecule(mid);
    auto& pat = model.observables[oi].patterns[pi];
    if (!mol.active || mol.type_index != pat.molecules[0].type_index)
      return 0.0;
    if (incr_obs_pat_trivial[oi][pi] != 0)
      return 1.0;

    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.obs[oi].per_mid_calls++;
    }
    const FastMatchSlot* fm = nullptr;
    if constexpr (kObsFastMatch) {
      if (oi < static_cast<int>(obs_pat_fm.size()) &&
          pi < static_cast<int>(obs_pat_fm[oi].size()) && obs_pat_fm[oi][pi].enabled) {
        fm = &obs_pat_fm[oi][pi];
      }
    }
    int c;
    if (fm != nullptr) {
      c = count_2mol_1bond_fc(pool, mid, *fm, &cmm_fc_profile_);
      if constexpr (kObsFastMatchInvariant) {
        int const ref = count_multi_molecule_embeddings(pool, mid, pat, model);
        if (c != ref) {
          std::fprintf(stderr,
                       "[obs_fastmatch mismatch] oi=%d pi=%d mid=%d "
                       "seed_type=%d partner_type=%d specialized=%d generic=%d\n",
                       oi, pi, mid, fm->seed_type, fm->partner_type, c, ref);
          std::abort();
        }
      }
    } else {
      c = count_multi_molecule_embeddings(pool, mid, pat, model);
    }
    return static_cast<double>(c);
  }

  // Make room in tracked observable `oi`'s tables for every molecule slot.
  void grow_obs_rows(int oi) {
    int const n_mols = pool.molecule_count();
    if (incr_obs_is_species[oi]) {
      for (auto& contribs : obs_species_pat_contrib[oi])
        if (static_cast<int>(contribs.size()) < n_mols)
          contribs.resize(n_mols, 0.0);
    } else if (static_cast<int>(obs_mol_contrib[oi].size()) < n_mols) {
      obs_mol_contrib[oi].resize(n_mols, 0.0);
    }
  }

  // Recount one molecule's row.  A Molecules observable sums a molecule's
  // count over its patterns, straight into obs_values.
  void refresh_molecules_row(int oi, int mid) {
    double const old_c = obs_mol_contrib[oi][mid];
    double const new_c = tracked_obs_contrib(oi, mid);
    if (new_c == old_c)
      return;
    obs_mol_contrib[oi][mid] = new_c;
    obs_values[oi] += (new_c - old_c);
    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.obs[oi].contrib_deltas++;
    }
  }

  // A Species observable keeps its patterns apart until the flush adds them
  // up per (pattern, complex), because each pattern carries its own quantity
  // relation and contributes its own complex count.  The caller marks the
  // complex dirty.
  void refresh_species_row(int oi, int pi, int mid) {
    double const new_c = tracked_obs_pattern_contrib(oi, pi, mid);
    double& stored = obs_species_pat_contrib[oi][pi][mid];
    if (new_c == stored)
      return;
    stored = new_c;
    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.obs[oi].contrib_deltas++;
    }
  }

  void mark_obs_cx_dirty(int oi, int cx) {
    obs_dirty_cx[oi].insert(cx);
    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.obs[oi].dirty_inserts++;
    }
  }

  // Recount tracked observable `oi` at each molecule of `mids`, and carry the
  // changes into its tables.
  void recount_tracked_obs(int oi, const MolSet& mids) {
    int const n_mols = pool.molecule_count();
    int const n_pat = static_cast<int>(model.observables[oi].patterns.size());
    grow_obs_rows(oi);
    for (int const mid : mids) {
      if (mid < 0 || mid >= n_mols)
        continue;
      if (!incr_obs_is_species[oi]) {
        refresh_molecules_row(oi, mid);
        continue;
      }
      for (int pi = 0; pi < n_pat; ++pi)
        refresh_species_row(oi, pi, mid);
      if (pool.molecule(mid).active)
        mark_obs_cx_dirty(oi, pool.complex_of(mid));
    }
  }

  // Refresh the rows of the indexed observables this event can have moved.
  // Which those are is worked out as collect_rows_to_refresh does for the
  // rules: none for a molecule the event did not itself change, those that
  // read a changed component for one it did, on it or on the seeds a route
  // leads back to, and every row of the type for a new or deleted one.
  void refresh_indexed_observables(const MolSet& affected,
                                   const std::vector<DeletedMolecule>& deleted) {
    if (obs_rows_.empty())
      return;
    int const n_mols = pool.molecule_count();
    if (obs_rows_sized_ < n_mols) {
      for (auto const& row : obs_rows_)
        grow_obs_rows(row.oi);
      obs_rows_sized_ = n_mols;
    }

    obs_multi_rows_.clear();
    auto refresh_row = [&](const ObsRow& row, int mid) {
      if (row.pi < 0)
        refresh_molecules_row(row.oi, mid);
      else
        refresh_species_row(row.oi, row.pi, mid);
    };
    auto refresh = [&](const std::vector<int>& rows, int mid) {
      for (int const r : rows) {
        if (obs_row_visit_[r] == obs_visit_)
          continue;
        obs_row_visit_[r] = obs_visit_;
        if (obs_rows_[r].multi)
          obs_multi_rows_.emplace_back(r, mid);
        else
          refresh_row(obs_rows_[r], mid);
      }
    };
    auto refresh_far = [&](const std::vector<TypeObsIndex::Far>& list, int mid) {
      for (const auto& f : list)
        for (int const seed : obs_routes_.seeds_from(pool, f.route, mid))
          obs_multi_rows_.emplace_back(f.row, seed);
    };

    // The slot of a deleted molecule can already hold one of another type.
    // The observables over the type that left still have its row.
    for (auto const& d : deleted) {
      if (d.mid < 0 || d.mid >= n_mols || pool.molecule(d.mid).type_index == d.type_index)
        continue;
      ++obs_visit_;
      refresh(obs_site_index_[d.type_index].all, d.mid);
    }

    for (int const mid : affected) {
      if (mid < 0 || mid >= n_mols)
        continue;
      const auto& mol = pool.molecule(mid);
      const auto& idx = obs_site_index_[mol.type_index];
      ++obs_visit_;
      if (!mol.active) {
        refresh(idx.all, mid);
        continue;
      }
      if (mid >= static_cast<int>(event_mol_change_epoch.size()) ||
          event_mol_change_epoch[mid] != event_epoch)
        continue;
      uint64_t const changed = event_mol_change_mask[mid];
      obs_routes_.next_molecule();
      if (changed == ~uint64_t{0}) {
        refresh(idx.all, mid);
        refresh_far(idx.far_all, mid);
      } else {
        for (uint64_t left = changed & idx.sites; left != 0; left &= left - 1) {
          int const ci = lowest_bit(left);
          refresh(idx.by_site[ci], mid);
          refresh_far(idx.far_by_site[ci], mid);
        }
      }
      // The rows above went into this complex's counts, which can also move
      // with its members and no row change.  Every complex an event joined or
      // split holds a molecule whose bond it changed, so this covers it.  The
      // comparison with species_mid_prev_cx in the caller is not enough: a
      // molecule parted from its complex by a bond far from it is not in
      // `affected`, so if it later rejoins that complex, its last seen
      // complex id is the present one.
      for (int const oi : obs_indexed_species_)
        mark_obs_cx_dirty(oi, pool.complex_of(mid));
    }

    std::sort(obs_multi_rows_.begin(), obs_multi_rows_.end());
    obs_multi_rows_.erase(std::unique(obs_multi_rows_.begin(), obs_multi_rows_.end()),
                          obs_multi_rows_.end());
    for (auto const& [r, mid] : obs_multi_rows_)
      refresh_row(obs_rows_[r], mid);
  }

  // Bring the observables that wait for a sample up to date (ObsSpan).  Any
  // molecule whose count an event changed is, now, in the complex of one an
  // event touched: a later event can part the two only by breaking a bond
  // between them, and that touches the molecules at both ends of it.
  void recount_deferred_observables() {
    if (obs_deferred_mols_.empty())
      return;
    ++eval_vars_gen; // obs_values about to change
    whole_complexes(obs_deferred_mols_, obs_complexes_);
    for (int const oi : incr_tracked_obs_indices)
      if (obs_span_[oi] == ObsSpan::kEachSample)
        recount_tracked_obs(oi, obs_complexes_);
    obs_deferred_mols_.clear();
  }

  // Incrementally update tracked-observable values after affected
  // molecules have changed.
  //
  // Molecules path (existing): O(affected × tracked_molecules_obs) per
  // event — obs_values[oi] is updated in-place.
  //
  // Species path (new in Step 2): per affected mid, recompute contrib
  // and mark the mid's previous + current complexes dirty.  Flushed in
  // record_at before the next sample output.
  //
  // Both paths look only at the rows the event can have moved where the
  // observable is in the site index (refresh_indexed_observables), and at
  // every affected mid where it is not.
  //
  // `bond_changed` says whether the event made or broke a bond, which can
  // change a pattern its bonds do not join anywhere in the complex.
  // `deleted` lists the molecules it deleted, with the types they had.
  void incremental_update_observables(const MolSet& affected,
                                      const std::vector<DeletedMolecule>& deleted,
                                      bool bond_changed) {
    if (incr_tracked_obs_indices.empty())
      return;
    ++eval_vars_gen;

    using oip_clock = std::chrono::steady_clock;
    bool oip_sampled = false;
    oip_clock::time_point oip_t_total_start, oip_t_section;
    auto oip_dns = [](oip_clock::time_point a, oip_clock::time_point b) -> uint64_t {
      return static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
    };
    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.update_calls++;
      obs_incr_profile_.affected_sum += affected.size();
      oip_sampled = (obs_incr_profile_.update_calls % kObsIncrProfileSampleEvery) == 0;
      if (oip_sampled) {
        obs_incr_profile_.update_sampled++;
        oip_t_total_start = oip_clock::now();
        oip_t_section = oip_t_total_start;
      }
    }

    int const n_mols = pool.molecule_count();
    if (species_incr_any_tracked && static_cast<int>(species_mid_prev_cx.size()) < n_mols) {
      species_mid_prev_cx.resize(n_mols, -1);
    }

    // Obs-depth BFS: rule BFS (in fire_rule) expands `affected` by
    // rule max_pattern_depth hops.  If obs_max_pattern_depth exceeds
    // that, per-mid contribs further away can still be stale (e.g. a
    // neighbor's state change invalidates a 2-mol obs pattern seeded
    // at our mid).  Re-expand here to cover obs reach.
    const MolSet* affected_ptr = &affected;
    if (obs_max_pattern_depth > max_pattern_depth) {
      obs_reach_.clear();
      obs_reach_.insert_all(affected);
      expand_over_bonds(obs_reach_, obs_max_pattern_depth);
      affected_ptr = &obs_reach_;
    }

    // No depth covers a pattern its own bonds do not join (issue #237), so
    // the observables with one are recounted over whole complexes, which
    // hold everything the walk above reached.
    if (any_obs_each_sample_)
      obs_deferred_mols_.insert_all(affected);
    bool const recount_complexes =
        any_obs_each_event_ &&
        (bond_changed || event_changed_flagged(affected, obs_cx_state_mask_));
    if (recount_complexes)
      whole_complexes(affected, obs_complexes_);

    refresh_indexed_observables(affected, deleted);

    for (int const oi : incr_tracked_obs_indices) {
      if (obs_indexed_[oi] != 0 || obs_span_[oi] == ObsSpan::kEachSample)
        continue;
      oip_clock::time_point oip_t_obs_start;
      if constexpr (kObsIncrProfile) {
        if (oip_sampled)
          oip_t_obs_start = oip_clock::now();
      }

      recount_tracked_obs(oi, recount_complexes && obs_span_[oi] == ObsSpan::kEachEvent
                                  ? obs_complexes_
                                  : *affected_ptr);

      if constexpr (kObsIncrProfile) {
        if (oip_sampled) {
          auto now = oip_clock::now();
          obs_incr_profile_.obs[oi].per_mid_ns += oip_dns(oip_t_obs_start, now);
        }
      }
    }

    if constexpr (kObsIncrProfile) {
      if (oip_sampled) {
        auto now = oip_clock::now();
        obs_incr_profile_.obs_loop_ns += oip_dns(oip_t_section, now);
        oip_t_section = now;
      }
    }

    // Dirty the previous cx for any mid whose complex changed since
    // the last event touched it.  The dirty marker is applied to
    // every tracked Species obs, not just the ones seeded at the
    // moving mid's type: a B mid moving between complexes can strand
    // T peers whose cx membership changed even though the T peers
    // themselves aren't in `affected`.  Flushing the prev cx ensures
    // its stale pass flag is reconciled from live membership.
    if (species_incr_any_tracked) {
      for (int const mid : affected) {
        if (mid < 0 || mid >= n_mols)
          continue;
        auto& mol = pool.molecule(mid);
        int const cx_now = mol.active ? pool.complex_of(mid) : -1;
        int const cx_prev = species_mid_prev_cx[mid];
        if (cx_prev != -1 && cx_prev != cx_now) {
          for (int const oi : incr_tracked_obs_indices) {
            if (!incr_obs_is_species[oi])
              continue;
            obs_dirty_cx[oi].insert(cx_prev);
            if (cx_now >= 0)
              obs_dirty_cx[oi].insert(cx_now);
          }
        }
        species_mid_prev_cx[mid] = cx_now;
      }
    }

    if constexpr (kObsIncrProfile) {
      if (oip_sampled) {
        auto now = oip_clock::now();
        obs_incr_profile_.prev_cx_loop_ns += oip_dns(oip_t_section, now);
        obs_incr_profile_.update_total_ns += oip_dns(oip_t_total_start, now);
      }
    }
  }

  // Flush dirty complexes for Species-tracked obs and sync obs_values.
  // Called from record_at before record_time_point so the sample output
  // sees up-to-date values, and — with `rate_dep_only` — after every
  // event, so a dynamic rate law reads a settled value (issue #79).
  //
  // The per-event call settles only the obs a rate law actually reads.
  // Every other Species obs keeps its once-per-sample cadence: its value
  // is not consulted between samples, and flushing it on every event
  // would re-introduce, per unrelated obs, exactly the per-event charge
  // this issue is about.  Dead-complex bookkeeping is NOT selective —
  // see below.
  void flush_species_incr_observables(bool rate_dep_only = false) {
    if (!species_incr_any_tracked)
      return;
    ++eval_vars_gen; // obs_values about to change → invalidate eval_vars_flat

    using oip_clock = std::chrono::steady_clock;
    bool oip_flush_sampled = false;
    oip_clock::time_point oip_flush_start;
    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.flush_calls++;
      // Flush fires once per sample (O(n_steps+1)), so it is cheap to
      // full-sample regardless of K.  Sample every call.
      oip_flush_sampled = true;
      if (oip_flush_sampled) {
        obs_incr_profile_.flush_sampled++;
        oip_flush_start = oip_clock::now();
      }
    }

    // Consume the pool's side-channel list of cxs that died via
    // merge/delete since the last flush.  Any stored cx_match_count
    // entry for such a cx is stale and must be re-flushed to drop its
    // obsolete pass flag (a cx can die without any of its former
    // members being bond-endpoints in the event that killed it).
    std::vector<int> dead_cxs;
    pool.consume_dead_cxs(dead_cxs);
    if constexpr (kObsIncrProfile) {
      obs_incr_profile_.flush_dead_cx_sum += dead_cxs.size();
    }
    // Fold the dead complexes into EVERY Species obs's dirty set before
    // any obs is skipped.  consume_dead_cxs drains the pool's side
    // channel, so a per-event call that only looked at the rate-dep obs
    // would swallow the notification the once-per-sample obs still need
    // — their stored pass flag for that cx would never be retired.  The
    // dirty set is what carries it forward to their own next flush.
    for (int const oi : incr_tracked_obs_indices) {
      if (!incr_obs_is_species[oi])
        continue;
      for (auto& mc_map : obs_cx_match_count[oi]) {
        for (int const cx : dead_cxs) {
          if (mc_map.count(cx))
            obs_dirty_cx[oi].insert(cx);
        }
      }
    }

    for (int const oi : incr_tracked_obs_indices) {
      if (!incr_obs_is_species[oi])
        continue;
      auto& obs = model.observables[oi];
      if (rate_dep_only && !obs.rate_dependent)
        continue;
      int const n_pat = static_cast<int>(obs.patterns.size());
      auto& pat_contribs = obs_species_pat_contrib[oi];
      if constexpr (kObsIncrProfile) {
        obs_incr_profile_.flush_dirty_cx_sum += obs_dirty_cx[oi].size();
      }
      // Complex outer, pattern inner: the member list is resolved once
      // per dirty complex and re-read by each pattern, rather than once
      // per (pattern, complex) pair.
      for (int const cx : obs_dirty_cx[oi]) {
        const std::vector<int>& members = pool.molecules_in_complex(cx);
        for (int pi = 0; pi < n_pat; ++pi) {
          auto& pat = obs.patterns[pi];
          int const pm_type = pat.molecules[0].type_index;
          auto& mc_map = obs_cx_match_count[oi][pi];
          auto& pass_map = obs_cx_passed[oi][pi];
          auto& contribs = pat_contribs[pi];
          int total = 0;
          for (int const m : members) {
            if (!pool.molecule(m).active)
              continue;
            if (pool.molecule(m).type_index != pm_type)
              continue;
            if (m >= 0 && m < static_cast<int>(contribs.size()))
              total += static_cast<int>(contribs[m]);
          }
          // The maps hold matched complexes only; an unmatched one, if its
          // relation passes on zero, is counted by species_tracked_value.
          bool const new_pass = total > 0 && species_quantity_passes(pat, total);
          auto pit = pass_map.find(cx);
          bool const old_pass = (pit != pass_map.end()) && (pit->second != 0);
          if (new_pass != old_pass) {
            obs_species_matched_value[oi] += (new_pass ? 1.0 : -1.0);
          }
          if (total == 0) {
            // Dead, empty or unmatched cx: drop both maps, which also keeps
            // their size the number of complexes the pattern matches.
            mc_map.erase(cx);
            pass_map.erase(cx);
          } else {
            mc_map[cx] = total;
            pass_map[cx] = new_pass ? 1 : 0;
          }
        }
      }
      obs_dirty_cx[oi].clear();
      // Settled from the tables rather than moved by the deltas above: the
      // zero-match term follows the pool's complex count, which an event
      // that makes, deletes, joins or splits complexes moves as well.
      obs_values[oi] = species_tracked_value(oi);
    }

    if constexpr (kObsIncrProfile) {
      if (oip_flush_sampled) {
        auto now = oip_clock::now();
        obs_incr_profile_.flush_total_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - oip_flush_start).count();
      }
    }
  }

  double evaluate_observable(const Observable& obs) {
    double total = 0;
    RecordAtProfile::PerObs* rap_po = nullptr;
    if constexpr (kRecordAtProfile) {
      if (rap_profile_.active_oi >= 0 &&
          rap_profile_.active_oi < static_cast<int>(rap_profile_.obs.size())) {
        rap_po = &rap_profile_.obs[rap_profile_.active_oi];
      }
    }
    for (auto& pat : obs.patterns) {
      if (pat.molecules.empty())
        continue;
      auto& pm = pat.molecules[0];
      bool const multi = pat.molecules.size() > 1;

      // A `{MatchOnce}` pattern on a Molecules observable adds 1 per
      // complex it matches, as a Species pattern does (issue #165), so it
      // takes the Species branch below; it has no quantity relation.
      if (obs.type == "Molecules" && !pat.match_once) {
        if constexpr (kRecordAtProfile) {
          if (rap_po)
            rap_po->molecules_branch_calls++;
        }
        // Count embeddings across all molecules of matching type
        for (int const mid : pool.molecules_of_type(pm.type_index)) {
          if (!pool.molecule(mid).active)
            continue;
          if constexpr (kRecordAtProfile) {
            if (rap_po)
              rap_po->n_embed_calls++;
          }
          if (multi) {
            total += count_multi_molecule_embeddings(pool, mid, pat, model);
          } else {
            total += count_embeddings_single(pool, mid, pm, model);
          }
        }
      } else {
        if constexpr (kRecordAtProfile) {
          if (rap_po)
            rap_po->species_branch_calls++;
        }
        // Species: count complexes on which the pattern passes.
        //
        // Dedupe by stamping the molecules of each complex already
        // visited, not by inserting its complex id into a set.  The set
        // was rebuilt from empty on every call and grew one node per
        // complex, so a sample of a million-complex pool spent more time
        // hashing than counting matches — and every untracked Species
        // observable pays this walk at every sample time (issue #62).
        // Molecule ids are dense, so a generation-stamped side table is
        // an allocation-free equivalent.
        ++obs_walk_cx_gen;
        if (obs_walk_cx_stamp.size() < static_cast<size_t>(pool.molecule_count()))
          obs_walk_cx_stamp.resize(pool.molecule_count(), 0);
        double n_cx_visited = 0;
        for (int const mid : pool.molecules_of_type(pm.type_index)) {
          if (!pool.molecule(mid).active)
            continue;
          if (obs_walk_cx_stamp[mid] == obs_walk_cx_gen) {
            if constexpr (kRecordAtProfile) {
              if (rap_po)
                rap_po->n_counted_cx_hits++;
            }
            continue;
          }
          int const cx = pool.complex_of(mid);
          obs_walk_cx_stamp[mid] = obs_walk_cx_gen;
          if constexpr (kRecordAtProfile) {
            if (rap_po)
              rap_po->n_cx_visited++;
          }

          // Count total pattern matches across the entire complex.
          // For quantity constraints like "species with exactly N matches",
          // we need the complex-wide total, not just one molecule's count.
          // A molecule with no bonded component is alone in its complex,
          // so resolving `cx` through the complex map would only hand
          // back {mid}.  Free monomers are the bulk of most pools, and
          // that map lookup was the last per-molecule hash in this walk.
          bool cx_is_singleton = true;
          for (int const cid : pool.molecule(mid).comp_ids) {
            if (pool.component(cid).bond_partner >= 0) {
              cx_is_singleton = false;
              break;
            }
          }
          obs_walk_singleton_scratch[0] = mid;
          const std::vector<int>& cx_members =
              cx_is_singleton ? obs_walk_singleton_scratch : pool.molecules_in_complex(cx);

          int match_count = 0;
          for (int const m : cx_members) {
            if constexpr (kRecordAtProfile) {
              if (rap_po)
                rap_po->n_cx_members_walked++;
            }
            if (m >= 0 && m < static_cast<int>(obs_walk_cx_stamp.size()))
              obs_walk_cx_stamp[m] = obs_walk_cx_gen;
            if (!pool.molecule(m).active)
              continue;
            if (pool.molecule(m).type_index != pm.type_index)
              continue;
            if constexpr (kRecordAtProfile) {
              if (rap_po)
                rap_po->n_embed_calls++;
            }
            if (multi) {
              match_count += count_multi_molecule_embeddings(pool, m, pat, model);
            } else {
              match_count += count_embeddings_single(pool, m, pm, model);
            }
          }

          ++n_cx_visited;
          if (species_quantity_passes(pat, match_count))
            total += 1;
        }
        // A relation a count of zero satisfies (`R()<1`) passes on every
        // complex the walk never reached too: those hold no molecule of
        // the pattern's first type, so no match (issue #218).
        if (species_quantity_admits_zero(pat))
          total += static_cast<double>(pool.complexes().size()) - n_cx_visited;
      }
    }
    return total;
  }

  // --- Local function evaluation ---

  // Evaluate an observable over a set of candidate molecules.
  // When complex_wide is true, candidates are all molecules in mol_id's complex;
  // otherwise only mol_id itself is considered.
  // `obs_idx` is the observable's index in model.observables — used only
  // by the issue #10 spike instrumentation to key the redundancy tracker.
  // Not `const`: the spike mutates expr_eval_profile_ / eoo_spike_prev_.
  // From-scratch recompute of an observable's value seeded at mol_id.
  // `width` accumulates count_embeddings_* invocations — the real work
  // unit, read by the issue #10 spike counters and zero on the fast path.
  //
  // Each pattern counts as BNG2's `Observable::evaluate` counts it (issue
  // #165): a plain Molecules pattern adds its matches, while a Species
  // pattern, or a `{MatchOnce}` one, adds 1 where it matches (a Species
  // pattern's quantity relation applied to those matches, none at all
  // included: `R()<1` adds 1 where there is no R, issue #218).  On one
  // molecule the matches are those whose first pattern molecule is
  // mol_id, as BNG2's `match($sg, 0, $mol_idx)`; complex-wide they are the
  // complex's.
  double evaluate_observable_on_recompute(const Observable& obs, int mol_id, bool complex_wide,
                                          uint64_t& width) const {
    double total = 0;
    for (auto& pat : obs.patterns) {
      if (pat.molecules.empty())
        continue;
      auto& pm = pat.molecules[0];
      bool const multi = pat.molecules.size() > 1;
      int matches = 0;
      if (complex_wide) {
        int const cx = pool.complex_of(mol_id);
        for (int const mid : pool.molecules_in_complex(cx)) {
          auto& mol = pool.molecule(mid);
          if (!mol.active || mol.type_index != pm.type_index)
            continue;
          ++width;
          matches += multi ? count_multi_molecule_embeddings(pool, mid, pat, model)
                           : count_embeddings_single(pool, mid, pm, model);
        }
      } else if (pool.molecule(mol_id).type_index == pm.type_index) {
        // A molecule of another type roots no match: 0, which a Species
        // relation like `R()<1` still passes on, as BNG2's
        // `match($sg, 0, $mol_idx)` does (issue #218).
        ++width;
        matches = multi ? count_multi_molecule_embeddings(pool, mol_id, pat, model)
                        : count_embeddings_single(pool, mol_id, pm, model);
      }
      if (obs.type == "Species" || pat.match_once)
        total += species_quantity_passes(pat, matches) ? 1 : 0;
      else
        total += matches;
    }
    return total;
  }

  // issue #10 spike: classify a call against the last computation of the
  // same (observable, scope-id) key.  Within one event the graph is
  // static, so an unchanged result last seen this same epoch is
  // reclaimable by per-event memoization; an unchanged result last seen in
  // an earlier epoch needs a persistent incremental tracker.  Fast-path
  // calls record width=0, so eoo_embed_counts now tracks only the work the
  // fallback recompute still performs — the spike confirms the fix.
  void eoo_record_spike(int obs_idx, int mol_id, bool complex_wide, double total, uint64_t width) {
    if constexpr (kExprEvalProfile) {
      auto& p = expr_eval_profile_;
      p.eoo_calls++;
      p.eoo_embed_counts += width;
      uint32_t const scope_id = complex_wide ? static_cast<uint32_t>(pool.complex_of(mol_id))
                                             : static_cast<uint32_t>(mol_id);
      uint64_t const key = (static_cast<uint64_t>(static_cast<uint32_t>(obs_idx)) << 33) |
                           (static_cast<uint64_t>(complex_wide) << 32) |
                           static_cast<uint64_t>(scope_id);
      if (complex_wide)
        p.eoo_complex_wide++;
      auto it = eoo_spike_prev_.find(key);
      if (it != eoo_spike_prev_.end() && it->second.value == total) {
        p.eoo_unchanged_total++;
        p.eoo_redundant_embed += width;
        if (it->second.epoch == eoo_spike_epoch_)
          p.eoo_unchanged_intra++;
      }
      if (it == eoo_spike_prev_.end())
        eoo_spike_prev_.emplace(key, EooSpikeRec{total, eoo_spike_epoch_});
      else
        it->second = EooSpikeRec{total, eoo_spike_epoch_};
    }
  }

  double evaluate_observable_on(const Observable& obs, int mol_id, bool complex_wide, int obs_idx) {
    if (!pool.molecule(mol_id).active)
      return 0.0;

    // issue #10 fast path: a Molecules-type tracked observable is
    // delta-maintained per-mid in obs_mol_contrib by
    // incremental_update_observables, which runs before the propensity
    // recompute each event — so obs_mol_contrib is post-event fresh here.
    // Per-molecule local eval is then a table read; complex-wide eval is a
    // sum of the per-mid contribs over the complex.  Either way no
    // embedding counts.  Species-type and rate-dependent observables, and
    // !use_incremental_obs models, are not in this table and take the
    // recompute fallback below.  So does the recount audit: a rate it read
    // off this table would be wrong in step with the one it checks.
    if (!recount_audit_cadence_.in_audit() && use_incremental_obs && obs_idx >= 0 &&
        obs_idx < static_cast<int>(incr_obs_is_tracked.size()) && incr_obs_is_tracked[obs_idx] &&
        !incr_obs_is_species[obs_idx]) {
      auto& contrib = obs_mol_contrib[obs_idx];
      double fast = 0.0;
      bool fast_ok = false;
      // obs_mol_contrib grows on molecule-count growth; if it has not
      // caught up to a mid we need, fall back to recompute.
      if (complex_wide) {
        int const cx = pool.complex_of(mol_id);
        fast_ok = true;
        for (int const mid : pool.molecules_in_complex(cx)) {
          if (mid >= static_cast<int>(contrib.size())) {
            fast_ok = false;
            fast = 0.0;
            break;
          }
          fast += contrib[mid];
        }
      } else if (mol_id < static_cast<int>(contrib.size())) {
        fast = contrib[mol_id];
        fast_ok = true;
      }
      if (fast_ok) {
        if constexpr (kLocalObsTrackInvariant) {
          uint64_t chk_width = 0;
          double const ref = evaluate_observable_on_recompute(obs, mol_id, complex_wide, chk_width);
          if (ref != fast) {
            std::fprintf(stderr,
                         "kLocalObsTrackInvariant: obs=%d mol=%d complex_wide=%d "
                         "table=%.17g recompute=%.17g\n",
                         obs_idx, mol_id, static_cast<int>(complex_wide), fast, ref);
            std::abort();
          }
        }
        eoo_record_spike(obs_idx, mol_id, complex_wide, fast, /*width=*/0);
        return fast;
      }
    }

    uint64_t width = 0;
    double const total = evaluate_observable_on_recompute(obs, mol_id, complex_wide, width);
    eoo_record_spike(obs_idx, mol_id, complex_wide, total, width);
    return total;
  }

  // Evaluate the rate of a local-function rule for a specific molecule.
  // For molecule-level argument binding: evaluates observables on the single
  // molecule (per-molecule scope).
  // For pattern-level argument binding: evaluates observables across the
  // molecule's entire complex (complex-wide scope).
  // Each value is checked as a rate (issue #147): the rule's propensity is a
  // running sum of these, which set_rule_propensity can then trust.
  double evaluate_local_rate(int rule_idx, int mol_id) {
    ++rule_local_rate_evals[rule_idx];
    const Rule& rule = model.rules[rule_idx];
    if (rule.rate_law.arrhenius)
      return checked_rate(rule, arrhenius_weight(rule, mol_id, 0), "");
    // DOR1 (issue #34): this side carries no per-instance factor, so it
    // weighs in at its plain embedding count.  Returning 1 here — rather than
    // branching at every call site — keeps local_propensity = count_a/corr_a.
    if (rule.rate_law.unity_factor_a)
      return 1.0;
    return checked_rate(rule,
                        evaluate_local_factor(rule.rate_law.function_name,
                                              rule.rate_law.local_arg_is_molecule, mol_id),
                        rule.rate_law.function_name);
  }

  // FunctionProduct B-side factor f2 evaluated at a reactant-B molecule.
  double evaluate_local_rate_b(int rule_idx, int mol_id) {
    ++rule_local_rate_evals[rule_idx];
    const Rule& rule = model.rules[rule_idx];
    if (rule.rate_law.arrhenius)
      return checked_rate(rule, arrhenius_weight(rule, mol_id, 1), "");
    if (rule.rate_law.unity_factor_b)
      return 1.0;
    return checked_rate(rule,
                        evaluate_local_factor(rule.rate_law.function_name_b,
                                              rule.rate_law.local_arg_is_molecule_b, mol_id),
                        rule.rate_law.function_name_b);
  }

  // The weight an Arrhenius rule on the exact path keeps on a molecule at one
  // end of its bond (issue #109), an upper bound on the rate of any firing
  // there; arrhenius_accepts thins each firing down to its own rate.
  //  - Unbinding: the largest rate among the molecule's bonds of the rule's
  //    kind, each counted exactly.
  //  - Binding: dG splits into a term each end's own complex decides
  //    (em_delta_g_end) and, for each pattern bond of the rule's kind, a
  //    product of matches on the two sides (ArrheniusExact::Cut).  Each
  //    end's weight carries its own term, and a product whose other side is
  //    the cut site alone, which is then exactly this side's matches.  The
  //    end-0 weight also carries exp(-Ea0).  A product with context on both
  //    sides is split by class (ArrheniusExact::split): this rule takes the
  //    pairs whose end 1 matches side 1 a given number of ways, end 1's
  //    weight is 0 for any other, and end 0's carries the product exactly.
  //    One with too many classes to split is carried at its largest where
  //    that raises the rate, and not at all where it lowers it.  So end-0
  //    weight * end-1 weight bounds every pair's rate, and equals it unless
  //    a product is left unsplit.
  double arrhenius_weight(const Rule& rule, int mol, int end) const {
    const ArrheniusExact& ax = *rule.rate_law.arrhenius;
    const RateLaw& rl = rule.rate_law;
    const ArrheniusModel& am = model.arrhenius;
    double const coef = ax.reverse_half ? 1.0 - rl.arr_phi : rl.arr_phi;
    PoolView const view(pool, am.slot_names);
    const MoleculeInstance& m = pool.molecule(mol);
    const auto& names = am.slot_names[m.type_index];
    double best = 0.0;
    for (std::size_t k = 0; k < m.comp_ids.size(); ++k) {
      if (names[k] != ax.name[end])
        continue;
      int const c = m.comp_ids[k];
      int const partner = pool.component(c).bond_partner;
      if (!ax.binding) {
        if (partner < 0 || view.type_of(view.mol_of(partner)) != ax.type[1] ||
            view.name_of(partner) != ax.name[1])
          continue;
        double const dg = em_delta_g_bond(am, ax.patterns, view, c, partner, false);
        best = std::max(best, em_arrhenius_rate(rl.arr_ea0, rl.arr_phi, dg, ax.reverse_half));
        continue;
      }
      if (partner != -1)
        continue;
      double dg = em_delta_g_end(am, ax.patterns, view, c);
      bool in_class = true;
      for (std::size_t i = 0; i < ax.cuts.size() && in_class; ++i) {
        const auto& cut = ax.cuts[i];
        const EmPattern& p = am.patterns[cut.pattern];
        double const per_match = p.energy / p.automorphisms;
        // The class this rule takes for a split cut: how many ways side 1
        // matches, which end 0 multiplies by exactly and end 1 must have.
        int cls = -1;
        for (std::size_t k = 0; k < ax.split.size(); ++k)
          if (ax.split[k] == static_cast<int>(i))
            cls = ax.split_class[k];
        if (end == 1) {
          if (cls >= 0)
            in_class = em_count_rooted(cut.side1, view, cut.root_mol1, cut.root_comp1, c) == cls;
          else if (cut.single0 && !cut.single1)
            dg += per_match * static_cast<double>(em_count_rooted(cut.side1, view, cut.root_mol1,
                                                                  cut.root_comp1, c));
          continue;
        }
        if (cut.single0 && !cut.single1 && cls < 0)
          continue; // end 1 carries it
        if (cls < 0 && !cut.single1 && -coef * p.energy <= 0)
          continue; // the product can only lower the rate: bound it by none
        long const left = em_count_rooted(cut.side0, view, cut.root_mol0, cut.root_comp0, c);
        double const right = cls >= 0 ? cls : (cut.single1 ? 1.0 : cut.bound1);
        dg += per_match * static_cast<double>(left) * right;
      }
      if (!in_class)
        continue;
      double const ea0 = end == 0 ? rl.arr_ea0 : 0.0;
      best = std::max(best, std::exp(-(ea0 + (coef * dg))));
    }
    return best;
  }

  // Whether a drawn firing of an Arrhenius rule on the exact path fires
  // (issue #109): with probability its own rate, counted on the complexes it
  // joins or parts, over the weights it was drawn against.  A binding rule
  // has two reactant patterns, so select_reactants has already rejected a
  // pair in one complex.
  bool arrhenius_accepts(int ri, const ReactionMatch& match) {
    const Rule& rule = model.rules[ri];
    const ArrheniusExact& ax = *rule.rate_law.arrhenius;
    const RateLaw& rl = rule.rate_law;
    int const c = match.comp_ids[ax.flat[0]];
    int const d = match.comp_ids[ax.flat[1]];
    int const x = pool.mol_of_comp(c);
    int const y = pool.mol_of_comp(d);
    PoolView const view(pool, model.arrhenius.slot_names);
    // A rule split by class takes only the pairs whose end-1 site is in its
    // class (ArrheniusExact::split); a molecule with sites in several
    // classes is drawn by each class's rule, which keeps only its own.
    for (std::size_t k = 0; k < ax.split.size(); ++k) {
      const ArrheniusExact::Cut& cut = ax.cuts[ax.split[k]];
      if (em_count_rooted(cut.side1, view, cut.root_mol1, cut.root_comp1, d) != ax.split_class[k])
        return false;
    }
    double const dg = em_delta_g_bond(model.arrhenius, ax.patterns, view, c, d, ax.binding);
    double const rate = em_arrhenius_rate(rl.arr_ea0, rl.arr_phi, dg, ax.reverse_half);
    const RuleState& rs = rule_states[ri];
    double const bound = ax.binding ? rs.mol_aux[x].local_rate * rs.mol_aux[y].local_rate_b
                                    : rs.mol_aux[x].local_rate;
    if (rate > bound * (1 + 1e-9) && !arrhenius_bound_warned_) {
      // Cannot happen if the weights are right; say so rather than run on.
      arrhenius_bound_warned_ = true;
      fprintf(stderr,
              "WARN: rule '%s': an Arrhenius firing's rate %g exceeds the weight %g it was "
              "drawn against, so the rule runs slow; please report this\n",
              rule.name.c_str(), rate, bound);
    }
    return uniform() * bound < rate;
  }

  // Evaluate one named local-function factor at a molecule.  Backs both the
  // single-local-function rate law (evaluate_local_rate) and each of the two
  // FunctionProduct factors.  `per_molecule` selects per-molecule vs
  // complex-wide observable scope; `fn_name` selects which local function's
  // value to return after re-evaluating the local dependency chain.
  double evaluate_local_factor(const std::string& fn_name, bool per_molecule, int mol_id) {
    bool elr_sampled = false;
    std::chrono::steady_clock::time_point elr_t0;
    if constexpr (kExprEvalProfile) {
      expr_eval_profile_.evaluate_local_rate_calls++;
      elr_sampled =
          (expr_eval_profile_.evaluate_local_rate_calls % kExprEvalProfileSampleEvery == 0);
      if (elr_sampled) {
        expr_eval_profile_.sampled_local_rate_calls++;
        elr_t0 = std::chrono::steady_clock::now();
      }
    }
    update_eval_vars();

    // Save global values for the slots we are about to perturb.  A
    // follow-up rate eval (next rule in incremental_update, or this
    // rule's own next per-mol iteration) would otherwise see this
    // mol's per-mol overrides — and update_eval_vars's stale-flag
    // short-circuit means it can't re-read the global state from
    // model state.  Restoring keeps `eval_vars_flat` consistent with
    // `eval_vars_gen` so the cache survives the local-rate excursion.
    //
    // Buffer sizes are stable across calls (local_obs_indices and
    // eval_local_fn_slots are precomputed at engine init), so the
    // resize() is a no-op after the first call.
    eval_local_obs_save_.resize(local_obs_indices.size());
    for (size_t k = 0; k < local_obs_indices.size(); ++k)
      eval_local_obs_save_[k] = eval_vars_flat[eval_obs_slot[local_obs_indices[k]]];
    eval_local_fn_save_.resize(eval_local_fn_slots.size());
    for (size_t k = 0; k < eval_local_fn_slots.size(); ++k)
      eval_local_fn_save_[k] = eval_vars_flat[eval_gf_main_slot[eval_local_fn_slots[k]]];

    // Override observable slots with local evaluations at mol_id,
    // using precomputed local_obs_indices (avoids set rebuild + linear scan).
    // elr_sub is a rolling marker: on sampled calls it brackets first the
    // observable re-eval span, then the local-function expr::evaluate span,
    // so issue #6 can separate the ExprTk-addressable cost from the rest.
    std::chrono::steady_clock::time_point elr_sub;
    if constexpr (kExprEvalProfile) {
      if (elr_sampled)
        elr_sub = std::chrono::steady_clock::now();
    }
    eval_local_obs_value_.resize(local_obs_indices.size());
    for (size_t k = 0; k < local_obs_indices.size(); ++k) {
      int const oi = local_obs_indices[k];
      auto& obs = model.observables[oi];
      double const v = evaluate_observable_on(obs, mol_id, !per_molecule, oi);
      eval_local_obs_value_[k] = v;
      if (!local_obs_scope_conflict_)
        eval_vars_flat[eval_obs_slot[oi]] = v;
    }
    if constexpr (kExprEvalProfile) {
      if (elr_sampled) {
        auto const now = std::chrono::steady_clock::now();
        expr_eval_profile_.local_obs_eval_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - elr_sub).count());
        elr_sub = now;
      }
    }

    // Re-evaluate local functions only.  eval_local_fn_slots is in
    // settle order, so sequential evaluation resolves the chain
    // correctly.  Global functions were already settled by the
    // top-of-call update_eval_vars and DO NOT depend on local
    // observables (BNG2 emits local arg references only inside
    // is_local() functions).
    //
    // With a scope conflict in play the observable slots cannot be set
    // once for the whole chain: each function is given its own view —
    // localized where it tags the observable, the saved global value
    // where it reads it bare — immediately before it is evaluated.  Its
    // result lands in its own slot, so a caller later in the chain still
    // sees the value that function computed under its own scoping.
    for (int const i : eval_local_fn_slots) {
      if constexpr (kExprEvalProfile)
        expr_eval_profile_.local_fn_ast_evals++;
      if (local_obs_scope_conflict_) {
        auto const& mask = fn_local_obs_mask_[i];
        for (size_t k = 0; k < local_obs_indices.size(); ++k)
          eval_vars_flat[eval_obs_slot[local_obs_indices[k]]] =
              mask[k] != 0 ? eval_local_obs_value_[k] : eval_local_obs_save_[k];
      }
      try {
        eval_vars_flat[eval_gf_main_slot[i]] = expr_eval_.evaluate(gf_expr_id_[i]);
      } catch (...) {
        eval_vars_flat[eval_gf_main_slot[i]] = 0.0;
      }
    }
    if constexpr (kExprEvalProfile) {
      if (elr_sampled)
        expr_eval_profile_.local_expr_eval_ns +=
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - elr_sub)
                                      .count());
    }

    auto fit = model.function_index.find(fn_name);
    double const result =
        (fit != model.function_index.end()) ? eval_vars_flat[eval_gf_main_slot[fit->second]] : 0.0;

    // Restore the global view we cached on entry.
    for (size_t k = 0; k < local_obs_indices.size(); ++k)
      eval_vars_flat[eval_obs_slot[local_obs_indices[k]]] = eval_local_obs_save_[k];
    for (size_t k = 0; k < eval_local_fn_slots.size(); ++k)
      eval_vars_flat[eval_gf_main_slot[eval_local_fn_slots[k]]] = eval_local_fn_save_[k];

    if constexpr (kExprEvalProfile) {
      if (elr_sampled)
        expr_eval_profile_.evaluate_local_rate_ns +=
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - elr_t0)
                                      .count());
    }
    return result;
  }

  // --- One (rule, molecule) row ---

  // One rule as the two functions below need it, looked up once and used for
  // every molecule of the rule.  Looking it up again for each molecule made
  // `machine` and `ensemble` 3 to 5% slower (issue #128).  A short-lived view,
  // never assigned, so reference members are safe.
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  struct RowRule {
    int ri;
    const Rule& rule;
    RuleState& rs;
    const BindInfo& bi;
    int seed_a;
    int seed_b;
    const PatternMolecule& pm_a;
  };
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

  // Not for an n-ary rule, or one with no reactant molecule to seed on:
  // neither has per-molecule rows.  The references last as long as
  // `model.rules`, `rule_states` and `bind_infos` keep their size.
  RowRule row_rule(int ri) {
    const Rule& rule = model.rules[ri];
    RuleState& rs = rule_states[ri];
    assert(!rs.nary.enabled &&
           rs.seed_pat_a < static_cast<int>(rule.reactant_pattern.molecules.size()));
    return {ri,
            rule,
            rs,
            bind_infos[ri],
            rs.seed_pat_a,
            rs.seed_pat_b,
            rule.reactant_pattern.molecules[rs.seed_pat_a]};
  }

  // What the row of (rule `rr`, molecule `mid`) should be, worked out from the
  // pool as it stands: the A and B counts, the shared-component split, and
  // under a local rate law the molecule's rate on each side.  Overwrites `nd`
  // and `ndx`; an inactive molecule, or one of a type neither slot seeds on,
  // comes out all zero.  One part of the stored row is not part of the
  // answer: `percx_cx_a` / `percx_cx_b`, the per-complex tally's own record
  // (see PerMolRuleAux).
  //
  // Touches no total, no sampler and no stored row.  Under a local rate law it
  // does add to `rule_local_rate_evals`, and it reads and fills
  // `local_rate_cache` and `local_rate_cache_b`.  Those hold one rule's rates
  // by complex, so the caller clears them when it moves to another rule, or
  // when the pool or anything else the rate depends on has changed.  It moves
  // rest_epoch_ on at the same points, for the counts of rest_in_complex.
  //
  // With `keep_counts` the counts and their split are taken from the stored row
  // and only the rates are worked out.
  RM_ALWAYS_INLINE void compute_mol_row(const RowRule& rr, int mid, PerMolRuleData& nd,
                                        PerMolRuleAux& ndx, bool keep_counts = false) {
    nd = PerMolRuleData{};
    ndx = PerMolRuleAux{};
    if (mid >= pool.molecule_count() || !pool.molecule(mid).active)
      return;
    if (keep_counts) {
      nd = rr.rs.mol_data[mid];
      auto const& ax = rr.rs.mol_aux[mid];
      ndx.a_only = ax.a_only;
      ndx.b_only = ax.b_only;
      ndx.ab_both = ax.ab_both;
    } else {
      compute_mol_counts(rr, mid, nd, ndx);
    }
    compute_mol_rates(rr, mid, nd, ndx);
  }

  // The counts of compute_mol_row, for a live molecule.
  RM_ALWAYS_INLINE void compute_mol_counts(const RowRule& rr, int mid, PerMolRuleData& nd,
                                           PerMolRuleAux& ndx) {
    [[maybe_unused]] int const ri = rr.ri;
    auto& rule = rr.rule;
    auto& rs = rr.rs;
    auto& bi = rr.bi;
    int const seed_a = rr.seed_a;
    int const seed_b = rr.seed_b;
    auto& pm_a = rr.pm_a;

    // Count A embeddings
    if (pool.molecule(mid).type_index == pm_a.type_index) {
      if (rs.use_multi_mol_count) {
        if constexpr (kIncrUpdateProfile) {
          incr_profile_.count_a_multi_calls++;
          if (static_cast<int>(incr_profile_.per_rule_count_a_multi.size()) <= ri)
            incr_profile_.per_rule_count_a_multi.resize(ri + 1, 0);
          incr_profile_.per_rule_count_a_multi[ri]++;
        }
        nd.count_a = count_multi_slot(rule, rs, 0, mid);
      } else {
        if constexpr (kIncrUpdateProfile)
          incr_profile_.count_a_single_calls++;
        nd.count_a = count_embeddings_single(pool, mid, pm_a, model, nullptr, rs.seed_dedup_a());
      }
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.count_a_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }

    // Count B embeddings
    if (rule.molecularity >= 2 && seed_b >= 0 &&
        seed_b < static_cast<int>(rule.reactant_pattern.molecules.size())) {
      auto& pm_b = rule.reactant_pattern.molecules[seed_b];
      if (pool.molecule(mid).type_index == pm_b.type_index) {
        if (rs.use_multi_mol_count_b) {
          if constexpr (kIncrUpdateProfile)
            incr_profile_.count_b_multi_calls++;
          nd.count_b = count_multi_slot(rule, rs, 1, mid);
        } else {
          if constexpr (kIncrUpdateProfile)
            incr_profile_.count_b_single_calls++;
          nd.count_b = count_embeddings_single(pool, mid, pm_b, model, nullptr, rs.seed_dedup_b());
        }
      }
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.count_b_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }

    // Shared component analysis
    if (rs.needs_mol_aux) {
      if (rule.molecularity >= 2 && nd.count_a > 0 && nd.count_b > 0) {
        if constexpr (kIncrUpdateProfile)
          incr_profile_.shared_comp_calls++;
        compute_shared_components(pool, mid, rule, model, seed_a, seed_b, bi.bind_local_a,
                                  bi.bind_local_b, bi.seed_mol_a, bi.seed_mol_b, ndx.a_only,
                                  ndx.b_only, ndx.ab_both);
      } else {
        ndx.a_only = nd.count_a;
        ndx.b_only = nd.count_b;
      }
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.shared_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }
  }

  // The rates of compute_mol_row, for a live molecule whose counts are in `nd`.
  RM_ALWAYS_INLINE void compute_mol_rates(const RowRule& rr, int mid, const PerMolRuleData& nd,
                                          PerMolRuleAux& ndx) {
    int const ri = rr.ri;
    auto& rule = rr.rule;
    auto& rs = rr.rs;
    // Local rate computation.  For pattern-level argument binding,
    // local observables are complex-wide so the rate can be cached per
    // complex.  For molecule-level binding, each molecule may have a
    // different rate.
    if (rs.has_local_rates && nd.count_a > 0) {
      if constexpr (kIncrUpdateProfile)
        incr_profile_.local_rate_path_calls++;
      if (!rule.rate_law.local_arg_is_molecule) {
        // Pattern-level: cache per complex
        int const cx = pool.complex_of(mid);
        auto cit = local_rate_cache.find(cx);
        if (cit != local_rate_cache.end()) {
          ndx.local_rate = cit->second;
        } else {
          ndx.local_rate = evaluate_local_rate(ri, mid);
          local_rate_cache[cx] = ndx.local_rate;
        }
      } else {
        // Molecule-level: evaluate per molecule
        ndx.local_rate = evaluate_local_rate(ri, mid);
      }
      ndx.local_propensity = (nd.count_a / rs.embedding_correction_a) * ndx.local_rate;
    }

    // FunctionProduct B-side factor f2, mirroring the A-side path above
    // but keyed off count_b and the dedicated complex cache.
    if (rule.rate_law.type == RateLawType::FunctionProduct && nd.count_b > 0) {
      if (!rule.rate_law.local_arg_is_molecule_b) {
        int const cx = pool.complex_of(mid);
        auto cit = local_rate_cache_b.find(cx);
        if (cit != local_rate_cache_b.end()) {
          ndx.local_rate_b = cit->second;
        } else {
          ndx.local_rate_b = evaluate_local_rate_b(ri, mid);
          local_rate_cache_b[cx] = ndx.local_rate_b;
        }
      } else {
        ndx.local_rate_b = evaluate_local_rate_b(ri, mid);
      }
      ndx.local_propensity_b = (nd.count_b / rs.embedding_correction_b) * ndx.local_rate_b;
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.local_rate_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }
  }

  // Bring the stored row of (rule `rr`, molecule `mid`), and everything summed
  // or sampled from it, in line with the pool: the totals, the Fenwick
  // samplers and the per-complex tallies.  The rule's propensity is left to
  // the caller, once every row it wants is done.  `mid` must be inside the
  // rule's tables (grow_mol_tables), and what compute_mol_row asks of its
  // caller holds here too.
  //
  // rescan_all_molecules_for_rule is the from-scratch counterpart, and the
  // comment there lists where the two differ.
  // `keep_counts` is compute_mol_row's: the event moved no count of this row.
  RM_ALWAYS_INLINE void refresh_mol_row(const RowRule& rr, int mid, bool keep_counts = false) {
    int const ri = rr.ri;
    auto& rule = rr.rule;
    auto& rs = rr.rs;
    auto& old = rs.mol_data[mid];

    if constexpr (kIncrUpdateProfile) {
      incr_profile_.cache_misses++;
      if (static_cast<int>(incr_profile_.per_rule_recomputes.size()) <= ri)
        incr_profile_.per_rule_recomputes.resize(ri + 1, 0);
      incr_profile_.per_rule_recomputes[ri]++;
      if (incr_mid_sampled_)
        incr_mid_mark_ = iup_clock::now();
    }

    // Subtract old values.  The aux aggregates move only for the rule
    // shapes that keep an aux row, and leaving them at the zero the
    // rescan set is what a rule with no aux table has to say.  Nothing
    // reads a_only_total and its two siblings since the same-site
    // propensity moved to self_pair_total (issue #215); the zero-row
    // audit still reads the per-molecule split.
    rs.a_total -= old.count_a;
    rs.b_total -= old.count_b;
    if (rule.same_components)
      rs.self_pair_total -= static_cast<double>(old.count_a) * old.count_b;
    if (rs.needs_mol_aux) {
      auto const& oldx = rs.mol_aux[mid];
      rs.a_only_total -= oldx.a_only;
      rs.b_only_total -= oldx.b_only;
      rs.ab_both_total -= oldx.ab_both;
      if (rs.has_local_rates) {
        rs.local_propensity_total -= oldx.local_propensity;
        rs.local_nonzero[0] -= static_cast<int64_t>(oldx.local_propensity != 0);
      }
      if (rule.rate_law.type == RateLawType::FunctionProduct) {
        rs.local_propensity_b_total -= oldx.local_propensity_b;
        rs.local_nonzero[1] -= static_cast<int64_t>(oldx.local_propensity_b != 0);
      }
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.subtract_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }

    PerMolRuleData nd;
    PerMolRuleAux ndx;
    compute_mol_row(rr, mid, nd, ndx, keep_counts);

    // Add new values
    rs.a_total += nd.count_a;
    rs.b_total += nd.count_b;
    if (rule.same_components)
      rs.self_pair_total += static_cast<double>(nd.count_a) * nd.count_b;
    if (rs.needs_mol_aux) {
      rs.a_only_total += ndx.a_only;
      rs.b_only_total += ndx.b_only;
      rs.ab_both_total += ndx.ab_both;
      if (rs.has_local_rates) {
        rs.local_propensity_total += ndx.local_propensity;
        rs.local_nonzero[0] += static_cast<int64_t>(ndx.local_propensity != 0);
        rs.local_drift[0].replaced(rs.local_propensity_total);
      }
      if (rule.rate_law.type == RateLawType::FunctionProduct) {
        rs.local_propensity_b_total += ndx.local_propensity_b;
        rs.local_nonzero[1] += static_cast<int64_t>(ndx.local_propensity_b != 0);
        rs.local_drift[1].replaced(rs.local_propensity_b_total);
      }
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.add_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }

    // Update Fenwick trees for O(log N) sampling.  When mid exceeds the
    // tree's current size, we cannot use FenwickTree::ensure() alone:
    // resizing the underlying vector leaves the new ancestor nodes at 0,
    // so prior weights stop contributing to prefix sums at indices past
    // the old size — `find()` then descends through zero-valued nodes
    // and returns out-of-range positions.  Rebuild the tree from
    // rs.mol_data on growth instead: from every row and not from the live
    // molecules, since one this event deleted may still have its row, and
    // is taken out of the tree when its turn comes (issue #244).
    // Amortized cost is O(N log N) per doubling — i.e. O(log N) per
    // insertion.
    if (rs.use_fenwick_a && nd.count_a != old.count_a) {
      if constexpr (kIncrUpdateProfile)
        incr_profile_.fenwick_a_updates++;
      if (mid >= rs.fenwick_a.n) {
        int const new_n = std::max(mid + 1, rs.fenwick_a.n * 2);
        rs.fenwick_a.init(new_n);
        for (int m = 0; m < static_cast<int>(rs.mol_data.size()); ++m)
          if (rs.mol_data[m].count_a > 0)
            rs.fenwick_a.update(m, rs.mol_data[m].count_a);
      }
      rs.fenwick_a.update(mid, nd.count_a - old.count_a);
    }
    if (rs.use_fenwick_b && nd.count_b != old.count_b) {
      if constexpr (kIncrUpdateProfile)
        incr_profile_.fenwick_b_updates++;
      if (mid >= rs.fenwick_b.n) {
        int const new_n = std::max(mid + 1, rs.fenwick_b.n * 2);
        rs.fenwick_b.init(new_n);
        for (int m = 0; m < static_cast<int>(rs.mol_data.size()); ++m)
          if (rs.mol_data[m].count_b > 0)
            rs.fenwick_b.update(m, rs.mol_data[m].count_b);
      }
      rs.fenwick_b.update(mid, nd.count_b - old.count_b);
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.fenwick_ns += iup_dns(incr_mid_mark_, now);
        incr_mid_mark_ = now;
      }
    }

    rs.mol_data[mid] = nd;
    if (rs.needs_mol_aux) {
      // `ndx` is a fresh record, so it carries no memory of which complex
      // the pure-context tally is currently counting this molecule in.
      // Carry that across the overwrite: percx_sync is what moves the
      // hit, and it has to know where to take it from.
      auto& ax = rs.mol_aux[mid];
      ndx.percx_cx_a = ax.percx_cx_a;
      ndx.percx_cx_b = ax.percx_cx_b;
      ax = ndx;
    }
    if (rs.per_complex_a) {
      percx_sync(ri, 0, mid);
      if (rs.has_local_rates && rs.mol_aux[mid].percx_cx_a >= 0)
        percx_refresh_rate(rs, 0, rs.mol_aux[mid].percx_cx_a);
    }
    if (rs.per_complex_b) {
      percx_sync(ri, 1, mid);
      if (rs.has_local_rates && rs.mol_aux[mid].percx_cx_b >= 0)
        percx_refresh_rate(rs, 1, rs.mol_aux[mid].percx_cx_b);
    }

    if constexpr (kIncrUpdateProfile) {
      if (incr_mid_sampled_) {
        auto now = iup_clock::now();
        incr_profile_.store_ns += iup_dns(incr_mid_mark_, now);
      }
    }
  }

  // A local-rate rule's summed rate over its slot `slot` (0 = A, 1 = B), added
  // up afresh if rounding may have moved it by more than
  // kPropensityDriftTolerance of itself (issue #226).  A term that is large
  // beside the others rounds them away while it is in the sum, and leaves
  // its own rounding there when it goes.  Nothing else mends that:
  // recompute_total_propensity adds up the propensities these sums give.
  double settle_local_sum(const Rule& rule, RuleState& rs, int slot) const {
    bool const b = slot != 0;
    if (b ? rs.per_complex_b : rs.per_complex_a) {
      PerCxTally& t = tally_of(rs, slot);
      if (rs.percx_drift[slot].stale(t.rate_sum, kPropensityDriftTolerance)) {
        t.rate_sum = 0.0;
        for (int const cx : t.list)
          t.rate_sum += t.entries.at(cx).rep_rate;
        rs.percx_drift[slot].reset(t.rate_sum, t.list.size());
      }
      return t.rate_sum;
    }
    double& sum = b ? rs.local_propensity_b_total : rs.local_propensity_total;
    if (rs.local_drift[slot].stale(sum, kPropensityDriftTolerance)) {
      sum = 0.0;
      // A rule's rate can fall to 0 at every match again and again: 12,000
      // times in the 58,000 events of AN.
      if (rs.local_nonzero[slot] == 0) {
        rs.local_drift[slot].reset(sum, 0);
        return sum;
      }
      int const seed = b ? rs.seed_pat_b : rs.seed_pat_a;
      const auto& mols = pool.molecules_of_type(rule.reactant_pattern.molecules[seed].type_index);
      for (int const mid : mols)
        if (mid < static_cast<int>(rs.mol_aux.size()))
          sum += b ? rs.mol_aux[mid].local_propensity_b : rs.mol_aux[mid].local_propensity;
      rs.local_drift[slot].reset(sum, mols.size());
    }
    return sum;
  }

  // --- Incremental update after reaction firing ---

  std::vector<DeletedMolecule> retyped_slots; // scratch of collect_rows_to_refresh

  // The components of a molecule of its type that pattern molecule `pm` can
  // read, ascending, into `sites`.  False if `pm` names one the type lacks.
  bool component_sites(const PatternMolecule& pm, std::vector<int>& sites) const {
    sites.clear();
    if (pm.type_index < 0 || pm.type_index >= static_cast<int>(model.molecule_types.size()))
      return false;
    for (int local = 0; local < static_cast<int>(pm.components.size()); ++local) {
      std::vector<int> const fits = component_sites(pm, local);
      if (fits.empty())
        return false;
      sites.insert(sites.end(), fits.begin(), fits.end());
    }
    std::sort(sites.begin(), sites.end());
    sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
    return true;
  }

  // The same for its component `local` alone.
  std::vector<int> component_sites(const PatternMolecule& pm, int local) const {
    const auto& mtype = model.molecule_types[pm.type_index];
    std::vector<int> fits;
    for (int ci = 0; ci < static_cast<int>(mtype.components.size()); ++ci)
      if (pattern_component_fits(mtype, pm.components[local], ci))
        fits.push_back(ci);
    return fits;
  }

  // One slot of a rule as the site index sees it: each pattern molecule with
  // the components it reads, and for all but the seed the route to the seed.
  struct IndexedSlot {
    struct Mol {
      int type = -1;
      std::vector<int> sites;
      std::vector<SeedRoutes::Step> steps; // empty for the seed
    };
    std::vector<Mol> mols;
  };

  // False if the slot cannot be indexed: it has no seed, names a component
  // its type lacks, or has a molecule no bond path joins to the seed.
  bool index_slot(const Rule& rule, const RuleState& rs, int slot, IndexedSlot& out) const {
    return index_pattern(rule.reactant_pattern, slot_begin(rule, slot), slot_end(rule, slot),
                         slot == 0 ? rs.seed_pat_a : rs.seed_pat_b,
                         slot == 0 ? rs.pat_adj_a : rs.pat_adj_b, out);
  }

  // The same for the molecules [begin, end) of any pattern, counted from
  // `seed`.  `adj` is read only if there is more than one.
  bool index_pattern(const Pattern& pat, int begin, int end, int seed, const PatternAdj& adj,
                     IndexedSlot& out) const {
    out.mols.clear();
    if (begin < 0 || seed < begin || seed >= end || end > static_cast<int>(pat.molecules.size()))
      return false;

    // Breadth first from the seed, so that each route is a shortest one.
    std::vector<std::vector<SeedRoutes::Step>> steps(end);
    std::vector<char> reached(end, 0);
    std::vector<int> order{seed};
    reached[seed] = 1;
    for (std::size_t i = 0; i < order.size(); ++i) {
      int const p = order[i];
      IndexedSlot::Mol m;
      m.type = pat.molecules[p].type_index;
      if (!component_sites(pat.molecules[p], m.sites))
        return false;
      m.steps = steps[p];
      out.mols.push_back(std::move(m));
      if (end - begin == 1)
        break; // the adjacency is built for multi-molecule slots only
      for (const auto& e : adj.adj[p]) {
        int const q = e.other_mol;
        if (reached[q] != 0)
          continue;
        reached[q] = 1;
        order.push_back(q);
        // The way back from q crosses this bond first, then goes on as from p.
        SeedRoutes::Step step;
        step.near = component_sites(pat.molecules[q], e.other_local);
        step.type = pat.molecules[p].type_index;
        step.far = component_sites(pat.molecules[p], e.my_local);
        if (step.far.size() == model.molecule_types[step.type].components.size())
          step.far.clear(); // any component will do
        steps[q].push_back(std::move(step));
        steps[q].insert(steps[q].end(), steps[p].begin(), steps[p].end());
      }
    }
    return static_cast<int>(order.size()) == end - begin;
  }

  // Sort the rules into the site index.  Run by init_rule_states once every
  // rule has its slots and its first rescan, which sets has_local_rates.
  void build_site_index() {
    int const n_rules = static_cast<int>(model.rules.size());
    int const n_types = static_cast<int>(model.molecule_types.size());
    site_index.assign(n_types, {});
    for (int t = 0; t < n_types; ++t) {
      site_index[t].by_site.resize(model.molecule_types[t].components.size());
      site_index[t].far_by_site.resize(model.molecule_types[t].components.size());
    }
    seed_routes.clear();
    rows_to_refresh.assign(n_rules, {});
    rules_with_rows.clear();
    // Entries of one rule follow each other, so a repeat is near the end.
    auto add = [](std::vector<int>& rules, int ri) {
      if (rules.empty() || rules.back() != ri)
        rules.push_back(ri);
    };
    auto add_far = [](std::vector<TypeSiteIndex::Far>& list, TypeSiteIndex::Far const& f) {
      for (auto it = list.rbegin(); it != list.rend() && it->rule == f.rule; ++it)
        if (*it == f)
          return;
      list.push_back(f);
    };
    IndexedSlot slots[2];
    for (int ri = 0; ri < n_rules; ++ri) {
      auto& rs = rule_states[ri];
      const Rule& rule = model.rules[ri];
      int const n_slots = rule.molecularity;
      bool indexed =
          !rs.nary.enabled && !rs.needs_complex_expansion && (n_slots == 1 || n_slots == 2);
      for (int slot = 0; slot < n_slots && indexed; ++slot)
        indexed = index_slot(rule, rs, slot, slots[slot]);
      rs.site_indexed = indexed && !rs.has_local_rates;
      rs.counts_indexed = indexed && rs.has_local_rates;
      if (!indexed)
        continue;
      for (int slot = 0; slot < n_slots; ++slot) {
        for (const auto& m : slots[slot].mols) {
          auto& idx = site_index[m.type];
          for (int const ci : m.sites)
            if (ci < 64)
              idx.sites |= uint64_t{1} << ci;
          if (m.steps.empty()) {
            add(idx.all, ri);
            if (m.sites.empty())
              add(idx.any_change, ri);
            for (int const ci : m.sites)
              add(idx.by_site[ci], ri);
          } else {
            TypeSiteIndex::Far const f{ri, seed_routes.route_for(m.type, m.steps)};
            add_far(idx.far_all, f);
            for (int const ci : m.sites)
              add_far(idx.far_by_site[ci], f);
          }
        }
      }
    }
  }

  // Work out, for every indexed rule, which molecules the event can have
  // moved a row of.
  //
  // A one-molecule slot counts by its molecule's own components alone.  So a
  // molecule the event did not itself change (one the affected set reached
  // over bonds) moves no such row, and one it did change moves only the rows
  // of rules that read a changed component.  A new molecule carries every
  // bit, which covers its first row in every rule, and a deleted one has to
  // leave them all.
  //
  // A bonded slot counts by the components its pattern molecules name, each
  // on the molecule the bonds from the seed lead to.  A changed molecule that
  // can stand for one of them moves the rows of the seeds its route leads
  // back to.  Walking the bonds there are after the event is enough.  A match
  // that used a bond now gone met the first such bond, going out from its
  // seed, at a molecule stamped for losing it, and the bonds from there back
  // to the seed are all still there.  If that molecule is gone too, the bond
  // before it is, so it was the seed, whose row is taken out as a deleted
  // molecule's.
  void collect_rows_to_refresh(const MolSet& affected,
                               const std::vector<DeletedMolecule>& deleted) {
    for (int const ri : rules_with_rows)
      rows_to_refresh[ri].clear();
    rules_with_rows.clear();

    auto add_row = [&](int ri, int mid) {
      auto& rows = rows_to_refresh[ri];
      if (rows.empty())
        rules_with_rows.push_back(ri);
      else if (rows.back() == mid)
        return; // the rule reads two of the changed components
      rows.push_back(mid);
    };
    auto add = [&](const std::vector<int>& rules, int mid) {
      for (int const ri : rules)
        add_row(ri, mid);
    };
    auto add_far = [&](const std::vector<TypeSiteIndex::Far>& list, int mid) {
      for (const auto& f : list)
        for (int const seed : seed_routes.seeds_from(pool, f.route, mid))
          add_row(f.rule, seed);
    };
    auto add_site = [&](const TypeSiteIndex& idx, int ci, int mid) {
      add(idx.by_site[ci], mid);
      add_far(idx.far_by_site[ci], mid);
    };
    auto add_new = [&](const TypeSiteIndex& idx, int mid) {
      add(idx.all, mid);
      add_far(idx.far_all, mid);
    };

    // The slot of a deleted molecule can already hold one of another type.
    // The rules over the type that left still have its row.
    retyped_slots.clear();
    for (auto const& d : deleted)
      if (d.mid >= 0 && d.mid < pool.molecule_count() &&
          pool.molecule(d.mid).type_index != d.type_index)
        retyped_slots.push_back(d);

    for (int const mid : affected) {
      if (mid < 0 || mid >= pool.molecule_count())
        continue;
      const auto& mol = pool.molecule(mid);
      for (auto const& d : retyped_slots) // as few as the event's new molecules
        if (d.mid == mid)
          add(site_index[d.type_index].all, mid);
      const auto& idx = site_index[mol.type_index];
      if (!mol.active) {
        add(idx.all, mid);
        continue;
      }
      if (mid >= static_cast<int>(event_mol_change_epoch.size()) ||
          event_mol_change_epoch[mid] != event_epoch)
        continue;
      seed_routes.next_molecule();
      uint64_t const changed = event_mol_change_mask[mid];
      if (idx.by_site.size() > 64) {
        // More components than the mask has bits.  A record can also be of a
        // molecule the event deleted from this slot, whose type had more
        // components than this one.  The new molecule has its own.
        for (auto const& [m, ci] : event_wide_changes) {
          if (m != mid || ci >= static_cast<int>(idx.by_site.size()))
            continue;
          if (ci < 0)
            add_new(idx, mid);
          else
            add_site(idx, ci, mid);
        }
      } else if (changed == ~uint64_t{0}) {
        add_new(idx, mid);
        continue;
      } else {
        for (uint64_t left = changed & idx.sites; left != 0; left &= left - 1)
          add_site(idx, lowest_bit(left), mid);
      }
      if (changed != 0)
        add(idx.any_change, mid);
    }

    // Two changed molecules can lead to one seed.
    for (int const ri : rules_with_rows) {
      auto& rows = rows_to_refresh[ri];
      if (rows.size() < 2 ||
          (!rule_states[ri].use_multi_mol_count && !rule_states[ri].use_multi_mol_count_b))
        continue;
      std::sort(rows.begin(), rows.end());
      rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    }
  }

  // Mark the molecules of `rows`, until the next call.
  void mark_rows(const std::vector<int>& rows) {
    if (static_cast<int>(row_marks.size()) < pool.molecule_count())
      row_marks.resize(pool.molecule_count(), 0);
    ++row_mark;
    for (int const mid : rows)
      row_marks[mid] = row_mark;
  }

  // `affected_mols` holds every molecule whose rows the event may have moved,
  // the ones it deleted included; `deleted` gives those with their types.
  void incremental_update(const MolSet& affected_mols,
                          const std::vector<DeletedMolecule>& deleted) {
    // Pure-context per-complex tallies first (issue #33).  fire_rule may have
    // merged or split complexes, which moves molecules the affected-molecule
    // BFS below never visits — a molecule at the far end of a polymer keeps
    // its every component and still lands in a different complex.  Draining
    // before any count is touched means the rest of this routine only ever
    // sees a tally that already agrees with the pool about who is where.
    // The drain marks the rules whose tally it moved, so the needed-rule
    // buffer is cleared before it rather than with the rest of the dispatch.
    std::memset(rule_needed_buf.data(), 0, rule_needed_buf.size());
    percx_drain_moves();

    // issue #10 spike: each incremental_update is one event.  Advance the
    // epoch so evaluate_observable_on can tell intra-event repeats apart
    // from cross-event ones.
    if constexpr (kExprEvalProfile) {
      eoo_spike_epoch_++;
      expr_eval_profile_.eoo_events++;
    }
    // Measurement gate (kIncrUpdateProfile).  On sampled (1-in-K) calls we
    // bracket outer sub-phases with chrono; within those, every Mth per-mid
    // inner-loop entry records recompute-body sub-phase spans.  Logic below
    // is unchanged — every profile action is behind `if constexpr`.
    bool prof_sampled = false;
    iup_clock::time_point prof_t_total_start, prof_t_section_start;
    if constexpr (kIncrUpdateProfile) {
      incr_profile_.calls++;
      prof_sampled = (incr_profile_.calls % kIncrUpdateProfileSampleEvery) == 0;
      incr_profile_.mids_visited += affected_mols.size();
      if (prof_sampled) {
        incr_profile_.sampled_calls++;
        prof_t_total_start = iup_clock::now();
        prof_t_section_start = prof_t_total_start;
      }
    }

    // For local-rate rules, local observables are evaluated over the entire
    // complex.  A state change on one molecule alters observable values for
    // every molecule in the same complex, so we must expand to all complex
    // members — not just bonded neighbors.
    // A molecule the event deleted has no complex to expand, but it stays in
    // the set: the per-molecule pass below is what takes its counts and local
    // propensity out of the rule's totals.  Dropping it left a local-rate rule
    // pricing molecules that no longer exist.
    if (have_local_rules_) {
      whole_complexes(affected_mols, local_mols_);
      if constexpr (kIncrUpdateProfile) {
        incr_profile_.have_local_calls++;
        incr_profile_.mols_for_local_sum += local_mols_.size();
      }
    }
    const MolSet& mols_for_local = have_local_rules_ ? local_mols_ : affected_mols;
    collect_rows_to_refresh(affected_mols, deleted);

    if constexpr (kIncrUpdateProfile) {
      if (prof_sampled) {
        auto now = iup_clock::now();
        incr_profile_.expand_ns += iup_dns(prof_t_section_start, now);
        prof_t_section_start = now;
      }
    }

    // --- Type→rule index: only process rules relevant to affected types ---
    int const n_rules = static_cast<int>(model.rules.size());
    int const n_types = static_cast<int>(type_to_rules.size());

    // Collect unique types from affected molecules, then mark relevant rules
    {
      auto& type_seen = type_seen_;
      type_seen.assign(n_types, 0);
      auto const mark_type = [&](int t) {
        if (t >= 0 && t < n_types && !type_seen[t]) {
          type_seen[t] = 1;
          for (int const ri : type_to_rules[t])
            rule_needed_buf[ri] = 1;
        }
      };
      for (int const mid : affected_mols) {
        if (mid >= 0 && mid < pool.molecule_count())
          mark_type(pool.molecule(mid).type_index);
      }
      // A deleted molecule's slot can already hold one of another type.  The
      // loop above then marks the new type only, and the rules over the old
      // one would go on counting a molecule that is gone.
      for (auto const& d : deleted)
        mark_type(d.type_index);

      // For local-rate rules, also check expanded neighbor types
      if (have_local_rules_) {
        for (int const mid : mols_for_local) {
          if (mid >= 0 && mid < pool.molecule_count()) {
            int const t = pool.molecule(mid).type_index;
            if (t >= 0 && t < n_types && !type_seen[t]) {
              type_seen[t] = 1;
              for (int const ri : type_to_rules[t]) {
                if (rule_states[ri].has_local_rates)
                  rule_needed_buf[ri] = 1;
              }
            }
          }
        }
      }
    }

    // Dynamic rate rules always need propensity recomputation because
    // their rates depend on observables that may have changed.
    for (int const ri : dynamic_synthesis_rules)
      rule_needed_buf[ri] = 1;
    for (int const ri : dynamic_rate_rules)
      rule_needed_buf[ri] = 1;

    if constexpr (kIncrUpdateProfile) {
      if (prof_sampled) {
        auto now = iup_clock::now();
        incr_profile_.dispatch_ns += iup_dns(prof_t_section_start, now);
        prof_t_section_start = now;
      }
      // Histogram rules visited per call (always-on counter — cheap).
      int rv = 0;
      for (int ri = 0; ri < n_rules; ++ri)
        if (rule_needed_buf[ri])
          ++rv;
      incr_profile_.rules_visited += rv;
      int rb;
      if (rv <= 1)
        rb = 0;
      else if (rv == 2)
        rb = 1;
      else if (rv <= 4)
        rb = 2;
      else if (rv <= 8)
        rb = 3;
      else if (rv <= 16)
        rb = 4;
      else if (rv <= 32)
        rb = 5;
      else
        rb = 6;
      incr_profile_.rules_visited_hist[rb]++;
    }

    // Local rates over a moving global (issue #38): when one of those
    // globals moves, every instance's rate moves with it and no molecule
    // is marked affected, so the delta update below cannot see it and a
    // full rescan replaces it.  The observables were refreshed before this
    // call, so the rescan reads current values.
    //
    // Gated on the values, not on the rule's shape (issue #40).  If
    // nothing the rate reads globally has changed since the last rescan,
    // no per-instance rate can have changed either — the skip is exact,
    // not an approximation — and the rule drops through to the ordinary
    // delta path, which still owns whatever this event itself touched.
    // `time` and an unenumerable dependency have no value to compare and
    // keep the unconditional rescan.
    for (auto& w : global_dep_local_rules) {
      bool moved = w.always_dirty || !w.primed;
      for (size_t k = 0; k < w.obs_slots.size(); ++k) {
        int const oi = w.obs_slots[k];
        double const v =
            (oi >= 0 && oi < static_cast<int>(obs_values.size())) ? obs_values[oi] : 0.0;
        if (v != w.last[k]) {
          w.last[k] = v;
          moved = true;
        }
      }
      if (!moved)
        continue;
      w.primed = true;
      rescan_all_molecules_for_rule(w.rule_index);
      rule_needed_buf[w.rule_index] = 0;
    }

    for (int ri = 0; ri < n_rules; ++ri) {
      if (!rule_needed_buf[ri])
        continue;

      auto& rule = model.rules[ri];
      auto& rs = rule_states[ri];
      // Per-rule, NOT per-event: local_rate_cache is keyed by complex id
      // alone and caches the rule-specific local_rate.  Hoisting this
      // clear to per-event scope would let one rule's complex-wide rate
      // be reused for a different rule that touches the same complex —
      // wrong (it made AN/ANx fail the corpus tier; issue #10).
      local_rate_cache.clear();
      local_rate_cache_b.clear();
      ++rest_epoch_;
      if constexpr (kIncrUpdateProfile)
        incr_profile_.rule_local_rate_cache_clears++;

      if (rs.seed_pat_a >= static_cast<int>(rule.reactant_pattern.molecules.size())) {
        // Synthesis rule: recompute propensity if rate is dynamic
        if (rule.molecularity == 0 && rule.rate_law.is_dynamic) {
          double const rate = evaluate_rate(rule);
          set_rule_propensity(rs, rate);
        }
        if constexpr (kIncrUpdateProfile)
          incr_profile_.rules_skipped_needed++;
        continue;
      }

      // >= 3 reactant patterns (issue #24): refresh every slot's count for
      // each touched molecule, then let compute_propensity re-evaluate the
      // distinct-tuple sum from the updated subset totals.
      if (rs.nary.enabled) {
        for (int const mid : affected_mols)
          nary_update_mol(ri, mid);
        double const rate = evaluate_rate(rule);
        set_rule_propensity(rs, compute_propensity(rs, rule, rate));
        continue;
      }

      // The rows to bring up to date: for an indexed rule the ones the event
      // can have moved, otherwise one for every molecule of the affected
      // set, expanded to whole complexes for a local rate.
      const std::vector<int>& rows = rs.site_indexed      ? rows_to_refresh[ri]
                                     : rs.has_local_rates ? mols_for_local.list()
                                                          : affected_mols.list();

      // Where a row's counts stand, only its rate can have moved, and with no
      // match in it there is nothing to price.  A per-complex tally keeps a
      // record of its own of each row, so under one every row is refreshed.
      if (rs.counts_indexed)
        mark_rows(rows_to_refresh[ri]);
      bool const pass_empty = rs.counts_indexed && !rs.per_complex_a && !rs.per_complex_b;
      int64_t passed = 0;

      RowRule const rr = row_rule(ri);
      for (int const mid : rows) {
        // A molecule born since the table was last sized.
        if (mid >= static_cast<int>(rs.mol_data.size()))
          grow_mol_tables(rs, mid);

        bool const keep_counts = rs.counts_indexed && row_marks[mid] != row_mark;
        if (keep_counts && pass_empty && rs.mol_data[mid].count_a == 0 &&
            rs.mol_data[mid].count_b == 0) {
          ++passed;
          continue;
        }

        if constexpr (kIncrUpdateProfile) {
          incr_profile_.per_mid_entries++;
          if (!rs.site_indexed)
            incr_profile_.unindexed_entries++;
          if (static_cast<int>(incr_profile_.per_rule_entries.size()) <= ri)
            incr_profile_.per_rule_entries.resize(ri + 1, 0);
          incr_profile_.per_rule_entries[ri]++;
          if (prof_sampled) {
            incr_mid_sampled_ = (incr_profile_.inner_counter % kIncrUpdateProfileInnerSample) == 0;
            incr_profile_.inner_counter++;
            if (incr_mid_sampled_)
              incr_profile_.per_mid_sampled++;
          } else {
            incr_mid_sampled_ = false;
          }
        }

        refresh_mol_row(rr, mid, keep_counts);
      }
      if (passed != 0) {
        rs.local_drift[0].replaced_nothing(passed);
        if (rule.rate_law.type == RateLawType::FunctionProduct)
          rs.local_drift[1].replaced_nothing(passed);
      }
      // A row refreshed or computed from anywhere else is not a sample.
      if constexpr (kIncrUpdateProfile)
        incr_mid_sampled_ = false;

      // Recompute propensity (counted, not chrono-bracketed per rule —
      // bracketing was 8-10 extra now() calls per sampled call and
      // inflated total_est 50%).
      if constexpr (kIncrUpdateProfile)
        incr_profile_.propensity_recomputes++;
      double new_propensity;
      if (rule.rate_law.type == RateLawType::FunctionProduct) {
        double const s1 = settle_local_sum(rule, rs, 0);
        double const s2 = settle_local_sum(rule, rs, 1);
        new_propensity = s1 * s2 * dor_symmetry(rule);
      } else if (rs.has_local_rates) {
        new_propensity = settle_local_sum(rule, rs, 0) * dor_symmetry(rule);
      } else {
        double const rate = evaluate_rate(rule);
        new_propensity = compute_propensity(rs, rule, rate, percx_a(ri), percx_b(ri));
      }
      set_rule_propensity(rs, new_propensity);
    }

    if constexpr (kIncrUpdateProfile) {
      if (prof_sampled) {
        auto now = iup_clock::now();
        // rule_loop_ns = total time from end-of-dispatch to end-of-function
        incr_profile_.rule_loop_ns += iup_dns(prof_t_section_start, now);
        incr_profile_.total_ns += iup_dns(prof_t_total_start, now);
      }
    }
  }

  // --- Reactant selection ---

  ReactionMatch select_reactants(int rule_idx) {
    auto& rule = model.rules[rule_idx];
    auto& rs = rule_states[rule_idx];
    ReactionMatch match;

    int const seed_a = rs.seed_pat_a;

    // -- profile scaffolding (gated, see kSelectReactantsProfile) --
    using sr_clock = std::chrono::steady_clock;
    sr_clock::time_point sr_t0{};
    bool sr_sampled = false;
    if constexpr (kSelectReactantsProfile) {
      sr_profile_.calls++;
      sr_sampled = (sr_profile_.calls % kSelectReactantsProfileSampleEvery) == 0;
      if (sr_sampled)
        sr_t0 = sr_clock::now();
    }
    // `finish` is invoked at every exit.  outcome: 0=null_no_seed,
    // 1=null_post_sample, 2=success (including zero-order, which has no
    // reactants but is not a null event).
    auto sr_finish = [&](int path, int outcome) {
      if constexpr (kSelectReactantsProfile) {
        auto& p = sr_profile_;
        p.path_calls[path]++;
        if (outcome == 0)
          p.path_null_no_seed[path]++;
        else if (outcome == 1)
          p.path_null_post[path]++;
        else
          p.path_success[path]++;
        if (sr_sampled) {
          auto ns =
              std::chrono::duration_cast<std::chrono::nanoseconds>(sr_clock::now() - sr_t0).count();
          p.path_ns[path] += ns;
          p.path_hits[path]++;
          p.sampled_calls++;
        }
      }
    };

    if (rule.molecularity == 0) {
      // Zero-order synthesis: no reactants to select, just return empty match
      // (fire_rule will process Add operations via made_mols_)
      sr_finish(SrProfile::kPathZero, /*outcome=*/2);
      return match;
    }

    if (rs.nary.enabled) {
      // >= 3 reactant patterns (issue #24).  Draw each slot independently
      // ∝ its embedding count and retry until the n molecules are distinct;
      // the accepted distribution is then ∝ Π c_i(m_i) over distinct tuples,
      // which is exactly the measure compute_propensity integrates.  The
      // retry cap protects against pathological weight concentration (say
      // three slots over three molecules of wildly unequal count); hitting
      // it yields a null event, as the homodimer path does at its own cap.
      auto& ns = rs.nary;
      constexpr int kMaxNaryRetries = 256;
      std::vector<int> chosen(ns.n_slots, -1);
      bool distinct = false;

      for (int retry = 0; retry < kMaxNaryRetries && !distinct; ++retry) {
        bool empty_slot = false;
        for (int slot = 0; slot < ns.n_slots; ++slot) {
          chosen[slot] = nary_sample_slot(ns, slot);
          if (chosen[slot] < 0) {
            empty_slot = true;
            break;
          }
        }
        if (empty_slot) {
          sr_finish(SrProfile::kPathNary, /*outcome=*/0);
          return match;
        }
        distinct = true;
        for (int i = 0; i < ns.n_slots && distinct; ++i)
          for (int j = i + 1; j < ns.n_slots; ++j)
            if (chosen[i] == chosen[j]) {
              distinct = false;
              break;
            }
      }
      if (!distinct) {
        sr_finish(SrProfile::kPathNary, /*outcome=*/1);
        return match;
      }

      // BNGL's `+`: the reactants come from different complexes.  Applied
      // pairwise, as a null event, matching the two-slot behaviour.  The
      // propensity counts these draws, so rejecting them realizes the count
      // over different complexes exactly (see the NaryState comment).  This is
      // also what keeps a firing from consuming one molecule twice (issue
      // #26): a slot that spans several molecules may hold one that another
      // slot matches, but both slots' seeds are then in one complex.
      for (int i = 0; i < ns.n_slots; ++i)
        for (int j = i + 1; j < ns.n_slots; ++j)
          if (pool.complex_of(chosen[i]) == pool.complex_of(chosen[j])) {
            sr_finish(SrProfile::kPathNary, /*outcome=*/1);
            return match;
          }

      // Pick one embedding per slot and lay the components out flat.  Slot i
      // is seeded at pattern molecule ns.slot_seed[i]; a slot that spans
      // more than one pattern molecule (issue #26) has its remaining
      // molecules resolved by walking bonds out of that seed, exactly as the
      // bimolecular sampler resolves its own multi-molecule patterns.
      int const n_flat = rule.reactant_pattern.flat_comp_count();
      match.mol_ids.assign(rule.reactant_pattern.molecules.size(), -1);
      match.comp_ids.assign(n_flat, -1);

      for (int slot = 0; slot < ns.n_slots; ++slot) {
        int const pat_mi = ns.slot_seed[slot];
        auto& pm = rule.reactant_pattern.molecules[pat_mi];

        // A multi-molecule slot with a reaction center: draw uniformly among
        // the instances c_i(m) counted (issue #88).  Where seed embeddings,
        // whole matches and instances correspond one to one this is the
        // single draw over extending seed embeddings made below.
        if (ns.slot_multi[slot] != 0 && !ns.center[slot].empty()) {
          SlotInstances& si = slot_instances_a_;
          collect_slot_instances(si, pool, chosen[slot], rule.reactant_pattern, model,
                                 ns.slot_start[slot], ns.slot_end[slot], pat_mi, ns.slot_adj[slot],
                                 ns.center[slot]);
          if (si.size() == 0) {
            match.mol_ids.clear();
            sr_finish(SrProfile::kPathNary, /*outcome=*/1);
            return match;
          }
          int pick = static_cast<int>(uniform() * si.size());
          pick = std::min(pick, si.size() - 1);
          apply_slot_embedding(pool, rule.reactant_pattern, ns.slot_start[slot], ns.slot_end[slot],
                               si, si.first[pick], match);
          continue;
        }

        // A context slot with a choice of sites (issue #236): drawn over the
        // complete embeddings its count came from.  Any of them fires the
        // same reaction, so the first will do.
        if (ns.slot_walk[slot] != 0) {
          SlotInstances& si = slot_instances_a_;
          collect_slot_instances(si, pool, chosen[slot], rule.reactant_pattern, model,
                                 ns.slot_start[slot], ns.slot_end[slot], pat_mi, ns.slot_adj[slot],
                                 ns.center[slot], /*first_only=*/true);
          if (si.n_embs() == 0) {
            match.mol_ids.clear();
            sr_finish(SrProfile::kPathNary, /*outcome=*/1);
            return match;
          }
          apply_slot_embedding(pool, rule.reactant_pattern, ns.slot_start[slot], ns.slot_end[slot],
                               si, 0, match);
          continue;
        }

        std::vector<std::vector<int>> embs;
        count_embeddings_single(pool, chosen[slot], pm, model, &embs, ns.seed_dedup(slot));
        if (embs.empty()) {
          match.mol_ids.clear();
          sr_finish(SrProfile::kPathNary, /*outcome=*/1);
          return match;
        }

        // Write seed embedding `ei` into `m`, then, for a multi-molecule
        // slot, walk the slot's bonds out of the seed to place the rest.
        auto apply_emb = [&](int ei, ReactionMatch& m) {
          m.mol_ids[pat_mi] = chosen[slot];
          int flat_base = 0;
          for (int j = 0; j < pat_mi; ++j)
            flat_base += static_cast<int>(rule.reactant_pattern.molecules[j].components.size());
          int const nc = static_cast<int>(pm.components.size());
          for (int ci = 0; ci < nc && ci < static_cast<int>(embs[ei].size()); ++ci)
            m.comp_ids[flat_base + ci] = pool.molecule(chosen[slot]).comp_ids[embs[ei][ci]];
          if (ns.slot_multi[slot] == 0)
            return true;
          return resolve_pattern_context(rule.reactant_pattern, ns.slot_adj[slot],
                                         ns.slot_start[slot], ns.slot_end[slot], pat_mi,
                                         chosen[slot], embs[ei], m) &&
                 slot_match_valid(rule, ns.slot_start[slot], ns.slot_end[slot], m);
        };

        if (ns.slot_multi[slot] == 0) {
          // Single-molecule slot: every seed embedding is a whole match, so
          // one uniform draw settles it.  Untouched from the shape #24
          // shipped, so those rules keep their exact RNG stream.
          int ei = static_cast<int>(uniform() * embs.size());
          if (ei >= static_cast<int>(embs.size()))
            ei = static_cast<int>(embs.size()) - 1;
          apply_emb(ei, match);
          continue;
        }

        // Multi-molecule slot: only the seed embeddings that extend to a
        // whole match are physical reactions, and they are exactly what
        // c_i(m) counted for the propensity.  Filter first and draw among
        // the survivors — drawing over all seed embeddings and calling a
        // dead end a null event would dilute the rate by the fraction that
        // dead-ends (an A(d,d) bonded to a D and an E offers two seed
        // embeddings of `A(d!1).D(d!1)`, only one of which reaches the D).
        std::vector<int> extending;
        extending.reserve(embs.size());
        for (int ei = 0; ei < static_cast<int>(embs.size()); ++ei) {
          ReactionMatch trial = match;
          if (apply_emb(ei, trial))
            extending.push_back(ei);
        }
        if (extending.empty()) {
          match.mol_ids.clear();
          sr_finish(SrProfile::kPathNary, /*outcome=*/1);
          return match;
        }
        int pick = static_cast<int>(uniform() * extending.size());
        if (pick >= static_cast<int>(extending.size()))
          pick = static_cast<int>(extending.size()) - 1;
        apply_emb(extending[pick], match);
      }

      sr_finish(SrProfile::kPathNary, /*outcome=*/2);
      return match;
    }

    if (rule.molecularity <= 1) {
      // Unimolecular: sample molecule weighted by count_a (or local_propensity)
      auto& pm_a = rule.reactant_pattern.molecules[seed_a];
      bool const is_multi_pat = rule.reactant_pattern.molecules.size() > 1;
      int const uni_path = is_multi_pat ? (rs.fm_a.enabled ? SrProfile::kPathUniMultiFm
                                                           : SrProfile::kPathUniMultiGen)
                                        : SrProfile::kPathUniSingle;
      int const mol_id = rs.has_local_rates
                             ? sample_molecule_by_local_propensity(pm_a.type_index, rs)
                             : sample_molecule_weighted(pm_a.type_index, rs, true);
      if (mol_id < 0) {
        sr_finish(uni_path, /*outcome=*/0);
        return match;
      }

      bool const multi_mol_pattern = is_multi_pat;

      if (!multi_mol_pattern) {
        // Simple single-molecule unimolecular rule
        std::vector<std::vector<int>> embs;
        count_embeddings_single(pool, mol_id, pm_a, model, &embs, rs.seed_dedup_a());
        if constexpr (kSelectReactantsProfile) {
          sr_profile_.uni_single_embs_sum += embs.size();
          if (embs.empty())
            sr_profile_.uni_single_embs_empty++;
        }
        if (embs.empty()) {
          sr_finish(uni_path, /*outcome=*/1);
          return match;
        }
        int ei = static_cast<int>(uniform() * embs.size());
        if (ei >= static_cast<int>(embs.size()))
          ei = static_cast<int>(embs.size()) - 1;

        match.mol_ids.resize(rule.reactant_pattern.molecules.size(), -1);
        match.mol_ids[seed_a] = mol_id;

        int const n_flat = rule.reactant_pattern.flat_comp_count();
        match.comp_ids.resize(n_flat, -1);
        int base = 0;
        for (int mi = 0; mi < static_cast<int>(rule.reactant_pattern.molecules.size()); ++mi) {
          int const nc = static_cast<int>(rule.reactant_pattern.molecules[mi].components.size());
          if (mi == seed_a) {
            for (int ci = 0; ci < nc && ci < static_cast<int>(embs[ei].size()); ++ci) {
              int const actual_local = embs[ei][ci];
              match.comp_ids[base + ci] = pool.molecule(mol_id).comp_ids[actual_local];
            }
          }
          base += nc;
        }
      } else {
        // Multi-molecule unimolecular rule (e.g., E(s!1).S(p1~U!1) → ...)
        // Must resolve all pattern molecules via bond traversal from the seed.
        //
        // P6: when a FastMatchSlot is populated for this rule's reactant A,
        // dispatch to the 2-mol-1-bond-fc fast select; otherwise fall
        // through to the generic BFS.  With kFastSelectInvariant, run both
        // and assert mol_ids/comp_ids/RNG state all agree before returning.
        ReactionMatch full_match;
        if (rs.fm_a.enabled) {
          if (kFastSelectInvariant) {
            auto rng_before = rng;
            auto fast = select_2mol_1bond_fc_match(rule, rs, mol_id);
            auto rng_after_fast = rng;

            rng = rng_before;
            auto gen = select_multi_mol_unimolecular(rule, rs, mol_id);
            auto rng_after_gen = rng;

            bool const rng_ok = (rng_after_fast == rng_after_gen);
            bool const match_ok = (fast.mol_ids == gen.mol_ids && fast.comp_ids == gen.comp_ids);
            if (!rng_ok || !match_ok) {
              std::fprintf(stderr,
                           "[FastSelect mismatch] rule=%d seed_mol=%d "
                           "rng_ok=%d match_ok=%d\n"
                           "  fast.mol_ids.size=%zu gen.mol_ids.size=%zu "
                           "fast.comp_ids.size=%zu gen.comp_ids.size=%zu\n",
                           static_cast<int>(&rule - model.rules.data()), mol_id,
                           static_cast<int>(rng_ok), static_cast<int>(match_ok),
                           fast.mol_ids.size(), gen.mol_ids.size(), fast.comp_ids.size(),
                           gen.comp_ids.size());
              if (fast.mol_ids.size() == gen.mol_ids.size()) {
                for (size_t k = 0; k < fast.mol_ids.size(); ++k)
                  std::fprintf(stderr, "  mol_ids[%zu]: fast=%d gen=%d\n", k, fast.mol_ids[k],
                               gen.mol_ids[k]);
              }
              if (fast.comp_ids.size() == gen.comp_ids.size()) {
                for (size_t k = 0; k < fast.comp_ids.size(); ++k)
                  if (fast.comp_ids[k] != gen.comp_ids[k])
                    std::fprintf(stderr, "  comp_ids[%zu]: fast=%d gen=%d\n", k, fast.comp_ids[k],
                                 gen.comp_ids[k]);
              }
              std::abort();
            }
            full_match = std::move(gen);
          } else {
            full_match = select_2mol_1bond_fc_match(rule, rs, mol_id);
          }
        } else {
          full_match = select_multi_mol_unimolecular(rule, rs, mol_id);
        }
        if constexpr (kSelectReactantsProfile) {
          if (uni_path == SrProfile::kPathUniMultiFm) {
            if (full_match.mol_ids.empty())
              sr_profile_.uni_mm_fm_null++;
            else
              sr_profile_.uni_mm_fm_success++;
          } else {
            if (full_match.mol_ids.empty())
              sr_profile_.uni_mm_gen_null++;
            else
              sr_profile_.uni_mm_gen_success++;
          }
        }
        if (full_match.mol_ids.empty()) {
          sr_finish(uni_path, /*outcome=*/1);
          return match;
        }
        match = std::move(full_match);
      }

    } else {
      // Bimolecular
      int const seed_b = rs.seed_pat_b;
      auto& pm_a = rule.reactant_pattern.molecules[seed_a];
      auto& pm_b = rule.reactant_pattern.molecules[seed_b];

      // For `same_components` rules (one type binding one site name), the
      // propensity takes off Σ count_a(m)·count_b(m), the pairs in which one
      // molecule would be both reactants, so it is the rate over ordered
      // pairs of matches on two different molecules, times the symmetry
      // factor (issue #215).  The same-complex check below then takes the
      // realized rate down to the pairs in different complexes.  That
      // requires the (mol_a, mol_b) distribution the check is given to be
      // conditional on `mol_a != mol_b` — equivalently, retry the full pair
      // draw until distinct.  A retry cap bounds the cost when one molecule
      // carries nearly all the weight.  A draw that hits it is a null event,
      // which lowers the realized rate by a further factor 1 − P(same)^64,
      // P(same) being the chance that one pair draw picks one molecule
      // twice.  That is nothing in practice but not in the extreme: under
      // `P(a) + P(a)`, one P with 100 free sites and one with 1 realize 72%
      // of the rate.
      //
      // For non-same_components rules the historical `mol_a == mol_b` null
      // event stays — its propensity is the inflated form and rejection rate
      // matches it exactly.
      // FunctionProduct (DOR2): draw each reactant weighted by its own local
      // factor (local_propensity for A, local_propensity_b for B) instead of
      // by raw embedding count.  The propensity S1·S2 includes same-molecule
      // pairs, which the same-molecule null-event rejection below removes —
      // exact for distinct-type reactants, statistically exact otherwise.
      bool const is_function_product = (rule.rate_law.type == RateLawType::FunctionProduct);
      int mol_a = -1, mol_b = -1;
      if (rule.same_components && !is_function_product) {
        constexpr int kMaxRetries = 64;
        bool got_distinct = false;
        for (int retry = 0; retry < kMaxRetries; ++retry) {
          mol_a = sample_molecule_weighted(pm_a.type_index, rs, true);
          mol_b = sample_molecule_weighted(pm_b.type_index, rs, false);
          if (mol_a < 0 || mol_b < 0)
            break;
          if (mol_a != mol_b) {
            got_distinct = true;
            break;
          }
          if constexpr (kSelectReactantsProfile)
            sr_profile_.bimol_same_mol_rejects++;
        }
        if (mol_a < 0 || mol_b < 0) {
          sr_finish(SrProfile::kPathBimol, /*outcome=*/0);
          return match;
        }
        if (!got_distinct) {
          sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
          return match;
        }
      } else {
        if (is_function_product) {
          // A unity side's local_propensity is count/correction — proportional
          // to the raw embedding count — so draw it with the count-weighted
          // sampler, which is O(log N) via the Fenwick tree instead of the
          // local-propensity sampler's O(N) scan.  Same distribution.
          mol_a = rule.rate_law.unity_factor_a
                      ? sample_molecule_weighted(pm_a.type_index, rs, /*use_a=*/true)
                      : sample_molecule_by_local_propensity(pm_a.type_index, rs, /*use_b=*/false);
          mol_b = rule.rate_law.unity_factor_b
                      ? sample_molecule_weighted(pm_b.type_index, rs, /*use_a=*/false)
                      : sample_molecule_by_local_propensity(pm_b.type_index, rs, /*use_b=*/true);
        } else {
          mol_a = sample_molecule_weighted(pm_a.type_index, rs, true);
          mol_b = sample_molecule_weighted(pm_b.type_index, rs, false);
        }
        if (mol_a < 0 || mol_b < 0) {
          sr_finish(SrProfile::kPathBimol, /*outcome=*/0);
          return match;
        }
        // Reject if both reactants are the same molecule (always invalid).
        if (mol_a == mol_b) {
          if constexpr (kSelectReactantsProfile)
            sr_profile_.bimol_same_mol_rejects++;
          sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
          return match;
        }
      }

      // BNGL's `+`: the two reactants come from different complexes, as in
      // BNG2's network, so a ring closes only through a rule written with a
      // `.`.  This is also what keeps a firing from consuming one molecule
      // twice: a molecule pulled in through one pattern's bonds can be the
      // other pattern's match as well (`A(s,d!1).A(s,d!1) + A(s)` can draw
      // the dimer's second A for slot B), but then both are in one complex.
      // The propensity counts same-complex pairs, so rejecting them here as
      // null events realizes the count over different complexes exactly.
      if (pool.complex_of(mol_a) == pool.complex_of(mol_b)) {
        if constexpr (kSelectReactantsProfile)
          sr_profile_.bimol_same_cx_rejects++;
        sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
        return match;
      }

      int const n_pat_mols = static_cast<int>(rule.reactant_pattern.molecules.size());
      int const n_flat = rule.reactant_pattern.flat_comp_count();
      int const begin_a = slot_begin(rule, 0);
      int const end_a = slot_end(rule, 0);
      int const begin_b = slot_begin(rule, 1);
      int const end_b = slot_end(rule, 1);
      bool const multi_a = (end_a - begin_a) > 1;
      bool const multi_b = (end_b - begin_b) > 1;
      // A multi-molecule pattern with a reaction center is drawn over its
      // reaction instances — exactly what count_multi_mol_fast counted into
      // the weight this molecule was drawn by (issue #88).
      bool const inst_a = multi_a && !rs.center_a.empty();
      bool const inst_b = multi_b && !rs.center_b.empty();
      // A pure-context pattern its own bonds do not join (`E(s~1).E(s~0)`),
      // or join through a choice of sites (issue #236), is drawn over its complete embeddings at
      // the seed, which place the
      // `.`-joined pieces anywhere in the seed's complex, as count_ctx_walk
      // counted them.  apply_slot below walks bonds out of the seed and never
      // reaches those pieces, so every draw of such a rule used to be a null
      // event (issue #216).  The rule changes nothing the pattern matched, so
      // any embedding fires the same reaction and the walk stops at the first.
      bool const walk_a = rs.ctx_walk_a;
      bool const walk_b = rs.ctx_walk_b;

      // Sample embeddings (deduped by reacting-component targets so that
      // the uniform pick below selects among physically distinct reactions).
      std::vector<std::vector<int>> embs_a, embs_b;
      SlotInstances& si_a = slot_instances_a_;
      SlotInstances& si_b = slot_instances_b_;
      si_a.clear();
      si_b.clear();
      if (inst_a || walk_a)
        collect_slot_instances(si_a, pool, mol_a, rule.reactant_pattern, model, begin_a, end_a,
                               seed_a, rs.pat_adj_a, rs.center_a, /*first_only=*/walk_a);
      else
        count_embeddings_single(pool, mol_a, pm_a, model, &embs_a, rs.seed_dedup_a());
      if (inst_b || walk_b)
        collect_slot_instances(si_b, pool, mol_b, rule.reactant_pattern, model, begin_b, end_b,
                               seed_b, rs.pat_adj_b, rs.center_b, /*first_only=*/walk_b);
      else
        count_embeddings_single(pool, mol_b, pm_b, model, &embs_b, rs.seed_dedup_b());
      // What the uniform pick below ranges over: instances, complete
      // embeddings, or seed embeddings.
      auto n_choices = [](bool inst, bool walk, const SlotInstances& si,
                          const std::vector<std::vector<int>>& embs) {
        if (inst)
          return static_cast<std::size_t>(si.size());
        return walk ? static_cast<std::size_t>(si.n_embs()) : embs.size();
      };
      std::size_t const n_embs_a = n_choices(inst_a, walk_a, si_a, embs_a);
      std::size_t const n_embs_b = n_choices(inst_b, walk_b, si_b, embs_b);
      if constexpr (kSelectReactantsProfile) {
        sr_profile_.bimol_embs_a_sum += n_embs_a;
        sr_profile_.bimol_embs_b_sum += n_embs_b;
      }
      if (n_embs_a == 0 || n_embs_b == 0) {
        if constexpr (kSelectReactantsProfile)
          sr_profile_.bimol_embs_empty++;
        sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
        return match;
      }

      // Lay seed embedding `emb` down at `pat_seed`, then, for a
      // multi-molecule pattern, walk its bonds out of the seed to place the
      // rest of [pat_begin, pat_end).  False means this seed embedding does
      // not reach a whole match.
      auto apply_slot = [&](int pat_begin, int pat_seed, int pat_end, const PatternAdj& adj,
                            int mol, const std::vector<int>& emb, ReactionMatch& m) {
        m.mol_ids[pat_seed] = mol;
        int const flat_base = rule.reactant_pattern.flat_index(pat_seed, 0);
        int const nc =
            static_cast<int>(rule.reactant_pattern.molecules[pat_seed].components.size());
        for (int ci = 0; ci < nc && ci < static_cast<int>(emb.size()); ++ci)
          m.comp_ids[flat_base + ci] = pool.molecule(mol).comp_ids[emb[ci]];
        if (pat_end - pat_begin <= 1)
          return true;
        if constexpr (kSelectReactantsProfile)
          sr_profile_.bimol_resolve_calls++;
        return resolve_pattern_context(rule.reactant_pattern, adj, pat_begin, pat_end, pat_seed,
                                       mol, emb, m) &&
               slot_match_valid(rule, pat_begin, pat_end, m);
      };

      // A multi-molecule pure-context pattern is drawn over the seed
      // embeddings that reach a whole match — exactly the ones
      // count_multi_mol_fast counted into the weight this molecule was drawn
      // by.  Drawing over all of them and calling a dead end a null event
      // instead would run the rule slow by the fraction that dead-ends: an
      // `A(d,d)` bonded to a D and an E has two embeddings of `A(d!1)`, only
      // one of which reaches the D, so `A(d!1).D(d!1) + X()` fired at half
      // its rate.  A single-molecule pattern needs no filtering (every seed
      // embedding is already a whole match) and skips the work outright,
      // which also leaves its draw stream exactly as it was.
      auto extending_embs = [&](int pat_begin, int pat_seed, int pat_end, const PatternAdj& adj,
                                int mol, const std::vector<std::vector<int>>& embs) {
        std::vector<int> keep;
        keep.reserve(embs.size());
        ReactionMatch trial;
        for (int i = 0; i < static_cast<int>(embs.size()); ++i) {
          trial.mol_ids.assign(n_pat_mols, -1);
          trial.comp_ids.assign(n_flat, -1);
          if (apply_slot(pat_begin, pat_seed, pat_end, adj, mol, embs[i], trial))
            keep.push_back(i);
        }
        return keep;
      };

      // With one seed embedding there is nothing to choose between, so the
      // filter is skipped and a dead end stays a null event — c/S is 0 or 1
      // there and no rate is lost.  That keeps the cost off the common
      // multi-molecule rules (one bond, one endpoint) entirely.
      //
      // Both filters run before either draw, so a rule that loses a whole
      // side to dead ends still spends no uniform() on the other — the same
      // ordering the emptiness check above keeps.
      bool const filter_a = multi_a && !inst_a && !walk_a && embs_a.size() > 1;
      bool const filter_b = multi_b && !inst_b && !walk_b && embs_b.size() > 1;
      std::vector<int> ext_a, ext_b;
      if (filter_a) {
        ext_a = extending_embs(begin_a, seed_a, end_a, rs.pat_adj_a, mol_a, embs_a);
        if (ext_a.empty()) {
          if constexpr (kSelectReactantsProfile)
            sr_profile_.bimol_resolve_failures++;
          sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
          return match;
        }
      }
      if (filter_b) {
        ext_b = extending_embs(begin_b, seed_b, end_b, rs.pat_adj_b, mol_b, embs_b);
        if (ext_b.empty()) {
          if constexpr (kSelectReactantsProfile)
            sr_profile_.bimol_resolve_failures++;
          sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
          return match;
        }
      }

      auto draw = [&](std::size_t n) {
        auto i = static_cast<std::size_t>(uniform() * static_cast<double>(n));
        return (i >= n) ? (n - 1) : i;
      };
      std::size_t const pick_a = draw(filter_a ? ext_a.size() : n_embs_a);
      std::size_t const pick_b = draw(filter_b ? ext_b.size() : n_embs_b);
      int const ei_a = filter_a ? ext_a[pick_a] : static_cast<int>(pick_a);
      int const ei_b = filter_b ? ext_b[pick_b] : static_cast<int>(pick_b);

      match.mol_ids.resize(n_pat_mols, -1);
      match.comp_ids.resize(n_flat, -1);

      // Both sides were checked above, so these cannot fail; the branch is
      // kept so a future divergence between filter and apply surfaces as a
      // null event rather than a half-built match.
      bool placed_a = true;
      bool placed_b = true;
      if (inst_a || walk_a)
        apply_slot_embedding(pool, rule.reactant_pattern, begin_a, end_a, si_a,
                             inst_a ? si_a.first[ei_a] : ei_a, match);
      else
        placed_a = apply_slot(begin_a, seed_a, end_a, rs.pat_adj_a, mol_a, embs_a[ei_a], match);
      if (placed_a && (inst_b || walk_b))
        apply_slot_embedding(pool, rule.reactant_pattern, begin_b, end_b, si_b,
                             inst_b ? si_b.first[ei_b] : ei_b, match);
      else if (placed_a)
        placed_b = apply_slot(begin_b, seed_b, end_b, rs.pat_adj_b, mol_b, embs_b[ei_b], match);
      if (!placed_a || !placed_b) {
        match.mol_ids.clear(); // null event — context mismatch
        if constexpr (kSelectReactantsProfile)
          sr_profile_.bimol_resolve_failures++;
        sr_finish(SrProfile::kPathBimol, /*outcome=*/1);
        return match;
      }

      sr_finish(SrProfile::kPathBimol, /*outcome=*/2);
      return match;
    }

    // Unimolecular success fall-through (molecularity <= 1 branch above).
    {
      bool const is_multi_pat = rule.reactant_pattern.molecules.size() > 1;
      int const uni_path = is_multi_pat ? (rs.fm_a.enabled ? SrProfile::kPathUniMultiFm
                                                           : SrProfile::kPathUniMultiGen)
                                        : SrProfile::kPathUniSingle;
      sr_finish(uni_path, /*outcome=*/2);
    }
    return match;
  }

  // Check exclude/include reactant/product constraints.
  // Returns true if all constraints are satisfied (reaction should proceed).
  bool check_constraints(const Rule& rule, const ReactionMatch& match) const {
    if (rule.constraints.empty())
      return true;

    for (auto& c : rule.constraints) {
      if (c.is_product)
        continue; // handled separately below

      // Reactant constraint: find the molecule matched for reactant pattern c.pattern_idx
      if (c.pattern_idx >= static_cast<int>(rule.reactant_pattern_starts.size()))
        continue;
      int const seed_mol_idx = rule.reactant_pattern_starts[c.pattern_idx];
      if (seed_mol_idx >= static_cast<int>(match.mol_ids.size()))
        continue;
      int const mol_id = match.mol_ids[seed_mol_idx];
      if (mol_id < 0)
        continue;

      // The constraint is on the reactant SPECIES, as BNG2 tests it
      // (RxnRule::find_embeddings): the whole complex the reactant pattern
      // matched, not only its first molecule (issue #149), each constraint
      // pattern as one embedding in it, and the list's patterns OR'd.
      int const cx = pool.complex_of(mol_id);
      bool const matches = std::any_of(c.patterns.begin(), c.patterns.end(), [&](const Pattern& p) {
        return pattern_in_complex(pool, cx, p, model);
      });

      if (c.is_exclude && matches)
        return false; // excluded pattern matched → reject
      if (!c.is_exclude && !matches)
        return false; // include pattern not matched → reject
    }

    // Product constraints are on the product SPECIES, once the reaction has
    // happened (product_constraints_hold).
    bool const any_product = std::any_of(rule.constraints.begin(), rule.constraints.end(),
                                         [](const Rule::Constraint& c) { return c.is_product; });
    return !any_product || product_constraints_hold(rule, match);
  }

  // Whether `match`'s products meet the rule's exclude_products /
  // include_products constraints, tested as BNG2 tests them
  // (RxnRule::build_reaction): on the species each product pattern is part
  // of after the reaction -- its state changes made, its bonds broken and
  // made, its molecules added and deleted -- each constraint pattern as one
  // embedding in that species, and a list's patterns OR'd.  Testing the
  // reactant molecule before the event instead missed everything the rule
  // itself changes and everything bonded to the molecule.  The complexes the
  // match touches are copied into a PostGraph and the rule's operations
  // applied to the copy.  Not in fire_rule's order: the molecules it deletes
  // and the bonds it breaks are left out of the copy first, and the state
  // changes, new molecules and new bonds then applied in fire_rule's order.
  // That is the same graph because a deleted molecule or broken bond is gone
  // whenever it goes, and because a whole-complex delete (delete_connected)
  // names a reactant pattern the rule drops entirely, so no bond the rule
  // makes can join anything to that complex.  Only a rule with a product
  // constraint pays for this, and only on an event it has already drawn,
  // so rejecting here as a null event leaves its rate exact.
  bool product_constraints_hold(const Rule& rule, const ReactionMatch& match) const {
    auto const n_comp = static_cast<int>(match.comp_ids.size());
    auto matched_comp = [&](int flat) {
      return (flat >= 0 && flat < n_comp) ? match.comp_ids[flat] : -1;
    };

    // A pool molecule's place in the copy: its index there, kPostDeleted, or
    // -1 for a molecule the copy does not hold.
    ++post_epoch;
    if (post_stamp.size() < static_cast<size_t>(pool.molecule_count())) {
      post_stamp.resize(pool.molecule_count(), 0);
      post_index.resize(pool.molecule_count(), -1);
    }
    auto place_of = [&](int m) { return post_stamp[m] == post_epoch ? post_index[m] : -1; };
    auto set_place = [&](int m, int where) {
      post_stamp[m] = post_epoch;
      post_index[m] = where;
    };

    // What the rule removes: the molecules it deletes, and the bonds it breaks.
    auto& broken = post_broken;
    broken.clear();
    for (const auto& op : rule.operations) {
      if (op.type == OpType::DeleteMolecule) {
        int const pi = op.delete_pattern_mol_idx;
        if (pi < 0 || pi >= static_cast<int>(match.mol_ids.size()) || match.mol_ids[pi] < 0)
          continue;
        int const mid = match.mol_ids[pi];
        if (op.delete_connected) {
          for (int const m : pool.molecules_in_complex(pool.complex_of(mid)))
            set_place(m, kPostDeleted);
        } else {
          set_place(mid, kPostDeleted);
        }
      } else if (op.type == OpType::DeleteBond) {
        int const ca = matched_comp(op.comp_flat_a);
        int const cb = (ca >= 0) ? pool.component(ca).bond_partner : -1;
        if (cb >= 0)
          broken.emplace_back(std::min(ca, cb), std::max(ca, cb));
      }
    }

    // The surviving molecules of every complex the match touches, with their
    // states, then the bonds the rule keeps between them.
    PostGraph& post = post_graph;
    post.clear();
    auto& kept = post_kept;
    auto& copied_cx = post_cx; // the match names a handful of molecules
    kept.clear();
    copied_cx.clear();
    for (int const mid : match.mol_ids) {
      if (mid < 0)
        continue;
      int const cx = pool.complex_of(mid);
      if (std::find(copied_cx.begin(), copied_cx.end(), cx) != copied_cx.end())
        continue;
      copied_cx.push_back(cx);
      for (int const m : pool.molecules_in_complex(cx)) {
        if (place_of(m) == kPostDeleted)
          continue;
        const auto& mol = pool.molecule(m);
        int const pm = post.add_molecule(mol.type_index);
        set_place(m, pm);
        kept.push_back(m);
        const auto& post_comps = post.molecule(pm).comp_ids;
        for (size_t i = 0; i < mol.comp_ids.size() && i < post_comps.size(); ++i)
          post.set_state(post_comps[i], pool.component(mol.comp_ids[i]).state_index);
      }
    }
    // A pool component's counterpart in the copy, or -1 if its molecule is gone.
    auto comp_in_post = [&](int cid) {
      if (cid < 0)
        return -1;
      int const m = pool.mol_of_comp(cid);
      int const pm = place_of(m);
      if (pm < 0)
        return -1;
      const auto& comps = pool.molecule(m).comp_ids;
      const auto& post_comps = post.molecule(pm).comp_ids;
      for (size_t i = 0; i < comps.size() && i < post_comps.size(); ++i)
        if (comps[i] == cid)
          return post_comps[i];
      return -1;
    };
    for (int const m : kept) {
      for (int const cid : pool.molecule(m).comp_ids) {
        int const partner = pool.component(cid).bond_partner;
        if (partner < 0 || std::find(broken.begin(), broken.end(),
                                     std::make_pair(std::min(cid, partner),
                                                    std::max(cid, partner))) != broken.end())
          continue;
        int const here = comp_in_post(cid);
        int const there = comp_in_post(partner);
        if (here >= 0 && there >= 0)
          post.set_partner(here, there);
      }
    }

    // The rule's own changes.
    auto& added = post_added; // (product-pattern molecule, post molecule)
    added.clear();
    auto post_comp = [&](int flat, int product_mol, int product_comp) {
      int const cid = matched_comp(flat);
      if (cid >= 0)
        return comp_in_post(cid);
      auto it = std::find_if(added.begin(), added.end(),
                             [&](const std::pair<int, int>& a) { return a.first == product_mol; });
      if (it == added.end() || product_comp < 0)
        return -1;
      const auto& comps = post.molecule(it->second).comp_ids;
      return product_comp < static_cast<int>(comps.size()) ? comps[product_comp] : -1;
    };
    for (const auto& op : rule.operations) {
      switch (op.type) {
      case OpType::StateChange: {
        int const cid = post_comp(op.comp_flat, -1, -1);
        if (cid < 0)
          break;
        if (op.is_increment)
          post.increment_state(cid);
        else if (op.is_decrement)
          post.decrement_state(cid);
        else
          post.set_state(cid, op.new_state_index);
        break;
      }
      case OpType::AddBond: {
        int const ca = post_comp(op.comp_flat_a, op.product_mol_a, op.product_comp_a);
        int const cb = post_comp(op.comp_flat_b, op.product_mol_b, op.product_comp_b);
        // A bond on a component still bound in the copy would be a second
        // one, which fire_rule refuses (issue #171).  Let the event through
        // to that refusal, rather than judge the constraints on a graph
        // with the old bond overwritten.
        if (ca >= 0 && cb >= 0 && (post.bound(ca) || post.bound(cb)))
          return true;
        if (ca >= 0 && cb >= 0)
          post.add_bond(ca, cb);
        break;
      }
      case OpType::AddMolecule: {
        int const pm = post.add_molecule(op.add_spec.type_index);
        for (const auto& [ci, si] : op.add_spec.comp_states) {
          const auto& comps = post.molecule(pm).comp_ids;
          if (ci < static_cast<int>(comps.size()))
            post.set_state(comps[ci], si);
        }
        if (op.add_product_mol_idx >= 0)
          added.emplace_back(op.add_product_mol_idx, pm);
        break;
      }
      case OpType::DeleteBond:
      case OpType::DeleteMolecule:
        break; // left out of the copy above
      }
    }
    post.find_complexes();

    // Each constraint, on the complex its product pattern ends up in.
    for (const auto& c : rule.constraints) {
      if (!c.is_product)
        continue;
      int where = -1; // a post molecule of product pattern c.pattern_idx
      int const n_named = std::min(static_cast<int>(match.mol_ids.size()),
                                   static_cast<int>(rule.reactant_mol_to_product_mol.size()));
      for (int mi = 0; mi < n_named && where < 0; ++mi) {
        int const pmol = rule.reactant_mol_to_product_mol[mi];
        if (pmol < 0 || rule.product_pattern_of_mol(pmol) != c.pattern_idx)
          continue;
        if (match.mol_ids[mi] >= 0)
          where = place_of(match.mol_ids[mi]);
      }
      for (const auto& [pmol, post_mid] : added)
        if (where < 0 && rule.product_pattern_of_mol(pmol) == c.pattern_idx)
          where = post_mid;
      if (where < 0)
        continue;
      int const cx = post.complex_of(where);
      bool const matches = std::any_of(c.patterns.begin(), c.patterns.end(), [&](const Pattern& p) {
        return pattern_in_complex(post, cx, p, model);
      });
      if (c.is_exclude == matches)
        return false; // an excluded pattern is there, or no included one is
    }
    return true;
  }

  int sample_molecule_weighted(int type_index, const RuleState& rs, bool use_a) {
    if constexpr (kSelectReactantsProfile)
      sr_profile_.sampler_calls++;
    // A pure-context slot is PRICED per complex, so it must be DRAWN per
    // complex (issue #33).  Drawing per molecule while pricing per complex
    // leaves the same-complex rejection mis-weighted whenever complexes hold
    // unequal numbers of context matches, which is a systematic bias and not
    // a sampling detail — see PerCxTally and context_sampler.bngl.  Which
    // instance inside the complex is returned does not matter to the
    // reaction, only that it is the one the propensity priced.
    if (use_a ? rs.per_complex_a : rs.per_complex_b) {
      const PerCxTally& t = use_a ? rs.percx_a : rs.percx_b;
      if (t.list.empty())
        return -1;
      int const cx =
          t.list[std::min(static_cast<std::size_t>(uniform() * t.list.size()), t.list.size() - 1)];
      auto it = t.entries.find(cx);
      return (it != t.entries.end()) ? it->second.rep : -1;
    }
    auto& mols = pool.molecules_of_type(type_index);
    if (mols.empty()) {
      if constexpr (kSelectReactantsProfile)
        sr_profile_.sampler_empty_pool++;
      return -1;
    }

    // Use pre-computed totals from incremental bookkeeping (avoids O(N) scan)
    double const total = use_a ? rs.a_total : rs.b_total;
    if (total <= 0) {
      if constexpr (kSelectReactantsProfile)
        sr_profile_.sampler_empty_pool++;
      return -1;
    }

    // O(log N) Fenwick tree sampling for large populations
    bool const use_fenwick = use_a ? rs.use_fenwick_a : rs.use_fenwick_b;
    if (use_fenwick) {
      auto& ft = use_a ? rs.fenwick_a : rs.fenwick_b;
      double const r = uniform() * total;
      int const mid = ft.find(r);
      if constexpr (kFenwickInvariant) {
        // Verify mid's mol-id-ordered cumulative range contains r:
        //   prefix_before_mid <= r < prefix_through_mid
        // (Linear-scan in creation order would land on a different mid for
        // the same r — both are statistically valid; this checks Fenwick's
        // bit-descent answer matches its own prefix-sum semantics.)
        double prefix_through_mid = 0.0;
        int const last_m = std::min(mid, pool.molecule_count() - 1);
        for (int m = 0; m <= last_m; ++m) {
          if (!pool.molecule(m).active)
            continue;
          if (pool.molecule(m).type_index != type_index)
            continue;
          if (m < static_cast<int>(rs.mol_data.size()))
            prefix_through_mid += use_a ? rs.mol_data[m].count_a : rs.mol_data[m].count_b;
        }
        double const mid_weight =
            (mid >= 0 && mid < static_cast<int>(rs.mol_data.size()))
                ? (use_a ? rs.mol_data[mid].count_a : rs.mol_data[mid].count_b)
                : 0.0;
        double const prefix_before_mid = prefix_through_mid - mid_weight;
        if (prefix_before_mid > r || r >= prefix_through_mid) {
          fprintf(stderr,
                  "[fw INVARIANT FAIL] type=%d  use_a=%d  r=%.6f  total=%.6f"
                  "  mid=%d  prefix_before=%.6f  prefix_through=%.6f"
                  "  tree_sum=%.6f\n",
                  type_index, static_cast<int>(use_a), r, total, mid, prefix_before_mid,
                  prefix_through_mid, ft.sum());
          std::abort();
        }
      }
      // Validate: must be active and of correct type
      bool const valid_mid = (mid >= 0 && mid < pool.molecule_count());
      bool const active = valid_mid && pool.molecule(mid).active;
      bool const type_ok = active && pool.molecule(mid).type_index == type_index;
      if (type_ok) {
        if constexpr (kSelectReactantsProfile)
          sr_profile_.sampler_fenwick_uses++;
        return mid;
      }
      if constexpr (kSelectReactantsProfile) {
        sr_profile_.sampler_fenwick_drifts++;
        if (!valid_mid) {
          sr_profile_.sampler_drift_invalid_mid++;
          double const tree_sum = ft.sum();
          if (r >= tree_sum) {
            sr_profile_.sampler_drift_target_eq_sum++;
            sr_profile_.sampler_drift_excess_sum += (r - tree_sum);
            sr_profile_.sampler_drift_total_sum += total;
          } else {
            sr_profile_.sampler_drift_target_lt_sum++;
          }
        } else if (!active)
          sr_profile_.sampler_drift_inactive_mol++;
        else
          sr_profile_.sampler_drift_type_mismatch++;
      }
      // Fenwick tree drift — fall through to linear scan
    }

    if constexpr (kSelectReactantsProfile)
      sr_profile_.sampler_linear_calls++;

    // O(N) linear scan fallback
    double const r = uniform() * total;
    double cum = 0;
    for (int const mid : mols) {
      if (!pool.molecule(mid).active)
        continue;
      if (mid < static_cast<int>(rs.mol_data.size())) {
        cum += use_a ? rs.mol_data[mid].count_a : rs.mol_data[mid].count_b;
        if (r < cum)
          return mid;
      }
    }
    return mols.back(); // rounding fallback
  }

  // Sample a molecule weighted by per-molecule local propensity (for local-rate
  // rules).  `use_b` selects the FunctionProduct B-side weights
  // (local_propensity_b / local_propensity_b_total) instead of the A-side.
  int sample_molecule_by_local_propensity(int type_index, const RuleState& rs, bool use_b = false) {
    if constexpr (kSelectReactantsProfile)
      sr_profile_.sampler_local_prop_calls++;
    // Pure-context slot: the propensity is Σ over complexes of the
    // representative's rate, so draw a complex with that same weight and fire
    // that representative (issue #33).
    if (use_b ? rs.per_complex_b : rs.per_complex_a) {
      const PerCxTally& t = use_b ? rs.percx_b : rs.percx_a;
      if (t.list.empty() || t.rate_sum <= 0)
        return -1;
      double const r = uniform() * t.rate_sum;
      double cum = 0;
      for (int const cx : t.list) {
        auto it = t.entries.find(cx);
        if (it == t.entries.end())
          continue;
        cum += it->second.rep_rate;
        if (r < cum)
          return it->second.rep;
      }
      auto last = t.entries.find(t.list.back());
      return (last != t.entries.end()) ? last->second.rep : -1;
    }
    auto& mols = pool.molecules_of_type(type_index);
    if (mols.empty())
      return -1;

    double const total = use_b ? rs.local_propensity_b_total : rs.local_propensity_total;
    if (total <= 0)
      return -1;

    double const r = uniform() * total;
    double cum = 0;
    for (int const mid : mols) {
      if (!pool.molecule(mid).active)
        continue;
      if (mid < static_cast<int>(rs.mol_aux.size())) {
        cum += use_b ? rs.mol_aux[mid].local_propensity_b : rs.mol_aux[mid].local_propensity;
        if (r < cum)
          return mid;
      }
    }
    return mols.back(); // rounding fallback
  }

  // Resolve non-seed molecules in a reactant pattern via BFS through bonds.
  // Given a seed molecule already placed at seed_pat_idx, follows pattern
  // bonds within [pat_start, pat_end) to discover the other molecules.
  // Fills match.mol_ids and match.comp_ids for the resolved molecules.
  // Returns false if the BFS fails (molecule not found or type mismatch).
  bool resolve_pattern_context(const Pattern& pat, const PatternAdj& pa, int pat_start, int pat_end,
                               int seed_pat_idx, int seed_mol_id,
                               const std::vector<int>& seed_comp_map, ReactionMatch& match) const {

    int const n_pat_mols = static_cast<int>(pat.molecules.size());

    // Bond adjacency restricted to [pat_start, pat_end) is pre-computed in
    // pa (rs.pat_adj_a/_b), built at init via build_pattern_adjacency with
    // the same range.  Reuse it instead of rebuilding per call.
    auto& adj = pa.adj;

    // BFS from seed
    std::vector<int> mol_assignments(n_pat_mols, -1);
    std::vector<std::vector<int>> comp_maps(n_pat_mols);
    mol_assignments[seed_pat_idx] = seed_mol_id;
    comp_maps[seed_pat_idx] = seed_comp_map;

    std::queue<int> bfs_queue;
    bfs_queue.push(seed_pat_idx);

    while (!bfs_queue.empty()) {
      int const cur_pat = bfs_queue.front();
      bfs_queue.pop();
      int const cur_actual = mol_assignments[cur_pat];
      auto& cur_comp_map = comp_maps[cur_pat];

      for (auto& ae : adj[cur_pat]) {
        int const other_pat = ae.other_mol;
        if (mol_assignments[other_pat] >= 0)
          continue; // already resolved

        if (ae.my_local >= static_cast<int>(cur_comp_map.size()))
          return false;
        int const my_actual_local = cur_comp_map[ae.my_local];
        int const my_actual_comp_id = pool.molecule(cur_actual).comp_ids[my_actual_local];
        int const partner_comp_id = pool.component(my_actual_comp_id).bond_partner;
        if (partner_comp_id < 0)
          return false;

        int const partner_mol_id = pool.mol_of_comp(partner_comp_id);
        auto& other_pm = pat.molecules[other_pat];
        if (pool.molecule(partner_mol_id).type_index != other_pm.type_index)
          return false;

        // Find compatible embedding
        std::vector<std::vector<int>> other_embs;
        count_embeddings_single(pool, partner_mol_id, other_pm, model, &other_embs);

        int partner_local = -1;
        for (int ci = 0; ci < static_cast<int>(pool.molecule(partner_mol_id).comp_ids.size());
             ++ci) {
          if (pool.molecule(partner_mol_id).comp_ids[ci] == partner_comp_id) {
            partner_local = ci;
            break;
          }
        }

        bool found = false;
        for (auto& emb : other_embs) {
          if (ae.other_local < static_cast<int>(emb.size()) &&
              emb[ae.other_local] == partner_local) {
            mol_assignments[other_pat] = partner_mol_id;
            comp_maps[other_pat] = emb;
            bfs_queue.push(other_pat);
            found = true;
            break;
          }
        }
        if (!found)
          return false;
      }
    }

    // Verify all molecules in range are resolved
    for (int mi = pat_start; mi < pat_end; ++mi) {
      if (mol_assignments[mi] < 0)
        return false;
    }

    // Fill match
    int base = 0;
    for (int mi = 0; mi < n_pat_mols; ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (mi >= pat_start && mi < pat_end && mi != seed_pat_idx) {
        match.mol_ids[mi] = mol_assignments[mi];
        auto& cmap = comp_maps[mi];
        for (int ci = 0; ci < nc && ci < static_cast<int>(cmap.size()); ++ci)
          match.comp_ids[base + ci] = pool.molecule(mol_assignments[mi]).comp_ids[cmap[ci]];
      }
      base += nc;
    }
    return true;
  }

  // P6 fast path — constructs a ReactionMatch directly from a FastMatchSlot
  // descriptor for the 2-mol-1-bond-fully-constrained template, without
  // enumerating all seed pattern embeddings or running the generic BFS.
  //
  // Trajectory invariant (see kFastSelectInvariant): this path must consume
  // exactly the same uniform() draws as select_multi_mol_unimolecular would on
  // the same seed_mol_id, so the RNG stream stays bit-exact.  The generic
  // path's draws all come from a single Fisher-Yates shuffle over seed_embs
  // with `n_se - 1` uniform() calls (see select_multi_mol_unimolecular,
  // line ~3708 in pre-P6 HEAD).  We reproduce that here: enumerate valid
  // seed bond-endpoint candidates in the same order count_embeddings_single
  // would, Fisher-Yates them with identical draws, then pick the first whose
  // partner satisfies the partner-side constraints — exactly the generic
  // "shuffle + first-extending-seed-emb" behavior.
  ReactionMatch select_2mol_1bond_fc_match(const Rule& rule, const RuleState& rs, int seed_mol_id) {
    const auto& pat = rule.reactant_pattern;
    const auto& fm = rs.fm_a;
    ReactionMatch match;

    const auto& seed = pool.molecule(seed_mol_id);
    if (!seed.active)
      return match;
    if (seed.type_index != fm.seed_type)
      return match;
    int const n_seed = static_cast<int>(seed.comp_ids.size());

    // Mol-level non-endpoint checks on seed (only populated on non-symmetric
    // K>1 sides).  If any fails, count_embeddings_single would return 0 and
    // the generic would bail with zero draws — match accordingly.
    for (const auto& chk : fm.seed_non_bond_checks) {
      if (chk.local_idx >= n_seed)
        return match;
      const auto& c = pool.component(seed.comp_ids[chk.local_idx]);
      if (chk.state_req >= 0 && c.state_index != chk.state_req)
        return match;
      if (chk.bond_req == 1 && c.bond_partner >= 0)
        return match;
      if (chk.bond_req == 2 && c.bond_partner < 0)
        return match;
    }

    // Enumerate valid seed bond-endpoint locals in the same order
    // count_embeddings_single does (ci ascending).  Each surviving entry
    // corresponds 1:1 with an entry in seed_embs.
    std::vector<int> seed_locals;
    seed_locals.reserve(fm.seed_bond_candidates.size());
    for (int const c : fm.seed_bond_candidates) {
      if (c >= n_seed)
        continue;
      const auto& sc = pool.component(seed.comp_ids[c]);
      if (fm.seed_bond_state_req >= 0 && sc.state_index != fm.seed_bond_state_req)
        continue;
      if (fm.seed_bond_bond_req == 1 && sc.bond_partner >= 0)
        continue;
      if (fm.seed_bond_bond_req == 2 && sc.bond_partner < 0)
        continue;
      // Bond tracing requires a partner regardless of pat bond_req.  The
      // generic BFS fails such a seed with a null event; we filter it
      // before the shuffle so the RNG-draw count matches seed_embs.size()
      // from count_embeddings_single (which for Bound/BoundTo templates
      // only emits embs where the endpoint has a partner).
      if (sc.bond_partner < 0)
        continue;
      seed_locals.push_back(c);
    }
    if (seed_locals.empty())
      return match;

    // Fisher-Yates shuffle — matches select_multi_mol_unimolecular's loop:
    //   for (int i = n_se - 1; i > 0; --i) {
    //     int j = (int)(uniform() * (i + 1));
    //     if (j > i) j = i;
    //     std::swap(seed_embs[i], seed_embs[j]);
    //   }
    int const n_se = static_cast<int>(seed_locals.size());
    for (int i = n_se - 1; i > 0; --i) {
      int j = static_cast<int>(uniform() * (i + 1));
      j = std::min(j, i);
      std::swap(seed_locals[i], seed_locals[j]);
    }

    // Walk shuffled candidates; take the first whose partner satisfies the
    // full partner-side template.  In the generic code, this mirrors BFS
    // extension on a single-bond pattern: find the partner mol, check type,
    // check partner_local lies in partner_bond_candidates, check dynamic
    // state/bond constraints on both endpoint and non-endpoint pat comps.
    int chosen_seed_local = -1;
    int partner_mol_id = -1;
    int partner_local = -1;
    for (int const seed_ci : seed_locals) {
      int const seed_cid = seed.comp_ids[seed_ci];
      int const partner_cid = pool.component(seed_cid).bond_partner;
      if (partner_cid < 0)
        continue;

      int const pmol = pool.mol_of_comp(partner_cid);
      if (pmol == seed_mol_id)
        continue; // distinctness from seed
      const auto& pm = pool.molecule(pmol);
      if (!pm.active)
        continue;
      if (pm.type_index != fm.partner_type)
        continue;

      int const n_partner = static_cast<int>(pm.comp_ids.size());
      int plocal = -1;
      for (int k = 0; k < n_partner; ++k) {
        if (pm.comp_ids[k] == partner_cid) {
          plocal = k;
          break;
        }
      }
      if (plocal < 0)
        continue;

      bool plocal_ok = false;
      for (int const x : fm.partner_bond_candidates)
        if (x == plocal) {
          plocal_ok = true;
          break;
        }
      if (!plocal_ok)
        continue;

      if (fm.partner_bond_state_req >= 0 &&
          pool.component(partner_cid).state_index != fm.partner_bond_state_req)
        continue;

      bool ok = true;
      for (const auto& chk : fm.partner_non_bond_checks) {
        if (chk.local_idx >= n_partner) {
          ok = false;
          break;
        }
        if (chk.local_idx == plocal)
          continue;
        const auto& pc = pool.component(pm.comp_ids[chk.local_idx]);
        if (chk.state_req >= 0 && pc.state_index != chk.state_req) {
          ok = false;
          break;
        }
        if (chk.bond_req == 1 && pc.bond_partner >= 0) {
          ok = false;
          break;
        }
        if (chk.bond_req == 2 && pc.bond_partner < 0) {
          ok = false;
          break;
        }
      }
      if (!ok)
        continue;

      chosen_seed_local = seed_ci;
      partner_mol_id = pmol;
      partner_local = plocal;
      break;
    }

    if (chosen_seed_local < 0)
      return match; // null event (matches generic)

    // Build ReactionMatch with the same shape as select_multi_mol_unimolecular
    // (mol_ids sized to n_pat_mols, comp_ids sized to flat count).
    int const n_pat_mols = static_cast<int>(pat.molecules.size());
    match.mol_ids.assign(n_pat_mols, -1);
    match.mol_ids[fm.seed_pat_idx] = seed_mol_id;
    match.mol_ids[fm.partner_pat_idx] = partner_mol_id;

    int const n_flat = pat.flat_comp_count();
    match.comp_ids.assign(n_flat, -1);

    auto fill_side = [&](int pat_mi, int bond_pi, int chosen_local,
                         const std::vector<int>& ci_locals, const MoleculeInstance& mol) {
      int base = 0;
      for (int mi = 0; mi < pat_mi; ++mi)
        base += static_cast<int>(pat.molecules[mi].components.size());
      int const K = static_cast<int>(pat.molecules[pat_mi].components.size());
      int const n_mol = static_cast<int>(mol.comp_ids.size());
      for (int ci = 0; ci < K; ++ci) {
        int const local = (ci == bond_pi)
                              ? chosen_local
                              : (ci < static_cast<int>(ci_locals.size()) ? ci_locals[ci] : -1);
        if (local >= 0 && local < n_mol)
          match.comp_ids[base + ci] = mol.comp_ids[local];
      }
    };
    fill_side(fm.seed_pat_idx, fm.seed_bond_pi, chosen_seed_local, fm.seed_pat_ci_locals, seed);
    fill_side(fm.partner_pat_idx, fm.partner_bond_pi, partner_local, fm.partner_pat_ci_locals,
              pool.molecule(partner_mol_id));

    return match;
  }

  // Resolve a full multi-molecule match for a unimolecular rule.
  // Given the seed molecule (seed_mol_id at pattern position rs.seed_pat_a),
  // draw one of the reaction instances count_multi_mol_fast counted for it.
  // A pure-context pattern has no instances to tell apart: one the BFS below
  // could miss a match of is drawn over its complete embeddings (ctx_walk_a,
  // issues #216 and #236), and any other keeps that BFS, the same logic as
  // count_multi_molecule_embeddings.
  ReactionMatch select_multi_mol_unimolecular(const Rule& rule, const RuleState& rs,
                                              int seed_mol_id) {
    auto& pat = rule.reactant_pattern;
    int n_pat_mols = static_cast<int>(pat.molecules.size());
    ReactionMatch match;
    int const seed_a = rs.seed_pat_a;

    if (!rs.center_a.empty()) {
      int const begin = slot_begin(rule, 0);
      int const end = slot_end(rule, 0);
      SlotInstances& si = slot_instances_a_;
      collect_slot_instances(si, pool, seed_mol_id, pat, model, begin, end, seed_a, rs.pat_adj_a,
                             rs.center_a);
      if (si.size() == 0)
        return match;
      int pick = -1; // a complete embedding
      if (si.seed_draw_is_uniform()) {
        // Draw the way this sampler always has: shuffle the seed embeddings
        // and take the first that reaches a whole match.  That is uniform
        // over the instances here (see seed_draw_is_uniform), and a rule
        // issue #88 does not change keeps its exact draw stream — which the
        // 2-mol-1-bond fast select mirrors draw for draw
        // (kFastSelectInvariant).
        int const n_se = si.n_seed_embs;
        std::vector<int> order(n_se);
        for (int i = 0; i < n_se; ++i)
          order[i] = i;
        for (int i = n_se - 1; i > 0; --i) {
          int j = static_cast<int>(uniform() * (i + 1));
          j = std::min(j, i);
          std::swap(order[i], order[j]);
        }
        std::vector<int> whole_match_of(n_se, -1);
        for (int e = 0; e < static_cast<int>(si.seed_emb.size()); ++e)
          whole_match_of[si.seed_emb[e]] = e;
        for (int const se : order) {
          if (whole_match_of[se] >= 0) {
            pick = whole_match_of[se];
            break;
          }
        }
      } else if (si.size() == 1) {
        // One instance, reached several ways: nothing to draw.  (The old
        // sampler drew nothing here either when the seed offered a single
        // embedding — a partner with symmetric free components, say.)
        pick = si.first[0];
      } else {
        // Otherwise only a draw over the instances themselves is uniform.
        int i = static_cast<int>(uniform() * si.size());
        i = std::min(i, si.size() - 1);
        pick = si.first[i];
      }
      match.mol_ids.assign(n_pat_mols, -1);
      match.comp_ids.assign(pat.flat_comp_count(), -1);
      apply_slot_embedding(pool, pat, begin, end, si, pick, match);
      return match;
    }

    // A pure-context pattern its own bonds do not join, or join through a
    // choice of sites (issue #236), is drawn the way
    // count_ctx_walk counted it, over its complete embeddings at the seed
    // (issue #216).  The BFS below commits to the first seed embedding whose
    // bonds extend and only then places the `.`-joined pieces, so where that
    // choice decides whether they can be placed at all —
    // `A(b!1).B(a!1).B(x~p)` on an A bonded to a B(x~u) and a B(x~p) — it
    // dead-ended on a share of the draws the count had priced.  The rule
    // changes nothing the pattern matched, so the first embedding fires the
    // same reaction as any other and the walk stops there.
    if (rs.ctx_walk_a) {
      int const begin = slot_begin(rule, 0);
      int const end = slot_end(rule, 0);
      SlotInstances& si = slot_instances_a_;
      collect_slot_instances(si, pool, seed_mol_id, pat, model, begin, end, seed_a, rs.pat_adj_a,
                             rs.center_a,
                             /*first_only=*/true);
      if (si.n_embs() == 0)
        return match;
      match.mol_ids.assign(n_pat_mols, -1);
      match.comp_ids.assign(pat.flat_comp_count(), -1);
      apply_slot_embedding(pool, pat, begin, end, si, 0, match);
      return match;
    }

    // Bond adjacency for the (entire-pattern) reactant A is pre-computed in
    // rs.pat_adj_a, built at init via build_pattern_adjacency over the full
    // unimolecular pattern range.  Reuse it instead of rebuilding per call.
    auto& adj = rs.pat_adj_a.adj;

    // Get embeddings of seed pattern molecule into seed_mol_id
    std::vector<std::vector<int>> seed_embs;
    count_embeddings_single(pool, seed_mol_id, pat.molecules[seed_a], model, &seed_embs);
    if (seed_embs.empty())
      return match;

    // Shuffle seed embeddings to avoid bias, then try each until one extends
    // to a complete multi-molecule match.  A seed embedding may fail to extend
    // when the bond partner doesn't satisfy downstream pattern constraints
    // (e.g., R(r!1).L(l!1,l) where the specific r leads to a fully-bound L).
    // Without retrying, this produces spurious null events that systematically
    // reduce the effective unbinding rate.
    {
      int const n_se = static_cast<int>(seed_embs.size());
      // Fisher-Yates shuffle
      for (int i = n_se - 1; i > 0; --i) {
        int j = static_cast<int>(uniform() * (i + 1));
        j = std::min(j, i);
        std::swap(seed_embs[i], seed_embs[j]);
      }
    }

    std::vector<int> mol_assignments(n_pat_mols, -1);
    std::vector<std::vector<int>> comp_maps(n_pat_mols);
    bool found_valid_seed = false;

    for (auto& seed_comp_map : seed_embs) {
      // BFS from seed to resolve all pattern molecules
      std::fill(mol_assignments.begin(), mol_assignments.end(), -1);
      for (auto& cm : comp_maps)
        cm.clear();
      mol_assignments[seed_a] = seed_mol_id;
      comp_maps[seed_a] = seed_comp_map;

      std::queue<int> bfs_queue;
      bfs_queue.push(seed_a);
      bool valid = true;

      while (!bfs_queue.empty() && valid) {
        int const cur_pat = bfs_queue.front();
        bfs_queue.pop();
        int const cur_actual = mol_assignments[cur_pat];
        auto& cur_comp_map = comp_maps[cur_pat];

        for (auto& ae : adj[cur_pat]) {
          int const other_pat = ae.other_mol;
          if (ae.my_local >= static_cast<int>(cur_comp_map.size())) {
            valid = false;
            break;
          }
          int const my_actual_local = cur_comp_map[ae.my_local];
          int const my_actual_comp_id = pool.molecule(cur_actual).comp_ids[my_actual_local];
          int const partner_comp_id = pool.component(my_actual_comp_id).bond_partner;
          if (partner_comp_id < 0) {
            valid = false;
            break;
          }

          int const partner_mol_id = pool.mol_of_comp(partner_comp_id);

          if (mol_assignments[other_pat] >= 0) {
            if (mol_assignments[other_pat] != partner_mol_id) {
              valid = false;
              break;
            }
            auto& other_comp_map = comp_maps[other_pat];
            if (ae.other_local >= static_cast<int>(other_comp_map.size())) {
              valid = false;
              break;
            }
            int const expected_local = other_comp_map[ae.other_local];
            int const expected_comp_id = pool.molecule(partner_mol_id).comp_ids[expected_local];
            if (expected_comp_id != partner_comp_id) {
              valid = false;
              break;
            }
            continue;
          }

          auto& other_pm = pat.molecules[other_pat];
          if (pool.molecule(partner_mol_id).type_index != other_pm.type_index) {
            valid = false;
            break;
          }

          std::vector<std::vector<int>> other_embs;
          count_embeddings_single(pool, partner_mol_id, other_pm, model, &other_embs);

          int partner_local = -1;
          for (int ci = 0; ci < static_cast<int>(pool.molecule(partner_mol_id).comp_ids.size());
               ++ci) {
            if (pool.molecule(partner_mol_id).comp_ids[ci] == partner_comp_id) {
              partner_local = ci;
              break;
            }
          }

          bool found = false;
          for (auto& emb : other_embs) {
            if (ae.other_local < static_cast<int>(emb.size()) &&
                emb[ae.other_local] == partner_local) {
              mol_assignments[other_pat] = partner_mol_id;
              comp_maps[other_pat] = emb;
              bfs_queue.push(other_pat);
              found = true;
              break;
            }
          }
          if (!found) {
            valid = false;
            break;
          }
        }
      }

      if (!valid)
        continue; // try next seed embedding

      found_valid_seed = true;
      break;
    }

    if (!found_valid_seed)
      return match;

    // Handle unassigned (disjoint) pattern molecules not reachable via bonds.
    // No rule reaches here with one since issue #216: a disjoint pattern with
    // a reaction center is drawn over its instances above, and a disjoint
    // pure-context one over its complete embeddings (ctx_walk_a).
    {
      std::vector<int> unassigned;
      for (int mi = 0; mi < n_pat_mols; ++mi) {
        if (mol_assignments[mi] < 0)
          unassigned.push_back(mi);
      }

      if (!unassigned.empty()) {
        int const cx = pool.complex_of(seed_mol_id);
        auto cx_members = pool.molecules_in_complex(cx);

        // Reservoir sampling (k=1) instead of materializing every valid
        // complete assignment and picking one at the end.  Maintains a
        // single chosen snapshot; on the n-th valid assignment, replace
        // chosen with probability 1/n.  Equivalent to the prior uniform
        // pick over the full enumeration, without the O(N) memory and
        // per-assignment vector copies.
        //
        // The std::function-wrapped recursion is rewritten as a
        // self-passing auto lambda so the compiler can inline through the
        // recursive call (same pattern as #14's count_embeddings_single
        // rewrite — std::function went via vtable + heap alloc per call).
        int n_valid = 0;
        std::vector<int> chosen_mols;
        std::vector<std::vector<int>> chosen_cmaps;

        auto assign_unassigned = [&](auto& self, int ui) -> void {
          if (ui == static_cast<int>(unassigned.size())) {
            if (all_distinct_molecules(mol_assignments, 0, n_pat_mols) &&
                check_pattern_bonds(pool, pat, mol_assignments, comp_maps)) {
              ++n_valid;
              if (n_valid == 1 || uniform() * n_valid < 1.0) {
                chosen_mols = mol_assignments;
                chosen_cmaps = comp_maps;
              }
            }
            return;
          }
          int const pat_mi = unassigned[ui];
          auto& target_pm = pat.molecules[pat_mi];
          for (int const cand : cx_members) {
            if (!pool.molecule(cand).active)
              continue;
            if (pool.molecule(cand).type_index != target_pm.type_index)
              continue;
            bool already_used = false;
            for (int mi2 = 0; mi2 < n_pat_mols; ++mi2) {
              if (mi2 != pat_mi && mol_assignments[mi2] == cand) {
                already_used = true;
                break;
              }
            }
            if (already_used)
              continue;

            std::vector<std::vector<int>> cand_embs;
            count_embeddings_single(pool, cand, target_pm, model, &cand_embs);
            for (auto& emb : cand_embs) {
              mol_assignments[pat_mi] = cand;
              comp_maps[pat_mi] = emb;
              self(self, ui + 1);
            }
            mol_assignments[pat_mi] = -1;
            comp_maps[pat_mi].clear();
          }
        };
        assign_unassigned(assign_unassigned, 0);

        if (n_valid == 0)
          return match;

        mol_assignments = std::move(chosen_mols);
        comp_maps = std::move(chosen_cmaps);
      } else {
        // All assigned via BFS — check distinctness
        if (!all_distinct_molecules(mol_assignments, 0, n_pat_mols))
          return match;
      }
    }

    // Build the match
    match.mol_ids = mol_assignments;
    int const n_flat = pat.flat_comp_count();
    match.comp_ids.resize(n_flat, -1);
    int base = 0;
    for (int mi = 0; mi < n_pat_mols; ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      int const actual_mid = mol_assignments[mi];
      if (actual_mid >= 0) {
        auto& cmap = comp_maps[mi];
        for (int ci = 0; ci < nc && ci < static_cast<int>(cmap.size()); ++ci) {
          match.comp_ids[base + ci] = pool.molecule(actual_mid).comp_ids[cmap[ci]];
        }
      }
      base += nc;
    }

    return match;
  }

  // --- Graph rewriting ---

  // Whether the reactant complexes of `match`, once all of the rule's
  // operations apply, form its product patterns the way BNG2 requires
  // (SpeciesGraph::splitConnectedComponents, then the product count and
  // isConnected checks in RxnRule::apply_rule), worked out without touching
  // the pool.  Their molecules less the ones the rule deletes, joined by
  // their bonds less the ones it breaks plus the ones it makes, and each
  // molecule it adds, fall into connected pieces, and each molecule the rule
  // names carries the product pattern its map sends it to.  A piece holding
  // two product patterns breaks a `+`; a product pattern in two pieces
  // breaks a `.`; a piece holding none is a species the rule does not write,
  // which only DeleteMolecules allows (issue #104).
  bool products_split_as_written(const Rule& rule, const ReactionMatch& match) const {
    std::unordered_set<int> deleted;
    bool counts_extra_pieces = false;
    for (const auto& op : rule.operations) {
      if (op.type != OpType::DeleteMolecule)
        continue;
      counts_extra_pieces = counts_extra_pieces || op.delete_requires_product_count;
      int const pi = op.delete_pattern_mol_idx;
      if (pi < 0 || pi >= static_cast<int>(match.mol_ids.size()) || match.mol_ids[pi] < 0)
        continue;
      int const mid = match.mol_ids[pi];
      if (op.delete_connected) {
        for (int const m : pool.molecules_in_complex(pool.complex_of(mid)))
          deleted.insert(m);
      } else {
        deleted.insert(mid);
      }
    }

    // Nodes: the surviving molecules of every complex the match touches, then
    // one per added molecule.
    std::unordered_map<int, int> node_of;
    std::vector<int> mols;
    std::unordered_set<int> seen_cx;
    for (int const mid : match.mol_ids) {
      if (mid < 0 || !seen_cx.insert(pool.complex_of(mid)).second)
        continue;
      for (int const m : pool.molecules_in_complex(pool.complex_of(mid))) {
        if (!pool.molecule(m).active || deleted.count(m) != 0)
          continue;
        node_of[m] = static_cast<int>(mols.size());
        mols.push_back(m);
      }
    }
    int n_nodes = static_cast<int>(mols.size());
    std::vector<int> added_node(rule.product_pattern.molecules.size(), -1);
    for (const auto& op : rule.operations)
      if (op.type == OpType::AddMolecule && op.add_product_mol_idx >= 0 &&
          op.add_product_mol_idx < static_cast<int>(added_node.size()))
        added_node[op.add_product_mol_idx] = n_nodes++;

    std::vector<int> parent(n_nodes);
    for (int i = 0; i < n_nodes; ++i)
      parent[i] = i;
    auto find = [&](int x) {
      while (parent[x] != x)
        x = parent[x] = parent[parent[x]];
      return x;
    };
    auto unite = [&](int a, int b) {
      if (a >= 0 && b >= 0)
        parent[find(a)] = find(b);
    };
    auto node_of_comp = [&](int flat, int product_mol) {
      if (flat >= 0 && flat < static_cast<int>(match.comp_ids.size()) &&
          match.comp_ids[flat] >= 0) {
        auto it = node_of.find(pool.mol_of_comp(match.comp_ids[flat]));
        return it == node_of.end() ? -1 : it->second;
      }
      if (product_mol >= 0 && product_mol < static_cast<int>(added_node.size()))
        return added_node[product_mol];
      return -1;
    };

    std::set<std::pair<int, int>> broken;
    for (const auto& op : rule.operations) {
      if (op.type != OpType::DeleteBond || op.comp_flat_a < 0 ||
          op.comp_flat_a >= static_cast<int>(match.comp_ids.size()))
        continue;
      int const ca = match.comp_ids[op.comp_flat_a];
      int const cb = (ca >= 0) ? pool.component(ca).bond_partner : -1;
      if (cb >= 0)
        broken.insert({std::min(ca, cb), std::max(ca, cb)});
    }
    for (int i = 0; i < static_cast<int>(mols.size()); ++i) {
      for (int const cid : pool.molecule(mols[i]).comp_ids) {
        int const p = pool.component(cid).bond_partner;
        if (p < 0 || broken.count({std::min(cid, p), std::max(cid, p)}) != 0)
          continue;
        auto it = node_of.find(pool.mol_of_comp(p));
        if (it != node_of.end())
          unite(i, it->second);
      }
    }
    for (const auto& op : rule.operations)
      if (op.type == OpType::AddBond)
        unite(node_of_comp(op.comp_flat_a, op.product_mol_a),
              node_of_comp(op.comp_flat_b, op.product_mol_b));

    // The product pattern of each node the rule names.
    std::vector<int> pattern_of(n_nodes, -1);
    int const n_named = std::min(static_cast<int>(match.mol_ids.size()),
                                 static_cast<int>(rule.reactant_mol_to_product_mol.size()));
    for (int mi = 0; mi < n_named; ++mi) {
      int const p = rule.product_pattern_of_mol(rule.reactant_mol_to_product_mol[mi]);
      auto it = node_of.find(match.mol_ids[mi]);
      if (p >= 0 && it != node_of.end())
        pattern_of[it->second] = p;
    }
    for (int pm = 0; pm < static_cast<int>(added_node.size()); ++pm)
      if (added_node[pm] >= 0)
        pattern_of[added_node[pm]] = rule.product_pattern_of_mol(pm);

    std::vector<int> piece_pattern(n_nodes, -1); // by piece root
    std::vector<int> pattern_piece(rule.n_product_patterns, -1);
    for (int i = 0; i < n_nodes; ++i) {
      int const p = pattern_of[i];
      if (p < 0 || p >= rule.n_product_patterns)
        continue;
      int const root = find(i);
      if (piece_pattern[root] < 0)
        piece_pattern[root] = p;
      else if (piece_pattern[root] != p)
        return false; // a `+` holds together
      if (pattern_piece[p] < 0)
        pattern_piece[p] = root;
      else if (pattern_piece[p] != root)
        return false; // a `.` comes apart
    }
    if (counts_extra_pieces)
      for (int i = 0; i < n_nodes; ++i)
        if (find(i) == i && piece_pattern[i] < 0)
          return false; // a species the rule does not write
    return true;
  }

  // Whether every bond `match` would delete between molecules the rule maps
  // into different product patterns (RuleOp::separates_products) leaves them
  // in different complexes, once all of the rule's operations apply: every
  // bond it breaks, every bond it makes, every molecule it deletes.  BNG2
  // rejects a reaction that leaves such molecules connected
  // (SpeciesGraph::splitConnectedComponents), whatever the rule's
  // molecularity (issue #102).  A rule's reactant patterns sit in different
  // complexes and a bond the rule makes joins molecules of one
  // product pattern, so two molecules mapped apart can only stay connected
  // through the complex the deleted bond was in.  Checking each such bond is
  // enough for a reactant pattern its own bonds hold together and its
  // deleted bonds cut into two pieces; the loader sends every other shape
  // to products_split_as_written too (Rule::checks_product_split).
  bool products_stay_apart(const Rule& rule, const ReactionMatch& match, int rule_idx) const {
    auto const n_flat = static_cast<int>(match.comp_ids.size());
    auto comp_at = [&](int flat) {
      return (flat >= 0 && flat < n_flat) ? match.comp_ids[flat] : -1;
    };

    bool any = false;
    bool makes = false;
    for (const auto& op : rule.operations) {
      any = any || (op.type == OpType::DeleteBond && op.separates_products);
      makes = makes || op.type == OpType::AddBond;
    }
    if (!any)
      return true;

    // The post-reaction graph, built only when a search needs it: the bonds
    // the rule breaks, the molecules it deletes, and the bonds it makes, as
    // edges between nodes -- a pool molecule by its id, a molecule the rule
    // adds as -(1 + its product-pattern index).  Most events skip the search
    // (the P7 shortcut below) and pay for none of it.
    std::vector<std::pair<int, int>> broken;
    std::unordered_set<int> deleted;
    std::vector<std::pair<int, int>> made;
    bool built = false;
    auto build = [&]() {
      built = true;
      for (const auto& op : rule.operations) {
        if (op.type == OpType::DeleteBond) {
          int const ca = comp_at(op.comp_flat_a);
          int const cb = (ca >= 0) ? pool.component(ca).bond_partner : -1;
          if (cb >= 0)
            broken.emplace_back(std::min(ca, cb), std::max(ca, cb));
        } else if (op.type == OpType::DeleteMolecule) {
          int const pi = op.delete_pattern_mol_idx;
          if (pi < 0 || pi >= static_cast<int>(match.mol_ids.size()) || match.mol_ids[pi] < 0)
            continue;
          int const mid = match.mol_ids[pi];
          if (op.delete_connected)
            for (int const m : pool.molecules_in_complex(pool.complex_of(mid)))
              deleted.insert(m);
          else
            deleted.insert(mid);
        } else if (op.type == OpType::AddBond) {
          auto node = [&](int flat, int product_mol) {
            int const c = comp_at(flat);
            if (c >= 0)
              return pool.mol_of_comp(c);
            return product_mol >= 0 ? -(1 + product_mol) : std::numeric_limits<int>::min();
          };
          int const a = node(op.comp_flat_a, op.product_mol_a);
          int const b = node(op.comp_flat_b, op.product_mol_b);
          if (a != std::numeric_limits<int>::min() && b != std::numeric_limits<int>::min() &&
              a != b)
            made.emplace_back(a, b);
        }
      }
    };
    auto is_broken = [&](int c, int p) {
      std::pair<int, int> const e{std::min(c, p), std::max(c, p)};
      return std::find(broken.begin(), broken.end(), e) != broken.end();
    };

    for (const auto& op : rule.operations) {
      if (op.type != OpType::DeleteBond || !op.separates_products)
        continue;
      int const comp_a = comp_at(op.comp_flat_a);
      int const partner = (comp_a >= 0) ? pool.component(comp_a).bond_partner : -1;
      if (partner < 0)
        continue;
      int const mol_a = pool.mol_of_comp(comp_a);
      int const mol_b = pool.mol_of_comp(partner);
      if (mol_a == mol_b)
        continue;

      // P7: when the complex has zero cycle bonds (a tree), removing a bond
      // disconnects its two ends, and removing more bonds or molecules
      // cannot join them again; only a bond the rule makes could.  Skip the
      // search then.  With kProductMolInvariant the search still runs, and
      // must agree.
      int const cx = pool.complex_of(mol_a);
      bool const tree = !makes && pool.cycle_bond_count(cx) == 0;
      if (tree && !kProductMolInvariant)
        continue;
      if (!built)
        build();
      if (deleted.count(mol_a) != 0 || deleted.count(mol_b) != 0)
        continue;

      // BFS from mol_a over the post-reaction graph; reaching mol_b means
      // the two stay connected.
      std::unordered_set<int> visited{mol_a};
      std::queue<int> q;
      q.push(mol_a);
      bool found_b = false;
      auto visit = [&](int nb) {
        if (nb == mol_b)
          found_b = true;
        else if (deleted.count(nb) == 0 && visited.insert(nb).second)
          q.push(nb);
      };
      while (!q.empty() && !found_b) {
        int const cur = q.front();
        q.pop();
        if (cur >= 0) {
          for (int const cid : pool.molecule(cur).comp_ids) {
            int const p = pool.component(cid).bond_partner;
            if (p < 0 || is_broken(cid, p))
              continue;
            visit(pool.mol_of_comp(p));
            if (found_b)
              break;
          }
        }
        for (const auto& [a, b] : made) {
          if (found_b)
            break;
          if (a == cur)
            visit(b);
          else if (b == cur)
            visit(a);
        }
      }
      if (kProductMolInvariant && tree && found_b) {
        std::fprintf(stderr,
                     "[ProductMol mismatch] rule=%d cycle_bond_count=%d "
                     "but BFS reached mol_b (mol_a=%d mol_b=%d comp_a=%d "
                     "partner=%d cx=%d)\n",
                     rule_idx, pool.cycle_bond_count(cx), mol_a, mol_b, comp_a, partner, cx);
        std::abort();
      }
      if (found_b)
        return false;
    }
    return true;
  }

  // kDeletedRowSelfCheck (issue #148): once the event's update has run, a
  // molecule the event deleted holds no count in any rule's per-molecule
  // tables and no contribution in any tracked observable.  A slot a later
  // operation of the same event gave to a new molecule is that molecule's
  // row now, and is skipped.
  void audit_deleted_rows(const std::vector<DeletedMolecule>& deleted, int rule_idx) const {
    auto fail = [&](int mid, const char* what, int index, double value) {
      std::fprintf(stderr,
                   "[deleted_row_selfcheck] rule %d deleted mol %d but %s %d still holds %g\n",
                   rule_idx, mid, what, index, value);
      std::abort();
    };
    for (auto const& d : deleted) {
      int const mid = d.mid;
      if (mid < 0 || mid >= pool.molecule_count() || pool.molecule(mid).active)
        continue;
      for (int ri = 0; ri < static_cast<int>(rule_states.size()); ++ri) {
        const auto& rs = rule_states[ri];
        if (rs.nary.enabled) {
          const auto& ns = rs.nary;
          for (int slot = 0; slot < ns.n_slots; ++slot) {
            if (mid < static_cast<int>(ns.counts[slot].size()) && ns.counts[slot][mid] != 0)
              fail(mid, "the n-ary count of rule", ri, ns.counts[slot][mid]);
            if (slot < static_cast<int>(ns.raw.size()) &&
                mid < static_cast<int>(ns.raw[slot].size()) && ns.raw[slot][mid] != 0)
              fail(mid, "the n-ary context count of rule", ri, ns.raw[slot][mid]);
          }
          continue;
        }
        if (mid < static_cast<int>(rs.mol_data.size())) {
          const auto& d = rs.mol_data[mid];
          if (d.count_a != 0 || d.count_b != 0)
            fail(mid, "a count of rule", ri, d.count_a != 0 ? d.count_a : d.count_b);
        }
        if (rs.needs_mol_aux && mid < static_cast<int>(rs.mol_aux.size())) {
          const auto& x = rs.mol_aux[mid];
          if (x.a_only != 0 || x.b_only != 0 || x.ab_both != 0 || x.local_propensity != 0 ||
              x.local_propensity_b != 0)
            fail(mid, "an aux row of rule", ri,
                 x.local_propensity != 0 ? x.local_propensity : x.a_only + x.b_only + x.ab_both);
          if (x.percx_cx_a >= 0 || x.percx_cx_b >= 0)
            fail(mid, "a per-complex tally of rule", ri,
                 x.percx_cx_a >= 0 ? x.percx_cx_a : x.percx_cx_b);
        }
      }
      if (!use_incremental_obs)
        continue;
      for (int const oi : incr_tracked_obs_indices) {
        if (obs_span_[oi] == ObsSpan::kEachSample)
          continue; // recounted at the next sample, not yet
        if (incr_obs_is_species[oi]) {
          for (const auto& contribs : obs_species_pat_contrib[oi])
            if (mid < static_cast<int>(contribs.size()) && contribs[mid] != 0)
              fail(mid, "a contribution to observable", oi, contribs[mid]);
        } else if (mid < static_cast<int>(obs_mol_contrib[oi].size()) &&
                   obs_mol_contrib[oi][mid] != 0) {
          fail(mid, "a contribution to observable", oi, obs_mol_contrib[oi][mid]);
        }
      }
    }
  }

  // --- Recount audit (kRecountAudit, issue #129) ---
  //
  // Everything the event loop keeps for a rule by change, worked out again
  // from the pool and compared: the per-molecule rows, their totals, the
  // Fenwick samplers' totals, the per-complex tallies, an n-ary rule's slot
  // tables, the propensity, and the running total over the rules.  Not
  // covered: a sampler's weights one by one.  audit_observable_state does the
  // same for the tracked observables.
  //
  // Counts are integers, held in doubles where they are summed, and must
  // match exactly.  A rate is the same expression over the same inputs, so
  // the tolerances on what is built from rates cover rounding only.  A
  // running sum of rates is also allowed what RunningSumDrift says rounding
  // can have left in it.
  static constexpr double kAuditRateTolerance = 1e-12;
  static constexpr double kAuditSumTolerance = 1e-9;

  static bool audit_close(double a, double b, double rel) {
    return a == b || std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b));
  }

  // `ri` or `mid` is -1 where the value belongs to no one rule or molecule.
  [[noreturn]] void audit_fail(const char* where, int ri, int mid, const std::string& field,
                               double stored, double fresh) const {
    std::fprintf(stderr, "[recount_audit] %s, event %lld:", where,
                 static_cast<long long>(event_count));
    if (ri >= 0)
      std::fprintf(stderr, " rule %d (%s, %s)", ri, model.rules[ri].id.c_str(),
                   model.rules[ri].name.c_str());
    if (mid >= 0 && mid < pool.molecule_count())
      std::fprintf(stderr, " molecule %d (%s%s)", mid,
                   model.molecule_types[pool.molecule(mid).type_index].name.c_str(),
                   pool.molecule(mid).active ? "" : ", deleted");
    std::fprintf(stderr, " %s: stored %.17g, recounted %.17g\n", field.c_str(), stored, fresh);
    std::abort();
  }

  // The engine is left as it was found.  Working out a rate writes the
  // variable layout, the complex-rate caches and some counters, so those are
  // saved first and put back.  The layout is rebuilt for the audit rather
  // than trusted, or a missing invalidation would price the stored and the
  // fresh value alike.
  void audit_rule_state(const char* where) {
    recount_audit_cadence_.begin();
    double const saved_time = current_time;
    uint64_t const saved_seen_gen = eval_vars_seen_gen;
    std::vector<double> const saved_vars = eval_vars_flat;
    std::vector<uint64_t> const saved_rate_evals = rule_local_rate_evals;
    std::unordered_map<int, double> saved_cache;
    std::unordered_map<int, double> saved_cache_b;
    saved_cache.swap(local_rate_cache);
    saved_cache_b.swap(local_rate_cache_b);
    auto const saved_incr_profile = incr_profile_;
    auto const saved_cm_profile = cm_profile_;
    auto const saved_cmm_fc_profile = cmm_fc_profile_;
    auto const saved_expr_profile = expr_eval_profile_;
    auto const saved_eoo_prev = eoo_spike_prev_;

    // The time the clock-driven rules were last priced at.  stop_at_t_end
    // puts current_time at t_end itself, which can be an ulp away.
    current_time = clock_origin + clock_elapsed;
    eval_vars_seen_gen = eval_vars_gen - 1;

    double sum = 0;
    for (int ri = 0; ri < static_cast<int>(rule_states.size()); ++ri) {
      const auto& rs = rule_states[ri];
      if (rs.nary.enabled)
        audit_nary_rows(where, ri);
      else if (rs.seed_pat_a < static_cast<int>(model.rules[ri].reactant_pattern.molecules.size()))
        audit_two_slot_rows(where, ri);
      audit_propensity(where, ri);
      sum += rs.propensity;
    }
    // Past this bound the event loop re-sums before it reads the total
    // (issue #150), so what the total holds until then is used by nothing.
    if (!propensity_drift_may_exceed_tolerance() &&
        !audit_close(total_propensity, sum, kAuditSumTolerance))
      audit_fail(where, -1, -1, "total_propensity", total_propensity, sum);

    current_time = saved_time;
    eval_vars_seen_gen = saved_seen_gen;
    // Copied back in place: the expressions are bound to these addresses.
    std::copy(saved_vars.begin(), saved_vars.end(), eval_vars_flat.begin());
    rule_local_rate_evals = saved_rate_evals;
    local_rate_cache.swap(saved_cache);
    local_rate_cache_b.swap(saved_cache_b);
    incr_profile_ = saved_incr_profile;
    cm_profile_ = saved_cm_profile;
    cmm_fc_profile_ = saved_cmm_fc_profile;
    expr_eval_profile_ = saved_expr_profile;
    eoo_spike_prev_ = saved_eoo_prev;
    recount_audit_cadence_.end();
  }

  [[noreturn]] void audit_obs_fail(const char* where, int oi, int pi, const char* of, int id,
                                   const char* field, double stored, double fresh) const {
    std::fprintf(stderr, "[recount_audit] %s, event %lld: observable %d (%s)", where,
                 static_cast<long long>(event_count), oi, model.observables[oi].name.c_str());
    if (pi >= 0)
      std::fprintf(stderr, " pattern %d", pi);
    if (id >= 0)
      std::fprintf(stderr, " %s %d", of, id);
    std::fprintf(stderr, " %s: stored %.17g, recounted %.17g\n", field, stored, fresh);
    std::abort();
  }

  // The tracked observables' tables against a fresh count (issue #172): every
  // molecule's row, a Molecules observable's value, and a Species
  // observable's count and verdict for each complex.  All are integers and
  // must match exactly.  What waits for the next sample is skipped rather
  // than settled, so that the audit changes nothing: a complex marked dirty,
  // and an observable whose recount is deferred (ObsSpan::kEachSample).
  void audit_observable_state(const char* where) {
    if (!use_incremental_obs)
      return;
    auto const saved_obs_profile = obs_incr_profile_;
    auto const saved_cmm_fc_profile = cmm_fc_profile_;
    int const n_mols = pool.molecule_count();
    std::unordered_map<int, int> fresh_cx; // complex -> the pattern's matches in it
    for (int const oi : incr_tracked_obs_indices) {
      if (obs_span_[oi] == ObsSpan::kEachSample && !obs_deferred_mols_.empty())
        continue;
      const auto& obs = model.observables[oi];
      if (!incr_obs_is_species[oi]) {
        const auto& rows = obs_mol_contrib[oi];
        double sum = 0;
        for (int mid = 0; mid < n_mols; ++mid) {
          double const stored = mid < static_cast<int>(rows.size()) ? rows[mid] : 0.0;
          double const fresh = tracked_obs_contrib(oi, mid);
          if (stored != fresh)
            audit_obs_fail(where, oi, -1, "molecule", mid, "count", stored, fresh);
          sum += fresh;
        }
        if (obs_values[oi] != sum)
          audit_obs_fail(where, oi, -1, "", -1, "value", obs_values[oi], sum);
        continue;
      }
      for (int pi = 0; pi < static_cast<int>(obs.patterns.size()); ++pi) {
        const auto& rows = obs_species_pat_contrib[oi][pi];
        fresh_cx.clear();
        for (int mid = 0; mid < n_mols; ++mid) {
          double const stored = mid < static_cast<int>(rows.size()) ? rows[mid] : 0.0;
          double const fresh = tracked_obs_pattern_contrib(oi, pi, mid);
          if (stored != fresh)
            audit_obs_fail(where, oi, pi, "molecule", mid, "count", stored, fresh);
          if (fresh != 0)
            fresh_cx[pool.complex_of(mid)] += static_cast<int>(fresh);
        }
        const auto& counts = obs_cx_match_count[oi][pi];
        const auto& passed = obs_cx_passed[oi][pi];
        for (const auto& kv : pool.complexes()) {
          int const cx = kv.first;
          if (obs_dirty_cx[oi].count(cx) != 0)
            continue;
          auto const fit = fresh_cx.find(cx);
          int const fresh = fit != fresh_cx.end() ? fit->second : 0;
          auto const cit = counts.find(cx);
          int const stored = cit != counts.end() ? cit->second : 0;
          if (stored != fresh)
            audit_obs_fail(where, oi, pi, "complex", cx, "matches", stored, fresh);
          auto const pit = passed.find(cx);
          bool const stored_pass = pit != passed.end() && pit->second != 0;
          bool const fresh_pass = fresh > 0 && species_quantity_passes(obs.patterns[pi], fresh);
          if (stored_pass != fresh_pass)
            audit_obs_fail(where, oi, pi, "complex", cx, "verdict", stored_pass ? 1 : 0,
                           fresh_pass ? 1 : 0);
        }
      }
    }
    obs_incr_profile_ = saved_obs_profile;
    cmm_fc_profile_ = saved_cmm_fc_profile;
  }

  // Does this engine price rule `ri` one instance at a time?  Three or more
  // reactants with a local rate is refused by the loader, and under
  // --ignore-unsupported its rows are priced one way by a rescan and another
  // by an event (see rescan_all_molecules_for_rule), so there is no right
  // value to hold them to.
  bool audit_unpriceable(int ri) const {
    const auto& rule = model.rules[ri];
    return rule_states[ri].has_local_rates && rule.molecularity > 1 &&
           rule.rate_law.type != RateLawType::FunctionProduct;
  }

  void audit_two_slot_rows(const char* where, int ri) {
    RowRule const rr = row_rule(ri);
    const auto& rule = rr.rule;
    const auto& rs = rr.rs;
    // On a one-reactant rule nothing reads the shared-component split, and
    // what a row holds there depends on whether a rescan or an event wrote it
    // last (see rescan_all_molecules_for_rule).
    bool const split = rule.molecularity >= 2;
    bool const priced_b = rule.rate_law.type == RateLawType::FunctionProduct;
    bool const priced_a = (rs.has_local_rates || priced_b) && !audit_unpriceable(ri);
    local_rate_cache.clear();
    local_rate_cache_b.clear();
    ++rest_epoch_;

    double a = 0, b = 0, a_only = 0, b_only = 0, ab_both = 0, self_pair = 0;
    double local_a = 0, local_b = 0;
    int64_t nonzero_a = 0, nonzero_b = 0;
    int const n_mols = std::max(pool.molecule_count(), static_cast<int>(rs.mol_data.size()));
    for (int mid = 0; mid < n_mols; ++mid) {
      PerMolRuleData nd;
      PerMolRuleAux ndx;
      compute_mol_row(rr, mid, nd, ndx);
      // A row past the end of a table is a molecule with nothing counted.
      PerMolRuleData const d =
          mid < static_cast<int>(rs.mol_data.size()) ? rs.mol_data[mid] : PerMolRuleData{};
      PerMolRuleAux const x =
          mid < static_cast<int>(rs.mol_aux.size()) ? rs.mol_aux[mid] : PerMolRuleAux{};
      auto exact = [&](const char* field, double stored, double fresh) {
        if (stored != fresh)
          audit_fail(where, ri, mid, field, stored, fresh);
      };
      auto close = [&](const char* field, double stored, double fresh) {
        if (!audit_close(stored, fresh, kAuditRateTolerance))
          audit_fail(where, ri, mid, field, stored, fresh);
      };
      exact("count_a", d.count_a, nd.count_a);
      exact("count_b", d.count_b, nd.count_b);
      a += nd.count_a;
      b += nd.count_b;
      if (rule.same_components)
        self_pair += static_cast<double>(nd.count_a) * nd.count_b;
      if (split) {
        exact("a_only", x.a_only, ndx.a_only);
        exact("b_only", x.b_only, ndx.b_only);
        exact("ab_both", x.ab_both, ndx.ab_both);
        a_only += ndx.a_only;
        b_only += ndx.b_only;
        ab_both += ndx.ab_both;
      }
      if (priced_a) {
        close("local_rate", x.local_rate, ndx.local_rate);
        close("local_propensity", x.local_propensity, ndx.local_propensity);
        local_a += ndx.local_propensity;
        nonzero_a += static_cast<int64_t>(x.local_propensity != 0);
      }
      if (priced_b) {
        close("local_rate_b", x.local_rate_b, ndx.local_rate_b);
        close("local_propensity_b", x.local_propensity_b, ndx.local_propensity_b);
        local_b += ndx.local_propensity_b;
        nonzero_b += static_cast<int64_t>(x.local_propensity_b != 0);
      }
    }

    auto exact = [&](const char* field, double stored, double fresh) {
      if (stored != fresh)
        audit_fail(where, ri, -1, field, stored, fresh);
    };
    auto close = [&](const char* field, double stored, double fresh, double drift) {
      if (!audit_close(stored, fresh, kAuditSumTolerance) && std::fabs(stored - fresh) > drift)
        audit_fail(where, ri, -1, field, stored, fresh);
    };
    exact("a_total", rs.a_total, a);
    exact("b_total", rs.b_total, b);
    exact("self_pair_total", rs.self_pair_total, self_pair);
    if (split) {
      exact("a_only_total", rs.a_only_total, a_only);
      exact("b_only_total", rs.b_only_total, b_only);
      exact("ab_both_total", rs.ab_both_total, ab_both);
    }
    if (priced_a) {
      close("local_propensity_total", rs.local_propensity_total, local_a,
            rs.local_drift[0].bound());
      exact("local_nonzero of reactant 1", static_cast<double>(rs.local_nonzero[0]),
            static_cast<double>(nonzero_a));
    }
    if (priced_b) {
      close("local_propensity_b_total", rs.local_propensity_b_total, local_b,
            rs.local_drift[1].bound());
      exact("local_nonzero of reactant 2", static_cast<double>(rs.local_nonzero[1]),
            static_cast<double>(nonzero_b));
    }
    if (rs.use_fenwick_a)
      exact("sampler total of reactant 1", rs.fenwick_a.sum(), a);
    if (rs.use_fenwick_b)
      exact("sampler total of reactant 2", rs.fenwick_b.sum(), b);
    if (rs.per_complex_a)
      audit_per_complex(where, ri, 0);
    if (rs.per_complex_b)
      audit_per_complex(where, ri, 1);
  }

  // What a per-complex tally should hold for one complex.
  struct AuditedComplex {
    int hits = 0;
    int lowest = -1;
  };

  // The part of a tally check the two kinds of rule share: `fresh` is the
  // matching complexes counted from the pool, and `rep_of(cx, hits, lowest)`
  // the molecule that should represent one.
  template <typename RepOf>
  void audit_tally(const char* where, int ri, int slot, const PerCxTally& t,
                   const std::unordered_map<int, AuditedComplex>& fresh, RepOf rep_of) const {
    auto check = [&](const std::string& what, double stored, double recounted) {
      if (stored != recounted)
        audit_fail(where, ri, -1, what + ", reactant " + std::to_string(slot + 1), stored,
                   recounted);
    };
    check("matching complexes", static_cast<double>(t.list.size()),
          static_cast<double>(fresh.size()));
    check("tallied complexes", static_cast<double>(t.entries.size()),
          static_cast<double>(fresh.size()));
    for (int pos = 0; pos < static_cast<int>(t.list.size()); ++pos) {
      int const cx = t.list[pos];
      auto const eit = t.entries.find(cx);
      auto const fit = fresh.find(cx);
      std::string const of = " of complex " + std::to_string(cx);
      int const hits = fit != fresh.end() ? fit->second.hits : 0;
      if (eit == t.entries.end() || fit == fresh.end())
        audit_fail(where, ri, -1, "matches" + of, eit != t.entries.end() ? eit->second.hits : 0,
                   hits);
      check("matches" + of, eit->second.hits, hits);
      check("list position" + of, eit->second.pos, pos);
      check("representative" + of, eit->second.rep, rep_of(cx, hits, fit->second.lowest));
    }
  }

  // The per-complex tally of slot `slot` (0 or 1) of a two-slot rule.  The
  // rows have been checked, so they stand for the pool here.
  void audit_per_complex(const char* where, int ri, int slot) {
    auto& rs = rule_states[ri];
    const PerCxTally& t = tally_of(rs, slot);
    std::unordered_map<int, AuditedComplex> fresh;
    for (int mid = 0; mid < static_cast<int>(rs.mol_aux.size()); ++mid) {
      int const want = count_of(rs.mol_data[mid], slot) > 0 ? pool.complex_of(mid) : -1;
      int const cur = percx_cx_of(rs.mol_aux[mid], slot);
      if (cur != want)
        audit_fail(where, ri, mid, slot != 0 ? "percx_cx_b" : "percx_cx_a", cur, want);
      if (want < 0)
        continue;
      auto& f = fresh[want];
      if (f.hits++ == 0)
        f.lowest = mid; // ids are walked in order
    }
    bool const canon = percx_canon_of(rs, slot);
    audit_tally(where, ri, slot, t, fresh, [&](int cx, int hits, int lowest) {
      return (canon && hits > 1) ? percx_find_rep(rs, slot, cx, hits) : lowest;
    });
    if (audit_unpriceable(ri))
      return;
    double rate_sum = 0;
    for (int const cx : t.list) {
      const auto& e = t.entries.at(cx);
      double const rate = percx_rate_of(rs, rs.mol_aux[e.rep], slot);
      if (!audit_close(e.rep_rate, rate, kAuditRateTolerance))
        audit_fail(where, ri, e.rep, "rate of the representative", e.rep_rate, rate);
      rate_sum += rate;
    }
    if (!audit_close(t.rate_sum, rate_sum, kAuditSumTolerance) &&
        std::fabs(t.rate_sum - rate_sum) > rs.percx_drift[slot].bound())
      audit_fail(where, ri, -1, slot != 0 ? "percx_b.rate_sum" : "percx_a.rate_sum", t.rate_sum,
                 rate_sum);
  }

  // The slot tables of a rule with three or more reactants (NaryState).
  void audit_nary_rows(const char* where, int ri) {
    const auto& rule = model.rules[ri];
    const auto& ns = rule_states[ri].nary;
    auto of = [](const char* what, int slot) {
      return std::string(what) + " of reactant " + std::to_string(slot + 1);
    };
    int n_mols = pool.molecule_count();
    for (int slot = 0; slot < ns.n_slots; ++slot)
      n_mols = std::max(n_mols, static_cast<int>(ns.counts[slot].size()));

    std::vector<std::vector<int>> counts(ns.n_slots, std::vector<int>(n_mols, 0));
    for (int slot = 0; slot < ns.n_slots; ++slot) {
      bool const context = ns.slot_context[slot] != 0;
      std::unordered_map<int, AuditedComplex> fresh;
      for (int mid = 0; mid < n_mols; ++mid) {
        bool const seeds = mid < pool.molecule_count() && pool.molecule(mid).active &&
                           pool.molecule(mid).type_index == ns.slot_type_index[slot];
        int const c = seeds ? nary_slot_count(rule, ns, slot, mid) : 0;
        if (!context) {
          counts[slot][mid] = c;
          continue;
        }
        // A context slot counts its complexes, each at one molecule of it.
        int const raw = mid < static_cast<int>(ns.raw[slot].size()) ? ns.raw[slot][mid] : 0;
        if (raw != c)
          audit_fail(where, ri, mid, of("matches", slot), raw, c);
        int const cur = mid < static_cast<int>(ns.cx_of[slot].size()) ? ns.cx_of[slot][mid] : -1;
        int const want = c > 0 ? pool.complex_of(mid) : -1;
        if (cur != want)
          audit_fail(where, ri, mid, of("complex", slot), cur, want);
        if (want < 0)
          continue;
        auto& f = fresh[want];
        if (f.hits++ == 0) {
          f.lowest = mid;
          counts[slot][mid] = 1;
        }
      }
      if (context)
        audit_tally(where, ri, slot, ns.percx[slot], fresh,
                    [](int /*cx*/, int /*hits*/, int lowest) { return lowest; });
      double total = 0;
      for (int mid = 0; mid < n_mols; ++mid) {
        if (ns.count_for(slot, mid) != counts[slot][mid])
          audit_fail(where, ri, mid, of("count", slot), ns.count_for(slot, mid), counts[slot][mid]);
        total += counts[slot][mid];
      }
      if (ns.slot_totals[slot] != total)
        audit_fail(where, ri, -1, of("total", slot), ns.slot_totals[slot], total);
      if (ns.use_fenwick[slot] != 0 && ns.fenwick[slot].sum() != total)
        audit_fail(where, ri, -1, of("sampler total", slot), ns.fenwick[slot].sum(), total);
    }

    // T_B over every non-empty subset B of the slots.  The counts have been
    // checked, so the stored ones give the fresh sum.
    for (uint32_t mask = 1; mask < (uint32_t{1} << ns.n_slots); ++mask) {
      double total = 0;
      for (int mid = 0; mid < n_mols; ++mid)
        total += nary_mol_product(ns, mid, mask);
      if (ns.subset_totals[mask] != total)
        audit_fail(where, ri, -1, "subset total " + std::to_string(mask), ns.subset_totals[mask],
                   total);
    }
  }

  // The propensity, from the stored totals, by the branch incremental_update
  // ends each rule on and with the two values set_rule_propensity replaces.
  void audit_propensity(const char* where, int ri) {
    const auto& rule = model.rules[ri];
    const auto& rs = rule_states[ri];
    bool const seeded = rs.seed_pat_a < static_cast<int>(rule.reactant_pattern.molecules.size());
    if (audit_unpriceable(ri))
      return;
    double fresh = 0;
    if (rs.nary.enabled) {
      fresh = compute_propensity(rs, rule, evaluate_rate(rule));
    } else if (!seeded) {
      fresh = rule.molecularity == 0 ? evaluate_rate(rule) : 0.0;
    } else if (rule.rate_law.type == RateLawType::FunctionProduct) {
      double const s1 = rs.per_complex_a ? rs.percx_a.rate_sum : rs.local_propensity_total;
      double const s2 = rs.per_complex_b ? rs.percx_b.rate_sum : rs.local_propensity_b_total;
      fresh = std::max(0.0, s1 * s2 * dor_symmetry(rule));
    } else if (rs.has_local_rates) {
      double const s1 = rs.per_complex_a ? rs.percx_a.rate_sum : rs.local_propensity_total;
      fresh = std::max(0.0, s1 * dor_symmetry(rule));
    } else {
      fresh = compute_propensity(rs, rule, evaluate_rate(rule), percx_a(ri), percx_b(ri));
    }
    if (rs.never_fires)
      fresh = 0;
    if (!audit_close(rs.propensity, fresh, kAuditSumTolerance))
      audit_fail(where, ri, -1, "propensity", rs.propensity, fresh);
  }

  struct FireResult {
    MolSet affected;
    // True if the event made or broke a bond, including the bonds a
    // molecule deleted out of a complex takes with it: whenever a complex's
    // membership may have changed.
    bool bond_changed = false;
    // The molecules the event deleted.  incremental_update visits the rules
    // over their types, and the kDeletedRowSelfCheck audit reads them.
    std::vector<DeletedMolecule> deleted;
  };

  // What the present event did, filled again by each fire_rule.
  FireResult fired_;
  // The molecules it has made, by product-pattern molecule; -1 for the others.
  std::vector<int> made_mols_;
  MolSet event_complexes_; // scratch of run_ssa

  // The result holds until the next call.
  FireResult& fire_rule(int rule_idx, const ReactionMatch& match) {
    auto& rule = model.rules[rule_idx];
    MolSet& affected = fired_.affected;
    auto& deleted_mols = fired_.deleted; // for count bookkeeping
    bool& bond_changed = fired_.bond_changed;
    affected.clear();
    deleted_mols.clear();
    bond_changed = false;

    // Profile sampling: every Kth call is timed at sub-phase resolution.
    bool prof_sampled = false;
    std::chrono::steady_clock::time_point prof_t_total_start;
    if constexpr (kFireRuleProfile) {
      fire_profile_.calls++;
      prof_sampled = (fire_profile_.calls % kFireRuleProfileSampleEvery) == 0;
      if (prof_sampled) {
        fire_profile_.sampled_calls++;
        prof_t_total_start = std::chrono::steady_clock::now();
      }
    }

    // Advance the per-event epoch.  Any mol whose stored epoch
    // doesn't match `event_epoch` is treated as unchanged this event.
    ++event_epoch;
    event_wide_changes.clear();

    auto ensure_mask_capacity = [&](int mid) {
      if (mid >= static_cast<int>(event_mol_change_mask.size())) {
        if constexpr (kFireRuleProfile)
          fire_profile_.ensure_mask_resizes++;
        int const new_n = std::max(mid + 1, 2 * static_cast<int>(event_mol_change_mask.size()));
        event_mol_change_mask.resize(new_n, 0);
        event_mol_change_epoch.resize(new_n, 0);
      }
    };

    auto mark_mol = [&](int mid, uint64_t bits) {
      if (mid < 0)
        return;
      if constexpr (kFireRuleProfile)
        fire_profile_.mark_mol_calls++;
      ensure_mask_capacity(mid);
      if (event_mol_change_epoch[mid] != event_epoch) {
        event_mol_change_epoch[mid] = event_epoch;
        event_mol_change_mask[mid] = 0;
      }
      event_mol_change_mask[mid] |= bits;
    };

    // Mark a single component as mutated this event.  Resolves comp_id to
    // (mol, local_ci) and sets the corresponding bit.
    auto mark_comp = [&](int comp_id) {
      if (comp_id < 0)
        return;
      if constexpr (kFireRuleProfile)
        fire_profile_.mark_comp_calls++;
      int const mid = pool.mol_of_comp(comp_id);
      if (mid < 0)
        return;
      auto& mol = pool.molecule(mid);
      for (int i = 0; i < static_cast<int>(mol.comp_ids.size()); ++i) {
        if (mol.comp_ids[i] == comp_id) {
          if (mol.comp_ids.size() > 64)
            event_wide_changes.emplace_back(mid, i);
          // A component past the mask's 64 bits marks them all: the change
          // has to reach the whole-complex trigger (cx_state_mask_), and the
          // site index reads event_wide_changes instead.
          mark_mol(mid, i < 64 ? uint64_t{1} << i : ~uint64_t{0});
          return;
        }
      }
    };

    // Collect initial affected molecules
    for (int const mid : match.mol_ids)
      if (mid >= 0)
        affected.insert(mid);

    // Track newly added molecules for AddBond operations that reference products.
    made_mols_.clear();
    auto made_mol = [&](int product_mol) {
      return product_mol < static_cast<int>(made_mols_.size()) ? made_mols_[product_mol] : -1;
    };

    std::chrono::steady_clock::time_point prof_t_switch_start;
    if constexpr (kFireRuleProfile) {
      if (prof_sampled)
        prof_t_switch_start = std::chrono::steady_clock::now();
    }

    for (auto& op : rule.operations) {
      std::chrono::steady_clock::time_point prof_t_op_start;
      if constexpr (kFireRuleProfile) {
        int const idx = static_cast<int>(op.type);
        if (idx >= 0 && idx < 5)
          fire_profile_.op_calls[idx]++;
        if (prof_sampled)
          prof_t_op_start = std::chrono::steady_clock::now();
      }
      switch (op.type) {
      case OpType::StateChange: {
        if (op.comp_flat < 0 || op.comp_flat >= static_cast<int>(match.comp_ids.size()))
          break;
        int const comp_id = match.comp_ids[op.comp_flat];
        if (comp_id < 0)
          break;
        if (op.is_increment) {
          pool.increment_state(comp_id);
        } else if (op.is_decrement) {
          pool.decrement_state(comp_id);
        } else {
          pool.set_state(comp_id, op.new_state_index);
        }
        affected.insert(pool.mol_of_comp(comp_id));
        mark_comp(comp_id);
        break;
      }

      case OpType::DeleteBond: {
        if (op.comp_flat_a < 0 || op.comp_flat_a >= static_cast<int>(match.comp_ids.size()))
          break;
        int const comp_a = match.comp_ids[op.comp_flat_a];
        if (comp_a < 0)
          break;
        int const partner = pool.component(comp_a).bond_partner;
        if (partner >= 0) {
          affected.insert(pool.mol_of_comp(partner));
          mark_comp(partner);
        }
        affected.insert(pool.mol_of_comp(comp_a));
        mark_comp(comp_a);
        pool.remove_bond(comp_a);
        bond_changed = true;
        break;
      }

      case OpType::AddBond: {
        // Ready `comp` for the bond.  BNG2 writes no DeleteBond for a bond
        // whose partner the rule deletes as a molecule, as in
        // A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) DeleteMolecules: its
        // AddBond comes while A(b) is still bound to B, and its Delete
        // after (issue #171).  The bond goes with B, so break it here, as
        // the Delete would; it used to be overwritten, and deleting B then
        // broke the new one.  A component bound to anything else would get
        // a second bond, which is refused.
        auto free_for_bond = [&](int comp) {
          int const partner = pool.component(comp).bond_partner;
          if (partner < 0)
            return;
          int const partner_mol = pool.mol_of_comp(partner);
          bool const deleted_later =
              std::any_of(rule.operations.begin(), rule.operations.end(), [&](const RuleOp& d) {
                return d.type == OpType::DeleteMolecule && !d.delete_connected &&
                       d.delete_pattern_mol_idx >= 0 &&
                       d.delete_pattern_mol_idx < static_cast<int>(match.mol_ids.size()) &&
                       match.mol_ids[d.delete_pattern_mol_idx] == partner_mol;
              });
          if (!deleted_later)
            refuse_second_bond(rule, comp);
          affected.insert(partner_mol);
          mark_comp(partner);
          affected.insert(pool.mol_of_comp(comp));
          mark_comp(comp);
          pool.remove_bond(comp);
          bond_changed = true;
        };
        int comp_a = -1, comp_b = -1;

        if (op.comp_flat_a >= 0 && op.comp_flat_a < static_cast<int>(match.comp_ids.size()))
          comp_a = match.comp_ids[op.comp_flat_a];
        if (op.comp_flat_b >= 0 && op.comp_flat_b < static_cast<int>(match.comp_ids.size()))
          comp_b = match.comp_ids[op.comp_flat_b];

        // Resolve references to newly added product molecules
        if (comp_a < 0 && op.product_mol_a >= 0 && op.product_comp_a >= 0) {
          int const made = made_mol(op.product_mol_a);
          if (made >= 0) {
            auto& mol = pool.molecule(made);
            if (op.product_comp_a < static_cast<int>(mol.comp_ids.size()))
              comp_a = mol.comp_ids[op.product_comp_a];
          }
        }
        if (comp_b < 0 && op.product_mol_b >= 0 && op.product_comp_b >= 0) {
          int const made = made_mol(op.product_mol_b);
          if (made >= 0) {
            auto& mol = pool.molecule(made);
            if (op.product_comp_b < static_cast<int>(mol.comp_ids.size()))
              comp_b = mol.comp_ids[op.product_comp_b];
          }
        }

        if (comp_a >= 0 && comp_b >= 0) {
          free_for_bond(comp_a);
          free_for_bond(comp_b);
          pool.add_bond(comp_a, comp_b);
          affected.insert(pool.mol_of_comp(comp_a));
          affected.insert(pool.mol_of_comp(comp_b));
          mark_comp(comp_a);
          mark_comp(comp_b);
          bond_changed = true;
        }
        break;
      }

      case OpType::AddMolecule: {
        int const new_mid = pool.add_molecule(op.add_spec.type_index);
        for (auto& [ci, si] : op.add_spec.comp_states) {
          auto& new_mol = pool.molecule(new_mid);
          if (ci < static_cast<int>(new_mol.comp_ids.size()))
            pool.set_state(new_mol.comp_ids[ci], si);
        }
        // Every bit changed: every rule over its type has to compute the
        // new molecule's row, whichever components it reads.
        mark_mol(new_mid, ~uint64_t{0});
        event_wide_changes.emplace_back(new_mid, -1);
        affected.insert(new_mid);
        if (op.add_product_mol_idx >= 0) {
          if (op.add_product_mol_idx >= static_cast<int>(made_mols_.size()))
            made_mols_.resize(op.add_product_mol_idx + 1, -1);
          made_mols_[op.add_product_mol_idx] = new_mid;
        }
        break;
      }

      case OpType::DeleteMolecule: {
        if (op.delete_pattern_mol_idx < 0 ||
            op.delete_pattern_mol_idx >= static_cast<int>(match.mol_ids.size()))
          break;
        int const mid = match.mol_ids[op.delete_pattern_mol_idx];
        if (mid < 0)
          break;

        if (op.delete_connected) {
          // Delete entire complex
          int const cx = pool.complex_of(mid);
          auto members = pool.molecules_in_complex(cx); // copy
          for (int const m : members) {
            deleted_mols.push_back({m, pool.molecule(m).type_index});
            affected.erase(m);
            pool.delete_molecule(m);
          }
        } else {
          // Collect neighbors before deletion.  Each neighbor's bonded
          // component loses its bond — mark that component mutated, so
          // that every rule reading it refreshes the neighbor's row.
          auto& mol = pool.molecule(mid);
          for (int const cid : mol.comp_ids) {
            int const p = pool.component(cid).bond_partner;
            if (p >= 0) {
              affected.insert(pool.mol_of_comp(p));
              mark_comp(p);
              // The bonds go with the molecule, so its complex loses a
              // member and may come apart: a change of membership, as
              // much as a DeleteBond is (issue #148).
              bond_changed = true;
            }
          }
          deleted_mols.push_back({mid, mol.type_index});
          affected.erase(mid);
          pool.delete_molecule(mid);
        }
        break;
      }
      }
      if constexpr (kFireRuleProfile) {
        if (prof_sampled) {
          auto prof_t_op_end = std::chrono::steady_clock::now();
          int const idx = static_cast<int>(op.type);
          if (idx >= 0 && idx < 5)
            fire_profile_.op_ns[idx] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            prof_t_op_end - prof_t_op_start)
                                            .count();
        }
      }
    }

    std::chrono::steady_clock::time_point prof_t_cleanup_start;
    if constexpr (kFireRuleProfile) {
      if (prof_sampled) {
        prof_t_cleanup_start = std::chrono::steady_clock::now();
        fire_profile_.switch_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       prof_t_cleanup_start - prof_t_switch_start)
                                       .count();
      }
    }

    // Remove deleted molecules from affected set
    // (from the end, since the last one takes the place of one erased).
    for (std::size_t i = affected.size(); i-- > 0;) {
      int const mid = affected[i];
      if (mid >= pool.molecule_count() || !pool.molecule(mid).active)
        affected.erase(mid);
    }

    // Re-include deleted molecules so incremental_update can zero out their
    // stale embedding counts from rule state totals (a_total, b_total, etc.)
    for (auto const& d : deleted_mols)
      if (d.mid >= 0 && d.mid < pool.molecule_count())
        affected.insert(d.mid);

    std::chrono::steady_clock::time_point prof_t_bfs_start;
    if constexpr (kFireRuleProfile) {
      if (prof_sampled) {
        prof_t_bfs_start = std::chrono::steady_clock::now();
        fire_profile_.cleanup_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        prof_t_bfs_start - prof_t_cleanup_start)
                                        .count();
      }
      if (max_pattern_depth > 0)
        fire_profile_.bfs_fires++;
    }

    // Expand affected set to include molecules within max_pattern_depth
    // bonds of any directly-affected molecule.  This replaces the old full-
    // complex expansion: only molecules whose multi-mol embedding counts
    // could have changed need reprocessing.
    expand_over_bonds(affected, max_pattern_depth);

    if constexpr (kFireRuleProfile) {
      if (prof_sampled) {
        auto prof_t_total_end = std::chrono::steady_clock::now();
        fire_profile_.bfs_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    prof_t_total_end - prof_t_bfs_start)
                                    .count();
        fire_profile_.total_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      prof_t_total_end - prof_t_total_start)
                                      .count();
      }
      auto sz = static_cast<uint64_t>(affected.size());
      fire_profile_.affected_final_sum += sz;
      fire_profile_.affected_final_max = std::max(sz, fire_profile_.affected_final_max);
    }

    return fired_;
  }

  // --- Fixed-species clamping ---

  // True iff `mol` (of type fs.mol_type_idx) is a copy of the Fixed
  // species `fs`, by the identity BioNetGen gives species.
  //
  // The species is one molecule with no bonds, so a copy carries no bond.
  // Testing that `mol` is alone in its complex is not enough: a bond
  // between two of its own components (`A(a!1,b!1)`) leaves it alone in
  // its complex, and it is not the species `A(a,b)`.  With no bond,
  // `mol` is alone in its complex.
  //
  // Components that share a name are interchangeable, so each set of them
  // must hold the seed's states in some order, not in the order the seed
  // writes them (issue #191): `C(s~1,s~0)` is the species `C(s~0,s~1)`.
  // A set held in written order, as every copy the clamp makes is,
  // passes without a sort.  `held` is scratch space, passed in so the
  // scan does not allocate per molecule.
  bool is_fixed_species_copy(const MoleculeInstance& mol, const FixedSpecies& fs,
                             std::vector<int>& held) const {
    auto const state = [&](int ci) { return pool.component(mol.comp_ids[ci]).state_index; };
    for (int const cid : mol.comp_ids) {
      if (pool.component(cid).bond_partner >= 0)
        return false;
    }
    for (const auto& set : fs.match_sets) {
      if (set.comps.size() == 1) {
        if (state(set.comps[0]) != set.states[0])
          return false;
        continue;
      }
      bool in_order = true;
      for (int const ci : set.comps) {
        if (state(ci) != fs.required_comp_state[ci]) {
          in_order = false;
          break;
        }
      }
      if (in_order)
        continue;
      held.clear();
      for (int const ci : set.comps)
        held.push_back(state(ci));
      std::sort(held.begin(), held.end());
      if (held != set.states)
        return false;
    }
    return true;
  }

  // Bring the lists of Fixed species' copies up to date with an event that
  // touched `affected`: every molecule it changed, added or deleted is there.
  void update_fixed_copies(const MolSet& affected) {
    auto& fc = fixed_copies_;
    std::vector<int> held; // scratch: the states one set of equivalent components holds
    if (!fc.current) {
      fc.mids.assign(model.fixed_species.size(), {});
      fc.of_type.assign(model.molecule_types.size(), -1);
      fc.owner.assign(pool.molecule_count(), -1);
      fc.pos.assign(pool.molecule_count(), -1);
      for (int fi = 0; fi < static_cast<int>(model.fixed_species.size()); ++fi) {
        const auto& fs = model.fixed_species[fi];
        fc.of_type[fs.mol_type_idx] = fi;
        for (int const mid : pool.molecules_of_type(fs.mol_type_idx)) {
          if (pool.molecule(mid).active && is_fixed_species_copy(pool.molecule(mid), fs, held))
            fc.add(fi, mid);
        }
      }
      fc.current = true;
      return;
    }
    for (int const mid : affected) {
      if (mid < 0 || mid >= pool.molecule_count())
        continue;
      // The slot of a deleted molecule may hold a new one, of any type.
      const auto& mol = pool.molecule(mid);
      int fi = mol.active ? fc.of_type[mol.type_index] : -1;
      if (fi >= 0 && !is_fixed_species_copy(mol, model.fixed_species[fi], held))
        fi = -1;
      int const listed = fc.owner_of(mid);
      if (listed == fi)
        continue;
      if (listed >= 0)
        fc.remove(mid);
      if (fi >= 0)
        fc.add(fi, mid);
    }
  }

  // The lists of Fixed species' copies against the pool: what they hold is
  // what a scan of the species' molecule type finds.
  void audit_fixed_copies() const {
    std::vector<int> held;
    for (int fi = 0; fi < static_cast<int>(model.fixed_species.size()); ++fi) {
      const auto& fs = model.fixed_species[fi];
      std::size_t found = 0;
      bool listed = true;
      for (int const mid : pool.molecules_of_type(fs.mol_type_idx)) {
        if (!pool.molecule(mid).active || !is_fixed_species_copy(pool.molecule(mid), fs, held))
          continue;
        ++found;
        listed = listed && fixed_copies_.owner_of(mid) == fi &&
                 fixed_copies_.mids[fi][fixed_copies_.pos[mid]] == mid;
      }
      if (!listed || found != fixed_copies_.mids[fi].size()) {
        std::fprintf(stderr,
                     "[fixed_copies_selfcheck] Fixed species %d: the pool holds %zu copies, "
                     "the list %zu%s\n",
                     fi, found, fixed_copies_.mids[fi].size(), listed ? "" : ", not the same ones");
        std::abort();
      }
    }
  }

  // Restore each declared Fixed species' population to its target count
  // by synthesizing or deleting singleton-complex molecules of the
  // matching type+state.  Called after every fire_rule() and before
  // incremental_update(), so the event's effect on a Fixed-species
  // population is undone within the same event.
  //
  // v1 matching rule (scope enforced at load time in simulator.cpp; see
  // is_fixed_species_copy):
  //   - mol is of type FixedSpecies::mol_type_idx
  //   - mol carries no bond, so it is alone in its complex and has no
  //     bond between two of its own components either
  //   - each set of equivalent components holds the seed's states in
  //     some order (FixedSpecies::match_sets)
  //
  // Creates/deletes thread through the existing `affected` set so the
  // subsequent incremental_update pass picks them up.  New mols have
  // their cache bits fully invalidated (same treatment as
  // OpType::AddMolecule) so every rule's relevant mask intersects and
  // the rule-recompute path rebuilds from scratch.  A deleted mid stays
  // in `affected`, as fire_rule leaves the molecules OpType::DeleteMolecule
  // removes: incremental_update and incremental_update_observables take an
  // inactive mid's counts and observable contributions to zero, and
  // nothing else does.  Erasing it left every row it held in place until
  // its slot found a new tenant, so a clamp that deletes read its own
  // surplus into the observables (and the rule totals) for the rest of the
  // run.  It is not stamped as changed, as for OpType::DeleteMolecule: every
  // rule over its type refreshes an inactive molecule anyway.  The freed
  // slot's next tenant is stamped with every bit as it is added, by
  // mark_mol_all_bits (here) or mark_mol (fire_rule AddMolecule op).  Fixed
  // v1 matches only singletons, so there are also no neighbors to mark.
  //
  // An added molecule can take a slot freed earlier in the event, by the
  // rule or by the clamp on another Fixed species, and be of another type
  // than the molecule that left.  `deleted` carries the type that left, so
  // that the rules over it drop the slot's old row.
  void replenish_fixed_species(MolSet& affected, std::vector<DeletedMolecule>& deleted) {
    if (model.fixed_species.empty())
      return;

    auto mark_mol_all_bits = [&](int mid) {
      if (mid < 0)
        return;
      if (mid >= static_cast<int>(event_mol_change_mask.size())) {
        int const new_n = std::max(mid + 1, 2 * static_cast<int>(event_mol_change_mask.size()));
        event_mol_change_mask.resize(new_n, 0);
        event_mol_change_epoch.resize(new_n, 0);
      }
      event_mol_change_epoch[mid] = event_epoch;
      event_mol_change_mask[mid] = ~uint64_t{0};
    };

    update_fixed_copies(affected);
    if constexpr (kPoolIndexSelfCheck)
      audit_fixed_copies();

    for (int fi = 0; fi < static_cast<int>(model.fixed_species.size()); ++fi) {
      const auto& fs = model.fixed_species[fi];
      auto& copies = fixed_copies_.mids[fi];
      int const delta = fs.target_count - static_cast<int>(copies.size());
      if (delta > 0) {
        for (int k = 0; k < delta; ++k) {
          int const new_mid = pool.add_molecule(fs.mol_type_idx);
          auto& new_mol = pool.molecule(new_mid);
          for (int ci = 0; ci < static_cast<int>(fs.required_comp_state.size()); ++ci) {
            int const req = fs.required_comp_state[ci];
            if (req < 0)
              continue;
            if (ci < static_cast<int>(new_mol.comp_ids.size()))
              pool.set_state(new_mol.comp_ids[ci], req);
          }
          mark_mol_all_bits(new_mid);
          event_wide_changes.emplace_back(new_mid, -1);
          affected.insert(new_mid);
          fixed_copies_.add(fi, new_mid);
        }
      } else if (delta < 0) {
        // Delete copies drawn uniformly at random.  Copies of one species are
        // interchangeable, so which of them go makes no difference to the
        // process; drawing them keeps it so should a later extension of Fixed
        // species tell copies apart.
        for (int k = 0; k < -delta; ++k) {
          std::uniform_int_distribution<int> dist(0, static_cast<int>(copies.size()) - 1);
          int const mid = copies[dist(rng)];
          fixed_copies_.remove(mid);
          pool.delete_molecule(mid);
          affected.insert(mid);
          deleted.push_back({mid, fs.mol_type_idx});
        }
      }
    }
  }

  // --- SSA loop ---

  // ---- Event trace (issue #177) ---------------------------------------------
  // Everything below only reads the engine.  See event_trace.hpp for the file
  // layout and harness/event_trace_width.py for what is made of it.

  void event_trace_open() {
    if (!event_trace_.configure())
      return;
    auto& tr = event_trace_;
    for (char const c : std::string_view("RMTRACE1"))
      tr.u8(static_cast<uint8_t>(c));
    tr.u32(1);
    tr.i64(tr.start_event());
    tr.f64(tr.start_time());
    tr.i64(tr.max_events());
    tr.i32(tr.sample_every());
    tr.i32(tr.heavy_every());
    tr.i32(static_cast<int32_t>(model.fixed_species.size()));
    tr.i32(static_cast<int32_t>(model.molecule_types.size()));
    for (const auto& mt : model.molecule_types)
      tr.str(mt.name);

    int const n_rules = static_cast<int>(model.rules.size());
    std::vector<char> reads_global(n_rules, 0);
    for (int const ri : dynamic_rate_rules)
      reads_global[ri] = 1;
    for (int const ri : dynamic_synthesis_rules)
      reads_global[ri] = 1;
    for (const auto& w : global_dep_local_rules)
      reads_global[w.rule_index] = 1;
    event_trace_rule_flags_.assign(n_rules, 0);
    tr.i32(n_rules);
    for (int ri = 0; ri < n_rules; ++ri) {
      const auto& rule = model.rules[ri];
      const auto& rs = rule_states[ri];
      int const n_pm = static_cast<int>(rule.reactant_pattern.molecules.size());
      int const ta = (rs.seed_pat_a >= 0 && rs.seed_pat_a < n_pm)
                         ? rule.reactant_pattern.molecules[rs.seed_pat_a].type_index
                         : -1;
      int const tb = (rule.molecularity >= 2 && rs.seed_pat_b >= 0 && rs.seed_pat_b < n_pm)
                         ? rule.reactant_pattern.molecules[rs.seed_pat_b].type_index
                         : -1;
      uint32_t f = 0;
      if (rs.has_local_rates)
        f |= 1U;
      if (reads_global[ri] != 0)
        f |= 2U;
      if (rs.nary.enabled)
        f |= 4U;
      if (rule.rate_law.is_dynamic)
        f |= 8U;
      if (rs.per_complex_a)
        f |= 16U;
      if (rs.per_complex_b)
        f |= 32U;
      if (rule.rate_law.type != RateLawType::Ele)
        f |= 64U;
      if (rs.needs_complex_expansion)
        f |= 128U;
      if (rule.rate_law.is_total_rate)
        f |= 256U;
      event_trace_rule_flags_[ri] = f;
      tr.str(rule.name);
      tr.i32(rule.molecularity);
      tr.i32(ta);
      tr.i32(tb);
      tr.u32(f);
      tr.f64(rule.rate_law.rate_value);
      tr.f64(rule.symmetry_factor);
      tr.f64(rs.embedding_correction_a);
      tr.f64(rs.embedding_correction_b);
    }
  }

  void event_trace_population(int64_t event, double t) {
    auto& tr = event_trace_;
    tr.i64(event);
    tr.f64(t);
    tr.i32(pool.active_molecule_count());
    tr.i32(static_cast<int32_t>(pool.complexes().size()));
  }

  // Called just before fire_rule on an event the trace wants: the samples
  // that fall due, then the complexes the event's reactants sit in.
  void event_trace_pre(int64_t event, const ReactionMatch& match) {
    auto& tr = event_trace_;
    if (tr.written() == 0) {
      event_trace_null_base_ = null_event_count;
      tr.u8('B');
      event_trace_population(event, current_time);
    }
    if (tr.sample_due()) {
      tr.u8('S');
      event_trace_population(event, current_time);
      for (const auto& rs : rule_states) {
        tr.f64(rs.propensity);
        tr.f64(rs.a_total);
        tr.f64(rs.b_total);
      }
      for (int t = 0; t < static_cast<int>(model.molecule_types.size()); ++t)
        tr.i32(static_cast<int32_t>(pool.molecules_of_type(t).size()));
    }
    if (tr.heavy_due()) {
      tr.u8('H');
      tr.i64(event);
      size_t largest = 0;
      for (const auto& kv : pool.complexes())
        largest = std::max(largest, kv.second.size());
      tr.i32(static_cast<int32_t>(largest));
      for (const auto& rs : rule_states) {
        int ma = 0;
        int mb = 0;
        for (const auto& row : rs.mol_data) {
          ma = std::max(ma, row.count_a);
          mb = std::max(mb, row.count_b);
        }
        tr.i32(ma);
        tr.i32(mb);
      }
    }
    tr.scratch_cx.clear();
    tr.scratch_size.clear();
    for (int const mid : match.mol_ids) {
      if (mid < 0 || mid >= pool.molecule_count() || !pool.molecule(mid).active)
        continue;
      int const cx = pool.complex_of(mid);
      if (std::find(tr.scratch_cx.begin(), tr.scratch_cx.end(), cx) != tr.scratch_cx.end())
        continue;
      tr.scratch_cx.push_back(cx);
      tr.scratch_size.push_back(static_cast<int>(pool.molecules_in_complex(cx).size()));
    }
  }

  // Called just after fire_rule: the complexes the live molecules of the
  // affected set are in now, and the affected set as fire_rule returned it,
  // before any expansion.  The affected set holds every molecule the event
  // changed, plus reactant molecules it did not; those sit in complexes the
  // event read, which the analysis counts as written anyway.  It reads
  // that set, not event_mol_change_epoch, which until issue #216 missed a
  // change past a molecule's 64th component (v21's mRNA has 400).
  void event_trace_post(int64_t event, int rule_idx, const MolSet& affected, bool bond_changed,
                        bool deleted_any) {
    auto& tr = event_trace_;
    tr.scratch_post.clear();
    tr.scratch_aff.assign(affected.begin(), affected.end());
    std::sort(tr.scratch_aff.begin(), tr.scratch_aff.end());
    for (int const mid : tr.scratch_aff) {
      if (mid < 0 || mid >= pool.molecule_count() || !pool.molecule(mid).active)
        continue;
      int const cx = pool.complex_of(mid);
      if (std::find(tr.scratch_post.begin(), tr.scratch_post.end(), cx) == tr.scratch_post.end())
        tr.scratch_post.push_back(cx);
    }
    uint8_t flags = 0;
    if (bond_changed)
      flags |= 1U;
    for (const auto& op : model.rules[rule_idx].operations)
      if (op.type == OpType::AddMolecule) {
        flags |= 2U;
        break;
      }
    if (deleted_any)
      flags |= 4U;
    if ((event_trace_rule_flags_[rule_idx] & 2U) != 0)
      flags |= 8U;
    if ((event_trace_rule_flags_[rule_idx] & 1U) != 0)
      flags |= 16U;

    tr.u8('E');
    tr.i64(event);
    tr.f64(current_time);
    tr.i32(rule_idx);
    tr.u8(flags);
    tr.u16(static_cast<uint16_t>(tr.scratch_cx.size()));
    for (size_t i = 0; i < tr.scratch_cx.size(); ++i) {
      tr.i32(tr.scratch_cx[i]);
      tr.i32(tr.scratch_size[i]);
    }
    tr.u16(static_cast<uint16_t>(tr.scratch_post.size()));
    tr.i32s(tr.scratch_post);
    tr.u32(static_cast<uint32_t>(tr.scratch_aff.size()));
    tr.i32s(tr.scratch_aff);
    tr.count_event();
    if (tr.full())
      event_trace_finish(event + 1);
  }

  void event_trace_finish(int64_t next_event) {
    auto& tr = event_trace_;
    if (!tr.open())
      return;
    tr.u8('Z');
    event_trace_population(next_event, current_time);
    tr.i64(null_event_count - event_trace_null_base_);
    tr.close();
    std::fprintf(stderr, "[event_trace] wrote %lld events to %s\n",
                 static_cast<long long>(tr.written()), tr.path().c_str());
    if (tr.full() && tr.exit_when_full())
      std::_Exit(0); // NOLINT(concurrency-mt-unsafe)
  }

  Result run_ssa(const TimeSpec& ts, const CancelCallback& should_continue = {}) {
    if constexpr (kEventTrace)
      event_trace_open();
    Result result;
    result.observable_names = model.observable_names_ordered;
    result.observable_data.reserve(result.observable_names.size());
    result.function_names = output_function_names;
    result.function_data.reserve(result.function_names.size());

    // Cooperative cancellation: poll `should_continue` every
    // kCancelCheckStride SSA events.  Stride is a power of two so the test
    // compiles to a single AND + branch — see BNGsim's own SSA wrapper for
    // the same idiom.  Hoist the validity check out of the loop so the
    // common no-callback case pays only one extra branch per stride.
    constexpr int64_t kCancelCheckStride = 1024;
    const bool has_cancel_cb = static_cast<bool>(should_continue);

    auto record_time_point = [&result](double t, const std::vector<double>& values) {
      assert(values.size() == result.observable_names.size());
      if (result.observable_data.empty())
        result.observable_data.resize(values.size());
      result.time.push_back(t);
      for (std::size_t i = 0; i < values.size(); ++i)
        result.observable_data[i].push_back(values[i]);
    };

    // Append the global-function values at sample time `t` as one more
    // column-major row.  Called from record_at immediately after
    // record_time_point so it settles functions against the same refreshed
    // obs_values that the observable row was built from; it deliberately
    // does NOT touch result.time (record_time_point owns that).
    //
    // The clock reads `t`, not the time of the last event before it (issue
    // #86): the pool a sample records is the one that event left, but the
    // sample is taken at `t`, and a function of `time` has to say so.  It
    // used to report the event's time, so `clock() = time()` read 0 at every
    // sample of a run that had not fired yet.
    auto record_function_point = [&result, this](double t) {
      if (output_function_indices.empty())
        return; // no global functions → nothing to record (common case)
      double const t_event = current_time;
      current_time = t;
      std::vector<double> const fvals = compute_function_values();
      current_time = t_event;
      ++eval_vars_gen; // the clock moved back → invalidate cached eval_vars_flat
      if (result.function_data.empty())
        result.function_data.resize(fvals.size());
      for (std::size_t i = 0; i < fvals.size(); ++i)
        result.function_data[i].push_back(fvals[i]);
    };

    // The call's events go on an elapsed clock from 0 here (issue #110; see
    // set_elapsed).  The clock stands at t_end once the call is over.
    clock_origin = current_time;
    clock_elapsed = 0.0;
    double const t_end_el = ts.t_end - clock_origin;
    auto stop_at_t_end = [&]() {
      clock_elapsed = t_end_el;
      current_time = ts.t_end; // exact, where origin + t_end_el may be an ulp off
      ++eval_vars_gen;         // time moved → invalidate cached eval_vars_flat
    };

    // Compute sample times.  An explicit `ts.sample_times` list (issue #16)
    // overrides the uniform grid entirely; the recorder below walks a generic
    // sorted vector either way, so only the construction of `sample_times`
    // changes here.  `sample_times` are the labels, on the model's clock;
    // `sample_at` places each on the elapsed clock.  A grid point is placed
    // at i*dt from t_start, so a late t_start samples the same instants as
    // an early one even where its labels cannot tell them apart.
    std::vector<double> sample_times;
    std::vector<double> sample_at;
    if (!ts.sample_times.empty()) {
      // Honor the caller's exact output instants (e.g. an experimental
      // dataset's time points).  The recorder advances a single cursor and
      // never looks back, so the list must be sorted ascending — validate and
      // throw rather than silently dropping or mis-ordering samples.  A NaN
      // passes any ordering test and then stalls the cursor, so every later
      // sample recorded the final state; it is refused on its own.
      for (std::size_t i = 0; i < ts.sample_times.size(); ++i) {
        if (std::isnan(ts.sample_times[i]))
          throw std::runtime_error("TimeSpec::sample_times must not contain NaN");
        if (i > 0 && ts.sample_times[i] < ts.sample_times[i - 1])
          throw std::runtime_error("TimeSpec::sample_times must be sorted in "
                                   "ascending order");
      }
      sample_times = ts.sample_times;
      for (double const t : sample_times)
        sample_at.push_back(t - clock_origin);
    } else if (ts.n_points > 0) {
      double const dt = (ts.t_end - ts.t_start) / ts.n_points;
      double const start_el = ts.t_start - clock_origin;
      for (int i = 0; i <= ts.n_points; ++i) {
        sample_times.push_back(ts.t_start + (i * dt));
        sample_at.push_back(start_el + (i * dt));
      }
    } else {
      sample_times.push_back(ts.t_start);
      sample_times.push_back(ts.t_end);
      sample_at.push_back(ts.t_start - clock_origin);
      sample_at.push_back(t_end_el);
    }

    int next_sample = 0;

    // Tolerance for "is this sample at the current logical time?" The
    // historical absolute 1e-15 was wrong-scale at extreme `t_end`:
    // a t_end of 1e6 has FP grid spacing ≈ 1.16e-10 between adjacent
    // doubles, so 1e-15 is below the resolution of `current_time` and
    // a sample exactly at t_end could miss its bucket.  Use a relative
    // tolerance (1e-12 * span) so the check tracks the representable
    // spacing of the time grid at any scale.  It has no absolute floor: one
    // of 1e-15 put every sample of a run that short at the seed state
    // (issue #225).  The grid is the elapsed clock's, so the span is the
    // call's, not |t_end|: from t_start = 1e13, 1e-12 * |t_end| is 10 time
    // units, and a sample at t_start + 2 recorded the seed state (issue
    // #110).  Computed once outside the SSA loop because t_end doesn't
    // change mid-run.
    const double t_eps = 1e-12 * std::fabs(t_end_el);

    // RM_PRINT_TIMING asks for the timing report at the end of the call.
    // getenv is read once via a function-local static; no concurrent
    // access surface even under multi-threaded callers.
    static const bool print_timing = []() {
      const char* v = std::getenv("RM_PRINT_TIMING"); // NOLINT(concurrency-mt-unsafe)
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    // The phase timers read the clock five times an event, 5 to 7% of a run
    // whose events are cheap, so they run only when something prints them:
    // that report, or the dev-profile ones.  Otherwise every phase reads 0.
    const bool time_phases = print_timing || kDevProfilesEnabled;
    auto phase_now = [time_phases]() {
      return time_phases ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
    };

    auto wall_t0 = std::chrono::steady_clock::now();

    // Record initial state if needed
    auto record_at = [&](double t) {
      auto rec_t0 = phase_now();
      if constexpr (kRecordAtProfile) {
        rap_profile_.calls++;
        rap_profile_.inside_record_at = true;
        auto co_t0 = std::chrono::steady_clock::now();
        refresh_observables_for_sample();
        auto co_t1 = std::chrono::steady_clock::now();
        rap_profile_.inside_record_at = false;
        rap_profile_.compute_obs_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(co_t1 - co_t0).count();
        record_time_point(t, obs_values);
        auto rec_t1 = std::chrono::steady_clock::now();
        rap_profile_.record_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(rec_t1 - co_t1).count();
      } else {
        refresh_observables_for_sample();
        record_time_point(t, obs_values);
      }
      record_function_point(t);
      timing_record += std::chrono::duration<double>(phase_now() - rec_t0).count();
    };

    // Record samples up to current time
    while (next_sample < static_cast<int>(sample_times.size()) &&
           sample_at[next_sample] <= clock_elapsed + t_eps) {
      record_at(sample_times[next_sample]);
      ++next_sample;
    }

    // Clock-driven propensities (issue #86): no integration panel longer
    // than a thousandth of this call's horizon.  A stretch where the rate
    // reads 0 at every node has no error to measure, and a step left to
    // grow unchecked would walk over a pulse between two nodes.  The cap
    // bounds that rather than removing it: a pulse narrower than the widest
    // node gap, about a third of a panel, can still fall between nodes.
    // bngsim caps its panels the same way.
    //
    // It also makes a call cost some thousand panels however short it is, so
    // a session cut into many calls paid that many times over (issue #222).
    // Shortening a call is how a caller resolves a narrow pulse, so the cap
    // stays by default.  It goes where every one of these rates moves along a
    // line, which has nothing between two nodes: a panel integrates it exactly
    // at any length, and one that crosses into negative rates ends at one.
    // And max_clock_step, if set, takes its place.
    if (!clock_rules.empty()) {
      if (clock_rules_affine)
        clock_hmax = t_end_el;
      else
        clock_hmax = max_clock_step > 0 ? max_clock_step : t_end_el / 1000.0;
      clock_h = clock_hmax;
    }

    // Main SSA loop
    while (clock_elapsed < t_end_el) {
      // Cooperative cancellation: between-event safe point.  Throwing
      // before any state advances this iteration means the session is
      // left at the last completed event's time/pool state — safe to
      // discard via destroy_session() or to resume via another
      // run/simulate call.  The stride mask keeps overhead negligible
      // (~1024 events between checks); event_count starts at 0 so the
      // first iteration honors a callback that's already requesting
      // cancellation.
      if (has_cancel_cb && (event_count & (kCancelCheckStride - 1)) == 0 && !should_continue())
        throw Cancelled();

      // total_propensity is delta-updated by set_rule_propensity at every
      // rs.propensity write; periodically re-baseline to flush accumulated
      // FP drift (per-event delta sums + and - cancelations slowly bias the
      // running total relative to a fresh sum), and sooner if the drift that
      // has accumulated could be more than a sliver of the total, which
      // happens when the total falls far below what it held since the last
      // re-baseline (issue #150).
      if (++events_since_propensity_rebaseline >= kPropensityRebaselineInterval ||
          propensity_drift_may_exceed_tolerance())
        recompute_total_propensity();

      // Zero total propensity is absorbing only when nothing can move
      // without an event.  A rate that reads the clock can (issue #86):
      // `k*time()` is 0 at t = 0 and positive after, and the clocked search
      // below walks such a stretch to where its hazard picks up.
      if (total_propensity <= 0 && clock_rules.empty()) {
        // Defensive re-baseline: a long sequence of +/- updates can drive
        // the running total to zero through FP cancellation while real
        // propensity remains positive.  Re-sum and re-check before
        // declaring the absorbing state.
        recompute_total_propensity();
        if (total_propensity <= 0) {
          // Absorbing state — record remaining samples at current values.
          // Nothing happens before t_end, so the clock goes there, as it
          // does when a draw outlasts the call.  It used to stay at the last
          // event, and a session's next simulate() from t_end was refused
          // for starting after the session's time.
          while (next_sample < static_cast<int>(sample_times.size())) {
            record_at(sample_times[next_sample]);
            ++next_sample;
          }
          stop_at_t_end();
          break;
        }
      }

      // Sample time to next reaction.  A draw that lands past t_end is
      // spent, not rolled back; see the overshoot branch below.
      double u1 = uniform();
      while (u1 == 0.0)
        u1 = uniform(); // avoid log(0)
      double next_time;
      if (clock_rules.empty()) {
        next_time = clock_elapsed + (-std::log(u1) / total_propensity);
      } else {
        // The same Exp(1) draw, spent against the integrated hazard instead
        // of the one held at this instant.  The search leaves the clock at
        // next_time, or at t_end when the draw outlasts the run, with the
        // clock-driven rules evaluated there; the running total took a
        // delta per evaluation, so re-sum it for the selection below.
        next_time = next_clocked_event_time(-std::log(u1), t_end_el);
        recompute_total_propensity();
      }

      // Record samples before this reaction
      while (next_sample < static_cast<int>(sample_times.size()) &&
             sample_at[next_sample] <= next_time) {
        record_at(sample_times[next_sample]);
        ++next_sample;
      }

      if (next_time > t_end_el) {
        // The draw outlasts the call, and it is spent: the next call takes a
        // fresh one from t_end.  That is exact because the pool and the
        // clock at t_end are the whole state and the waiting time has no
        // memory, for a rate that reads time() as much as for a constant
        // one, since the next search integrates the hazard from t_end.
        // Rolling the RNG back to redraw this value instead reused a draw
        // already known to outlast the hazard up to t_end, so a session
        // advanced in calls shorter than its waiting times all but stopped
        // firing (issue #89).  The RNG is left past the draw, which is the
        // state save_state writes, so a continuation in process and one
        // from a saved state still take the same next number.
        stop_at_t_end();
        break;
      }

      set_elapsed(next_time);

      // Select reaction
      double const u2 = uniform() * total_propensity;
      double cum = 0;
      int selected = -1;
      for (int ri = 0; ri < static_cast<int>(rule_states.size()); ++ri) {
        cum += rule_states[ri].propensity;
        if (u2 < cum) {
          selected = ri;
          break;
        }
      }
      if (selected < 0) {
        // Fallthrough: the cumulative scan sum drifted below
        // total_propensity (delta-updated) by FP roundoff and the draw
        // landed in the gap.  The previous fallback "pick the last rule"
        // could land on a propensity-zero rule and waste an event (or
        // worse, fire a degenerate rule with zero propensity if its
        // selection logic happened to return a valid match).  Walk the
        // rule list backwards and pick the last rule with positive
        // propensity — that is the rule the small-FP draw would have
        // selected with infinite-precision arithmetic.
        for (int ri = static_cast<int>(rule_states.size()) - 1; ri >= 0; --ri) {
          if (rule_states[ri].propensity > 0) {
            selected = ri;
            break;
          }
        }
        // No active rule at all — the earlier total_propensity <= 0
        // guard above should have caught this, so reaching here means
        // the running total has positive bookkeeping but every per-rule
        // propensity is 0.  Force a re-baseline + abort the event loop
        // on the next iteration rather than dereferencing an invalid
        // selection.
        if (selected < 0) {
          recompute_total_propensity();
          continue;
        }
      }

      // Select reactants and fire
      auto t0 = phase_now();
      auto match = select_reactants(selected);
      auto t1 = phase_now();
      if (match.mol_ids.empty() && model.rules[selected].molecularity > 0) {
        timing_sample += std::chrono::duration<double>(t1 - t0).count();
        ++null_event_count;
        continue; // null event for non-synthesis rule
      }

      // Exclude/include reactant/product constraints
      if (!model.rules[selected].constraints.empty() &&
          !check_constraints(model.rules[selected], match)) {
        timing_sample += std::chrono::duration<double>(t1 - t0).count();
        ++null_event_count;
        continue;
      }

      // Product molecularity check (issue #102): a bond the rule deletes
      // between molecules its map sends into different product patterns must
      // leave them in different complexes.  If they remain connected through
      // another path (e.g., a ring bond), the `+` between products cannot be
      // satisfied, so reject as null.  BNG2 makes this test whatever the
      // number of reactant patterns; RM used to make it for one only, bond
      // by bond, and on every deleted bond of a rule with several product
      // patterns, mapped apart or not.
      //
      // This enforces the RHS-`+` half of strict BNGL semantics.  NFsim's
      // `-bscb` blocks same-complex binding but does not always make this
      // test (RuleWorld/nfsim#61).
      if (!products_stay_apart(model.rules[selected], match, selected)) {
        timing_sample += std::chrono::duration<double>(t1 - t0).count();
        ++null_event_count;
        continue;
      }

      // ensureConnected check: for DeleteBond operations with
      // ensure_connected=true, the bond break may only fire if the
      // two molecules remain connected through another path.
      // This encodes the `.` (same-complex) product constraint from BNGL.
      //
      // Must consider the NET effect of ALL bond operations: bonds removed
      // by DeleteBond AND bonds added by AddBond.  A rule like
      //   P(f!1).F(f!1,next!2).F(prev!2,f) -> P(f!3).F(f,next!2).F(prev!2,f!3)
      // deletes P-F0 but adds P-F1, keeping the complex connected.
      {
        bool has_ensure_connected = false;
        auto& rule = model.rules[selected];
        for (auto& op : rule.operations)
          if (op.type == OpType::DeleteBond && op.ensure_connected) {
            has_ensure_connected = true;
            break;
          }

        if (has_ensure_connected) {
          // Collect deleted bond edges (as comp_id pairs)
          std::set<std::pair<int, int>> deleted_edges;
          for (auto& op : rule.operations) {
            if (op.type != OpType::DeleteBond)
              continue;
            if (op.comp_flat_a < 0 || op.comp_flat_a >= static_cast<int>(match.comp_ids.size()))
              continue;
            int const ca = match.comp_ids[op.comp_flat_a];
            if (ca < 0)
              continue;
            int const cb = pool.component(ca).bond_partner;
            if (cb < 0)
              continue;
            deleted_edges.insert({std::min(ca, cb), std::max(ca, cb)});
          }

          // Collect added bond edges (as mol_id pairs, for existing molecules)
          std::set<std::pair<int, int>> added_mol_edges;
          for (auto& op : rule.operations) {
            if (op.type != OpType::AddBond)
              continue;
            // Only consider bonds between existing reactant molecules
            if (op.product_mol_a >= 0 || op.product_mol_b >= 0)
              continue;
            if (op.comp_flat_a < 0 || op.comp_flat_b < 0)
              continue;
            if (op.comp_flat_a >= static_cast<int>(match.comp_ids.size()) ||
                op.comp_flat_b >= static_cast<int>(match.comp_ids.size()))
              continue;
            int const ca = match.comp_ids[op.comp_flat_a];
            int const cb = match.comp_ids[op.comp_flat_b];
            if (ca < 0 || cb < 0)
              continue;
            int const ma = pool.mol_of_comp(ca);
            int const mb = pool.mol_of_comp(cb);
            if (ma != mb)
              added_mol_edges.insert({std::min(ma, mb), std::max(ma, mb)});
          }

          // For each ensureConnected DeleteBond, check connectivity considering
          // all deletions and additions.
          bool reject = false;
          for (auto& op : rule.operations) {
            if (op.type != OpType::DeleteBond || !op.ensure_connected)
              continue;
            if (op.comp_flat_a < 0 || op.comp_flat_a >= static_cast<int>(match.comp_ids.size()))
              continue;
            int const comp_a = match.comp_ids[op.comp_flat_a];
            if (comp_a < 0)
              continue;
            int const partner = pool.component(comp_a).bond_partner;
            if (partner < 0)
              continue;
            int const mol_a = pool.mol_of_comp(comp_a);
            int const mol_b = pool.mol_of_comp(partner);
            if (mol_a == mol_b)
              continue; // self-bond: always connected

            // BFS from mol_a, excluding all deleted bond edges and
            // including all added bond edges.
            std::unordered_set<int> visited;
            std::queue<int> q;
            visited.insert(mol_a);
            q.push(mol_a);
            bool found_b = false;
            while (!q.empty() && !found_b) {
              int const cur = q.front();
              q.pop();
              auto& mol = pool.molecule(cur);
              // Traverse existing bonds (minus deleted ones)
              for (int const cid : mol.comp_ids) {
                int const p = pool.component(cid).bond_partner;
                if (p < 0)
                  continue;
                // Skip if this bond is being deleted
                int const lo = std::min(cid, p), hi = std::max(cid, p);
                if (deleted_edges.count({lo, hi}))
                  continue;
                int const nb = pool.mol_of_comp(p);
                if (nb == mol_b) {
                  found_b = true;
                  break;
                }
                if (!visited.count(nb)) {
                  visited.insert(nb);
                  q.push(nb);
                }
              }
              if (found_b)
                break;
              // Traverse added bond edges
              for (auto& ae : added_mol_edges) {
                int nb = -1;
                if (ae.first == cur)
                  nb = ae.second;
                else if (ae.second == cur)
                  nb = ae.first;
                else
                  continue;
                if (nb == mol_b) {
                  found_b = true;
                  break;
                }
                if (!visited.count(nb)) {
                  visited.insert(nb);
                  q.push(nb);
                }
              }
            }
            if (!found_b) {
              reject = true;
              break;
            }
          }
          if (reject) {
            timing_sample += std::chrono::duration<double>(t1 - t0).count();
            ++null_event_count;
            continue;
          }
        }
      }

      // The shapes the checks above cannot decide (Rule::checks_product_split):
      // a molecule deleted out of a complex, with or without DeleteMolecules,
      // and a reactant pattern its own bonds do not hold together or its
      // deleted bonds cut into three or more pieces.  Without the keyword
      // `C(x!1,y!2).D(x!1) -> D(x)` does not fire on a C that also holds an
      // E, deleting it would leave the D and the E apart (#97); with it,
      // `A(b!1).B(a!1,c!2).C(b!2) -> A(b) + C(b)` does not fire on a ring
      // that keeps A and C together (#104).  The propensity counts these
      // draws, so rejecting them as null events realizes BNG2's rate exactly.
      if (model.rules[selected].checks_product_split &&
          !products_split_as_written(model.rules[selected], match)) {
        timing_sample += std::chrono::duration<double>(t1 - t0).count();
        ++null_event_count;
        continue;
      }

      // An Arrhenius rule on the exact path (issue #109) was drawn against
      // weights that bound its rate; keeping the firing with probability
      // rate / bound leaves it firing at the rate BNG2 counts for it.
      if (model.rules[selected].rate_law.arrhenius && !arrhenius_accepts(selected, match)) {
        timing_sample += std::chrono::duration<double>(t1 - t0).count();
        ++null_event_count;
        continue;
      }

      bool trace_event = false;
      if constexpr (kEventTrace) {
        trace_event = event_trace_.wants(event_count, current_time);
        if (trace_event)
          event_trace_pre(event_count, match);
      }

      auto& fire_result = fire_rule(selected, match);
      auto& affected = fire_result.affected;

      if constexpr (kEventTrace) {
        if (trace_event)
          event_trace_post(event_count, selected, affected, fire_result.bond_changed,
                           !fire_result.deleted.empty());
      }

      // Undo this event's effect on any Fixed-species populations
      // (BNG2 ODE semantics: d/dt = 0 for Fixed species).  Must run
      // BEFORE complex-expansion + incremental_update so created/
      // destroyed singletons are included in this event's affected set.
      if (!model.fixed_species.empty())
        replenish_fixed_species(affected, fire_result.deleted);

      // Expand affected_mols to full complexes for rules with disjoint
      // multi-mol patterns (e.g. L(r).R(l) ring closure).  Needed when
      // complex membership changed (bond add/remove), and when the event
      // changed a component cx_state_mask_ flags (issue #216):
      // `E(s~1).E(s~0)` at one E reads every other E of the complex, beyond
      // the max_pattern_depth the BFS above walks.
      if (any_needs_complex_expansion_ &&
          (fire_result.bond_changed || event_changed_flagged(affected, cx_state_mask_))) {
        bool cx_prof_sampled = false;
        std::chrono::steady_clock::time_point cx_prof_t0;
        if constexpr (kFireRuleProfile) {
          fire_profile_.cx_exp_fires++;
          cx_prof_sampled = (fire_profile_.cx_exp_fires % kFireRuleProfileSampleEvery) == 0;
          if (cx_prof_sampled) {
            fire_profile_.cx_exp_sampled++;
            cx_prof_t0 = std::chrono::steady_clock::now();
          }
        }
        whole_complexes(affected, event_complexes_);
        std::swap(affected, event_complexes_);
        if constexpr (kFireRuleProfile) {
          if (cx_prof_sampled) {
            auto cx_prof_t1 = std::chrono::steady_clock::now();
            fire_profile_.cx_exp_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(cx_prof_t1 - cx_prof_t0)
                    .count();
          }
        }
      }

      ++rule_fire_counts[selected];
      auto t2 = phase_now();

      // Update rate-dependent observables BEFORE recomputing propensities,
      // so dynamic rate laws see the post-event observable values.
      // Tracked obs (Molecules per-mid delta + Species dirty-cx) are
      // maintained by incremental_update_observables; Molecules
      // obs_values is kept fresh; Species obs_values stays stale
      // between events but its contribs drive any later flush.
      // Whatever is left in rate_dep_obs_indices — an observable of
      // neither type, or one whose patterns have no molecule to seed
      // on — is full-walked here every event.
      if (use_incremental_obs)
        incremental_update_observables(affected, fire_result.deleted, fire_result.bond_changed);
      // Settle the Species-tracked obs a rate law reads (issue #79).
      // The flush is O(complexes this event dirtied), against the O(pool)
      // full walk compute_rate_dependent_observables would otherwise do
      // here on every single event.
      if (species_incr_rate_dep)
        flush_species_incr_observables(/*rate_dep_only=*/true);
      if (!rate_dep_obs_indices.empty())
        compute_rate_dependent_observables();
      auto t3 = phase_now();

      // Incremental update (recomputes propensities using fresh observables)
      incremental_update(affected, fire_result.deleted);
      auto t4 = phase_now();
      if constexpr (kDeletedRowSelfCheck)
        audit_deleted_rows(fire_result.deleted, selected);

      timing_sample += std::chrono::duration<double>(t1 - t0).count();
      timing_fire += std::chrono::duration<double>(t2 - t1).count();
      timing_obs += std::chrono::duration<double>(t3 - t2).count();
      timing_update += std::chrono::duration<double>(t4 - t3).count();

      ++event_count;
      if constexpr (kRecountAudit) {
        if (recount_audit_cadence_.due(event_count)) {
          audit_rule_state("after an event");
          audit_observable_state("after an event");
        }
      }

      // Molecule limit check.  Last, because the event that passed the limit
      // is not rolled back and a session may go on from here: the trailing
      // sample rows need its observables, and the next call its rule counts
      // (issue #243).
      if (molecule_limit > 0 && pool.active_molecule_count() > molecule_limit)
        break;
    }

    // Record remaining samples
    while (next_sample < static_cast<int>(sample_times.size())) {
      record_at(sample_times[next_sample]);
      ++next_sample;
    }

    if constexpr (kEventTrace) {
      if (event_trace_.open() && event_trace_.started())
        event_trace_finish(event_count);
    }

    timing_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();

    if constexpr (kRecountAudit) {
      // A call of no length leaves the clock-driven rules as the call before
      // priced them, which can be an ulp short of this call's clock.
      bool const priced = t_end_el > 0 || clock_rules.empty();
      if (priced)
        audit_rule_state("at the end of the run");
      audit_observable_state("at the end of the run");
    }

    // Diagnostic stderr blocks (per-phase timing + per-rule fire counts) are
    // off by default — embedders and CLI users want a quiet stderr.  Set
    // RM_PRINT_TIMING=1 in the environment to re-enable; the harness
    // scripts that parse `events=N` / `total=Xs` from rm_driver's stderr
    // do this themselves.  RM_PRINT_TABLES is the second, separate gate,
    // below: it costs wall time and this one is read by the wall-time
    // harnesses.
    if (print_timing) {
      // `total` sums the five per-phase buckets; `wall` is the true wall
      // clock for the SSA loop; `unaccounted` fills the gap (outer-loop
      // overhead + anything not covered by a phase timer).
      double const total_time =
          timing_sample + timing_fire + timing_obs + timing_update + timing_record;
      if (total_time > 0 || timing_wall > 0) {
        double const denom = total_time > 0 ? total_time : timing_wall;
        fprintf(stderr, "[RM timing] events=%lld  null=%lld  total=%.3fs  wall=%.3fs\n",
                static_cast<long long>(event_count), static_cast<long long>(null_event_count),
                total_time, timing_wall);
        fprintf(stderr, "  select_reactants: %.3fs (%.1f%%)\n", timing_sample,
                100.0 * timing_sample / denom);
        fprintf(stderr, "  fire_rule:        %.3fs (%.1f%%)\n", timing_fire,
                100.0 * timing_fire / denom);
        fprintf(stderr, "  observables:      %.3fs (%.1f%%)\n", timing_obs,
                100.0 * timing_obs / denom);
        fprintf(stderr, "  incr_update:      %.3fs (%.1f%%)\n", timing_update,
                100.0 * timing_update / denom);
        fprintf(stderr, "  record_at:        %.3fs (%.1f%%)\n", timing_record,
                100.0 * timing_record / denom);
        double const unaccounted = timing_wall - total_time;
        if (unaccounted > 0.0005 * timing_wall) { // only show if > 0.05%
          fprintf(stderr, "  unaccounted:      %.3fs (%.1f%%)\n", unaccounted,
                  100.0 * unaccounted / timing_wall);
        }
      }

      recount_audit_cadence_.report();

      // Per-rule fire counts and final propensities.
      int const n_rules = static_cast<int>(model.rules.size());
      fprintf(stderr, "[RM per-rule] fire_counts and final propensities:\n");
      for (int ri = 0; ri < n_rules; ++ri) {
        auto& rule = model.rules[ri];
        auto& rs = rule_states[ri];
        fprintf(stderr, "  %s (%s): fires=%llu  propensity=%.6g  a_total=%.6g", rule.id.c_str(),
                rule.name.c_str(), static_cast<unsigned long long>(rule_fire_counts[ri]),
                rs.propensity, rs.a_total);
        // Only a rule that prices its instances one by one has a count to
        // show, so every other line reads as it always has.
        if (rs.has_local_rates || rule_local_rate_evals[ri] != 0)
          fprintf(stderr, "  local_rate_evals=%llu",
                  static_cast<unsigned long long>(rule_local_rate_evals[ri]));
        fprintf(stderr, "\n");
      }
    }

    // Per-rule side-table residency (issue #71).  Its own gate, not
    // RM_PRINT_TIMING's: `rule_table_reach` walks each rule's seed-type
    // populations, which is a sizeable fraction of a second on a model with
    // a couple of hundred rules over a large arena, and RM_PRINT_TIMING is
    // what the timing harnesses set on every replicate.  A memory question
    // should not put its cost on a wall-clock measurement.
    static const bool kPrintTables = []() {
      const char* v = std::getenv("RM_PRINT_TABLES"); // NOLINT(concurrency-mt-unsafe)
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();

    if (kPrintTables) {
      // See RuleTableBytes for what is counted and why it is `size()`.  One
      // line per rule that holds a table -- a rule with no reactant seed
      // molecule holds none at all (#68) and would otherwise be a line of
      // zeroes -- and a model total, which is the number the sizing question
      // turns on.
      //
      // `reach_bytes` is the same total with every table cut to the highest
      // live id its rule can index, which is what sizing by the seed types'
      // high-water mark would cost.  The gap between it and `bytes` is what
      // that shortcut would buy on this model; see rule_table_reach for why
      // it is not obviously anything.
      //
      // Bytes are exact so a sweep can do arithmetic on them; the MB
      // rendering on the summary is for reading.
      int const n_rules = static_cast<int>(model.rules.size());
      struct Row {
        int rule_index;
        int reach;
        RuleTableBytes held;
      };
      std::vector<Row> rows;
      RuleTableBytes model_tables;
      RuleTableBytes model_reach;
      for (int ri = 0; ri < n_rules; ++ri) {
        RuleTableBytes const tb = rule_table_bytes(rule_states[ri]);
        if (tb.total() == 0)
          continue;
        int const reach = rule_table_reach(pool, model.rules[ri], rule_states[ri]);
        RuleTableBytes const rb =
            rule_table_bytes(rule_states[ri], static_cast<std::size_t>(reach));
        model_tables.mol += tb.mol;
        model_tables.sampler += tb.sampler;
        model_reach.mol += rb.mol;
        model_reach.sampler += rb.sampler;
        rows.push_back(Row{ri, reach, tb});
      }
      fprintf(stderr,
              "[RM tables] arena=%d rules=%d tabled=%d bytes=%llu (%.1f MB) mol=%llu "
              "sampler=%llu reach_bytes=%llu\n",
              pool.molecule_count(), n_rules, static_cast<int>(rows.size()),
              static_cast<unsigned long long>(model_tables.total()),
              static_cast<double>(model_tables.total()) / (1024.0 * 1024.0),
              static_cast<unsigned long long>(model_tables.mol),
              static_cast<unsigned long long>(model_tables.sampler),
              static_cast<unsigned long long>(model_reach.total()));
      for (const auto& row : rows) {
        fprintf(stderr, "  %s (%s): rows=%llu reach=%d mol=%llu sampler=%llu\n",
                model.rules[row.rule_index].id.c_str(), model.rules[row.rule_index].name.c_str(),
                static_cast<unsigned long long>(row.held.rows), row.reach,
                static_cast<unsigned long long>(row.held.mol),
                static_cast<unsigned long long>(row.held.sampler));
      }
    }

    // Dev-profile end-of-run reports (gated by build-time RM_DEV_PROFILES
    // master macro; dead-stripped in default builds).
    if constexpr (kFireRuleProfile)
      report_fire_rule(fire_profile_, timing_fire);

    if constexpr (kRemoveBondProfile)
      report_remove_bond(pool.remove_profile());

    if constexpr (kIncrUpdateProfile)
      report_incr_update(incr_profile_, timing_update);

    if constexpr (kRecordAtProfile)
      report_record_at(rap_profile_, timing_record, use_incremental_obs);

    if constexpr (kObsIncrProfile)
      report_obs_incr(obs_incr_profile_, timing_obs, incr_tracked_obs_indices);

    if constexpr (kCountMultiProfile)
      report_count_multi(cm_profile_);

    if constexpr (kCmmFcProfile)
      report_cmm_fc(cmm_fc_profile_, cm_profile_);

    if constexpr (kSelectReactantsProfile)
      report_select_reactants(sr_profile_, timing_sample);

    if constexpr (kExprEvalProfile)
      report_expr_eval(expr_eval_profile_, timing_wall);

    result.event_count = event_count;
    return result;
  }
};

// ===========================================================================
// Engine public interface
// ===========================================================================

Engine::Engine(const Model& model, uint64_t seed, int molecule_limit, double max_clock_step)
    : impl_(std::make_unique<Impl>(model, seed, molecule_limit, max_clock_step)) {}

Engine::~Engine() = default;

// ===========================================================================
// Species enumeration (issue #9 §2 — `.species` output)
// ===========================================================================

namespace {

// extract_complex — the sole bridge from engine pool internals to the
// canonical labeler (plan §4).  Builds a canonical::ComplexGraph for one
// connected complex, given the molecule ids it contains.  Component
// states are rendered to their BNGL state-name strings; an unbonded or
// stateless component carries "" (no `~state`).
canonical::ComplexGraph extract_complex(const AgentPool& pool, const Model& model,
                                        const std::vector<int>& mol_ids) {
  canonical::ComplexGraph g;
  // global component id -> (graph molecule index, local component index)
  std::unordered_map<int, std::pair<int, int>> comp_loc;
  for (int const mid : mol_ids) {
    const auto& mol = pool.molecule(mid);
    const auto& mtype = model.molecule_types[mol.type_index];
    int const gmol = g.molecule_count();
    std::vector<std::pair<std::string, std::string>> comps;
    comps.reserve(mol.comp_ids.size());
    for (int li = 0; li < static_cast<int>(mol.comp_ids.size()); ++li) {
      int const cid = mol.comp_ids[li];
      const auto& ctype = mtype.components[li];
      int const si = pool.component(cid).state_index;
      std::string state;
      if (si >= 0 && si < static_cast<int>(ctype.allowed_states.size()))
        state = ctype.allowed_states[si];
      comps.emplace_back(ctype.name, state);
      comp_loc.emplace(cid, std::pair<int, int>{gmol, li});
    }
    g.add_molecule(mtype.name, comps);
  }
  // One graph edge per bond.  bond_partner is a global component id;
  // emit each bond once, from its lower-id endpoint.  Both endpoints are
  // in this complex, so comp_loc always resolves.
  for (int const mid : mol_ids) {
    for (int const cid : pool.molecule(mid).comp_ids) {
      int const partner = pool.component(cid).bond_partner;
      if (partner > cid) {
        const auto& a = comp_loc.at(cid);
        const auto& b = comp_loc.at(partner);
        g.add_bond(a.first, a.second, b.first, b.second);
      }
    }
  }
  return g;
}

// Build a ComplexGraph straight from a parsed species Pattern (issue #9
// §1) — the parse-side analogue of extract_complex.  `pat` is an exact,
// fully-specified species from parse_species_pattern, so each pattern
// molecule carries every component (once) with a concrete state, and
// pat.bonds gives the edges by flat component index.  The graph is
// isomorphic to the one extract_complex builds for the same physical
// species, so canonical_label yields the same string — that is what
// makes pattern-keyed species_count a byte-equal lookup.
//
// Components are placed in molecule-type DECLARATION order (by
// comp_type_index), exactly as extract_complex feeds the pool's
// components.  canonical_label preserves the input's component-name
// slot layout (canonical.cpp §3.3 "component-order contract"), so a
// pattern listed in a non-canonical component order — e.g. "X(p~0,y)"
// for the canonical "X(y,p~0)" — must be reordered here, or it yields a
// different label and silently matches nothing while the add path
// (instantiate_pattern_complex, which already keys by comp_type_index)
// does match.  That divergence was issue #13.
canonical::ComplexGraph pattern_to_complex_graph(const Pattern& pat) {
  canonical::ComplexGraph g;
  for (const auto& pm : pat.molecules) {
    // Slot i carries the molecule type's i-th declared component.  The
    // pattern is fully specified (every type component listed exactly
    // once), so comp_type_index is a bijection onto [0, n) and every
    // slot is filled.
    std::vector<std::pair<std::string, std::string>> comps(pm.components.size());
    for (const auto& pc : pm.components)
      comps[pc.comp_type_index] = {pc.name, pc.required_state}; // "" if stateless
    g.add_molecule(pm.type_name, comps);
  }
  // pat.bonds endpoints are flat indices in the pattern's *listed* order;
  // map each back to (molecule index, declaration-order local index) so
  // the bond lands on the reordered component above.
  const auto flat_to_loc = [&pat](int flat) -> std::pair<int, int> {
    int acc = 0;
    for (int mi = 0; mi < static_cast<int>(pat.molecules.size()); ++mi) {
      const auto& mol = pat.molecules[mi];
      const int n = static_cast<int>(mol.components.size());
      if (flat < acc + n)
        return {mi, mol.components[flat - acc].comp_type_index};
      acc += n;
    }
    throw std::runtime_error("pattern_to_complex_graph: flat-index overflow");
  };
  for (const auto& b : pat.bonds) {
    const auto a = flat_to_loc(b.comp_flat_a);
    const auto c = flat_to_loc(b.comp_flat_b);
    g.add_bond(a.first, a.second, c.first, c.second);
  }
  return g;
}

} // namespace

void Engine::initialize(double t_start) {
  // The seed state sits at `t_start` (issue #98).  The clock is set first:
  // init_rule_states evaluates every rate law, and one that reads time()
  // must start from its value at t_start, as load_state's does from the
  // saved time.
  if (!std::isfinite(t_start)) {
    std::ostringstream msg;
    msg << "initialize: t_start must be finite, got " << t_start;
    throw std::runtime_error(msg.str());
  }
  impl_->current_time = t_start;
  ++impl_->eval_vars_gen; // time moved → invalidate cached eval_vars_flat
  impl_->init_species();
  // Tracker first.  Building its tables costs exactly the per-molecule
  // embedding counts an observable full-walk costs, so seeding
  // obs_values out of them (seed_tracked_obs_values) lets the walk below
  // skip every tracked observable rather than repeat the work — half of
  // session build on a million-molecule pool (issue #65).  The tracker
  // reads only the model and the pool, so it does not care that the
  // other two steps have not run yet.
  impl_->init_incremental_observables();
  // Still before init_rule_states, which reads obs_values for Function
  // rate laws — but now only for the observables the tracker does not
  // keep.
  impl_->compute_observables(/*skip_tracked=*/impl_->use_incremental_obs);
  impl_->init_rule_states();
  impl_->initialized = true;
}

bool Engine::refused() const { return impl_->refused; }

Result Engine::run(const TimeSpec& ts, const CancelCallback& should_continue) {
  // Every run, simulate(), step_to(), ensemble replicate and scan point
  // comes through here.  An infinite t_end has no grid to sample, and once
  // nothing can fire, no time to leave the clock at (issue #110).  A grid
  // over [0, inf] was labelled NaN, inf, ..., inf with every row at the end
  // state, and step_to(inf) would now leave `current_time()` at inf, a state
  // load_state cannot read back.
  if (!std::isfinite(ts.t_end)) {
    std::ostringstream msg;
    msg << "run: t_end must be finite, got " << ts.t_end;
    throw std::runtime_error(msg.str());
  }
  if (!impl_->initialized)
    initialize(ts.t_start);
  return impl_->run_ssa(ts, should_continue);
}

double Engine::current_time() const { return impl_->current_time; }

std::vector<double> Engine::get_observable_values() {
  // Recompute against current pool state — observable values are only
  // refreshed at SSA sample points during run_ssa, so a query in between
  // events would otherwise return stale data.
  impl_->compute_observables();
  return impl_->obs_values;
}

std::vector<double> Engine::get_function_values() {
  // Global functions are derived from observables, so refresh those
  // first (same staleness reasoning as get_observable_values), then
  // settle the functions against the fresh observable values.
  impl_->compute_observables();
  return impl_->compute_function_values();
}

std::vector<std::string> Engine::function_names() const { return impl_->output_function_names; }

double Engine::evaluate_expression(const std::string& expr,
                                   const std::unordered_map<std::string, double>& extra) {
  return impl_->evaluate_expression(expr, extra);
}

int Engine::get_molecule_count(const std::string& type_name) const {
  int const ti = impl_->model.mol_type_index(type_name);
  if (ti < 0)
    return 0;
  int count = 0;
  for (int const mid : impl_->pool.molecules_of_type(ti))
    if (impl_->pool.molecule(mid).active)
      ++count;
  return count;
}

void Engine::add_molecules(const std::string& type_name, int count) {
  int const ti = impl_->model.mol_type_index(type_name);
  if (ti < 0)
    throw std::runtime_error("Unknown molecule type '" + type_name + "'");
  impl_->edit_pool([&] {
    for (int i = 0; i < count; ++i)
      impl_->pool.add_molecule(ti);

    // Refresh the observables first, so the rules rescanned below see the
    // post-add state.  Global rates read obs_values.  Local rates read the
    // tracker's per-molecule table, where a molecule in a reused slot still has
    // the deleted molecule's entry (issue #238), and the per-event updates
    // apply their deltas to the same tables, so those need the new molecules
    // too.
    impl_->init_incremental_observables();
    impl_->compute_observables(/*skip_tracked=*/impl_->use_incremental_obs);

    // Targeted rescan: only rules whose propensities can actually change.
    //   1. type_to_rules[ti]:        rules whose seed reactant pattern walks
    //                                a molecule of the just-added type.
    //   2. dynamic_rate_rules:       rules with Function-type rates whose
    //                                eval_vars (parameters / observables)
    //                                may have shifted.
    //   3. dynamic_synthesis_rules:  zero-reactant rules with dynamic rates;
    //                                same rationale.
    //   4. global_dep_local_rules:   rules with a local rate that also reads
    //                                a global, which moves every instance's
    //                                rate (issue #239).
    // Other rules' a_total is unaffected by adding free, unbound molecules
    // of type ti — their reactant patterns either don't reference ti, or
    // reference it only as a non-seed bonded position (which a free ti
    // molecule cannot satisfy without first being bonded by some other rule).
    const auto& impl = *impl_;
    std::vector<char> needed(impl.model.rules.size(), 0);
    if (ti >= 0 && ti < static_cast<int>(impl.type_to_rules.size())) {
      for (int const ri : impl.type_to_rules[ti])
        needed[ri] = 1;
    }
    for (int const ri : impl.dynamic_rate_rules)
      needed[ri] = 1;
    for (int const ri : impl.dynamic_synthesis_rules)
      needed[ri] = 1;
    for (auto& w : impl_->global_dep_local_rules) {
      needed[w.rule_index] = 1;
      w.primed = false;
    }
    for (int ri = 0; ri < static_cast<int>(impl.model.rules.size()); ++ri) {
      if (needed[ri])
        impl_->rescan_all_molecules_for_rule(ri);
    }

    // Re-baseline total_propensity after the partial rescan so the running
    // sum reflects the new per-rule propensities exactly (set_rule_propensity
    // credited deltas already, but a fresh sum is cheap and avoids drift on
    // long sequences of add_molecules calls).
    impl_->recompute_total_propensity();
  });
}

void Engine::save_state(const std::string& path) const { impl_->save_state_to(path); }

void Engine::load_state(const std::string& path) { impl_->load_state_from(path); }

void Engine::save_state(std::ostream& os) const {
  impl_->write_state(os);
  if (!os)
    throw std::runtime_error("Error writing state");
}

void Engine::load_state(std::istream& is) { impl_->read_state(is); }

std::vector<SpeciesRow> Engine::enumerate_species() const {
  // Canonicalize every complex; graph-isomorphic complexes share a
  // canonical label and so collapse to one map entry with a summed
  // count.  std::map keeps the rows sorted by the species string.
  //
  // The batch sweep stays a from-scratch recompute (plan §5): it does
  // NOT read the cached-incremental cache.  In Debug / ASan builds,
  // though, it doubles as the decision-#6 self-check — each complex's
  // fresh label is compared against cached_label_of, which returns the
  // cached string when the complex is not dirty.  A mismatch there means
  // a structural mutator failed to mark the complex dirty: the cache is
  // stale yet read as valid.  That is the load-bearing correctness proof
  // for the cached-incremental layer until partial scaling consumes it.
  std::map<std::string, long> counts;
  for (const auto& cx : impl_->pool.complexes()) {
    const std::vector<int>& members = cx.second;
    if (members.empty())
      continue;
    const auto graph = extract_complex(impl_->pool, impl_->model, members);
    std::string label = canonical::canonical_label(graph);
    if constexpr (kCanonicalCacheSelfCheck) {
      // cached_label_of returns the cached label for a non-dirty complex
      // and a fresh recompute for a dirty/absent one; either way it must
      // equal the independent from-scratch `label` computed just above.
      const std::string& cached = impl_->cached_label_of(cx.first);
      if (cached != label) {
        std::fprintf(stderr, "[canonical cache invariant violated] cx=%d cached='%s' fresh='%s'\n",
                     cx.first, cached.c_str(), label.c_str());
        std::abort();
      }
    }
    ++counts[std::move(label)];
  }
  if constexpr (kCanonicalCacheSelfCheck) {
    // Evict cache entries for complexes that have since died (merged
    // away or last-member deleted).  Complex ids are monotonic and never
    // reused, so a stale entry can never alias a live complex — this is
    // memory hygiene, not correctness.  The cache is only ever populated
    // here, so pruning here keeps it bounded by the live complex count.
    const auto& live = impl_->pool.complexes();
    for (auto it = impl_->cx_label_cache_.begin(); it != impl_->cx_label_cache_.end();) {
      if (live.find(it->first) == live.end())
        it = impl_->cx_label_cache_.erase(it);
      else
        ++it;
    }
  }
  std::vector<SpeciesRow> rows;
  rows.reserve(counts.size());
  for (const auto& [label, n] : counts)
    rows.push_back(SpeciesRow{label, n});
  return rows;
}

void Engine::write_species_file(const std::string& path) const {
  std::vector<SpeciesRow> const rows = enumerate_species();
  std::ofstream out(path);
  if (!out)
    throw std::runtime_error("Cannot open species file for writing: " + path);
  long total = 0;
  for (const auto& r : rows)
    total += r.count;
  // BNG-format `.species` file: `#` comment lines (stripped by BNG2.pl's
  // readNFspecies), then one `<canonical pattern>  <integer count>` line
  // per species.  Rows are already sorted by enumerate_species().
  out << "# RuleMonkey generated species list\n";
  out << "# " << rows.size() << " species, " << total << " complexes\n";
  for (const auto& r : rows)
    out << r.species << "  " << r.count << "\n";
}

long Engine::species_count(const std::string& canonical) const {
  // Batch-mode lookup (plan §5; step-6 decision (b) — the cached-
  // incremental cache stays unconsumed until partial scaling).  Delegate
  // to the from-scratch enumerate_species() sweep and return the
  // matching row's count.  enumerate_species() rows are sorted by the
  // species string, so a binary search pinpoints the row; a string RM
  // never emits falls between rows and yields 0.
  const std::vector<SpeciesRow> rows = enumerate_species();
  auto it =
      std::lower_bound(rows.begin(), rows.end(), canonical,
                       [](const SpeciesRow& r, const std::string& key) { return r.species < key; });
  if (it != rows.end() && it->species == canonical)
    return it->count;
  return 0;
}

long Engine::total_complex_count() const {
  // Live complexes only — enumerate_species() likewise skips empty
  // member lists, so this stays equal to the sum of its row counts.
  long n = 0;
  for (const auto& cx : impl_->pool.complexes())
    if (!cx.second.empty())
      ++n;
  return n;
}

std::vector<std::array<int, 4>> Engine::intermolecular_bonds() const {
  std::set<std::array<int, 4>> seen;
  const auto& pool = impl_->pool;
  for (int m = 0; m < pool.molecule_count(); ++m) {
    const auto& mol = pool.molecule(m);
    if (!mol.active)
      continue;
    for (int c = 0; c < static_cast<int>(mol.comp_ids.size()); ++c) {
      int const partner = pool.component(mol.comp_ids[c]).bond_partner;
      if (partner < 0)
        continue;
      int const pm = pool.mol_of_comp(partner);
      if (pm == m)
        continue;
      const auto& other = pool.molecule(pm);
      auto const it = std::find(other.comp_ids.begin(), other.comp_ids.end(), partner);
      if (it == other.comp_ids.end())
        continue;
      std::array<int, 4> a{mol.type_index, c, other.type_index,
                           static_cast<int>(it - other.comp_ids.begin())};
      std::array<int, 4> const b{a[2], a[3], a[0], a[1]};
      seen.insert(std::min(a, b));
    }
  }
  return {seen.begin(), seen.end()};
}

// --- Pattern-keyed species methods (issue #9 §1) ---------------------------

long Engine::get_species_count(const Pattern& pat) const {
  // Canonicalize the parsed species and reuse the §2 batch lookup: the
  // pattern's canonical label is byte-equal to the label the pool's
  // copies of the same species carry, so species_count() matches them.
  const std::string label = canonical::canonical_label(pattern_to_complex_graph(pat));
  return species_count(label);
}

void Engine::add_species(const Pattern& pat, int count) {
  if (count <= 0)
    throw std::runtime_error("add_species: count must be positive");
  impl_->edit_pool([&] {
    for (int i = 0; i < count; ++i)
      impl_->instantiate_pattern_complex(pat);
    impl_->resync_all_after_structural_change();
  });
}

void Engine::remove_species(const Pattern& pat, int count) {
  if (count <= 0)
    throw std::runtime_error("remove_species: count must be positive");

  // Find every live complex whose canonical label matches the species.
  const std::string target = canonical::canonical_label(pattern_to_complex_graph(pat));
  std::vector<int> matching; // complex ids
  for (const auto& cx : impl_->pool.complexes()) {
    if (cx.second.empty())
      continue;
    const auto graph = extract_complex(impl_->pool, impl_->model, cx.second);
    if (canonical::canonical_label(graph) == target)
      matching.push_back(cx.first);
  }
  if (static_cast<int>(matching.size()) < count)
    throw std::runtime_error("remove_species: only " + std::to_string(matching.size()) +
                             " live cop-" + (matching.size() == 1 ? "y" : "ies") + " of '" +
                             target + "' (requested " + std::to_string(count) + ")");

  // Delete the first `count` matches.  molecules_in_complex returns a
  // reference into the live complex map, which delete_molecule mutates,
  // so snapshot the member list before deleting from it.
  impl_->edit_pool([&] {
    for (int i = 0; i < count; ++i) {
      const std::vector<int> members = impl_->pool.molecules_in_complex(matching[i]);
      for (int const mid : members)
        impl_->pool.delete_molecule(mid);
    }
    impl_->resync_all_after_structural_change();
  });
}

void Engine::set_species_count(const Pattern& pat, int count) {
  if (count < 0)
    throw std::runtime_error("set_species_count: count must be non-negative");
  const long current = get_species_count(pat);
  const long delta = static_cast<long>(count) - current;
  if (delta > 0)
    add_species(pat, static_cast<int>(delta));
  else if (delta < 0)
    remove_species(pat, static_cast<int>(-delta));
}

} // namespace rulemonkey
