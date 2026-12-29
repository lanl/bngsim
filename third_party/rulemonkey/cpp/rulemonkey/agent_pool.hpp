#pragma once

// =============================================================================
// AgentPool: the molecules, components, bonds and complexes of one running
// engine.
//
// Internal to the engine, not part of the public API.  It is a header of its
// own so that tests/cpp/agent_pool_test.cpp can drive the pool directly.
//
// Everything is defined in-class on purpose: engine.cpp calls these functions
// on every event and the build has no link-time optimization, so a separate
// .cpp would stop them inlining.
//
// The bodies read gates from engine_profile.hpp that compile definitions on
// the `rulemonkey` target set (RM_DEV_PROFILES,
// RULEMONKEY_POOL_INDEX_SELFCHECK).  Every file that includes this header must
// be compiled with the same ones, or a program holds two different versions of
// one inline function.  tests/CMakeLists.txt copies them to agent_pool_test.
// =============================================================================

#include "engine_profile.hpp"
#include "model.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ios>
#include <istream>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rulemonkey::engine_detail {

struct ComponentInstance {
  int state_index = -1;  // -1 = no internal state; else index into allowed_states
  int bond_partner = -1; // global component ID of bonded partner, -1 = free
};

struct MoleculeInstance {
  int type_index = -1;
  std::vector<int> comp_ids; // global component indices
  int complex_id = -1;
  bool active = false;
};

// Puts a stream in the classic locale and default number formatting for
// as long as it lives, then gives the stream back its own.  A state file is
// written and read this way whatever the host's global locale: digit
// grouping or a decimal comma would write `5.a8e...` for a fingerprint and
// `5,5` for a time, which no reader takes (issue #224).  Only the stream's
// own locale changes, not its buffer's.  libstdc++ keeps the number facets
// it found when the stream was made, so there a custom `num_put`/`num_get`
// in the global locale still applies; the standard ones read the grouping
// and decimal point from the stream's locale and so follow this scope.
class ClassicStreamScope {
public:
  explicit ClassicStreamScope(std::ios_base& s)
      : s_(&s), locale_(s.imbue(std::locale::classic())), flags_(s.flags()),
        precision_(s.precision()) {
    s.flags(std::ios_base::dec | std::ios_base::skipws);
  }
  ClassicStreamScope(const ClassicStreamScope&) = delete;
  ClassicStreamScope& operator=(const ClassicStreamScope&) = delete;
  ClassicStreamScope(ClassicStreamScope&&) = delete;
  ClassicStreamScope& operator=(ClassicStreamScope&&) = delete;
  ~ClassicStreamScope() {
    s_->flags(flags_);
    s_->precision(precision_);
    s_->imbue(locale_);
  }

private:
  std::ios_base* s_;
  std::locale locale_;
  std::ios_base::fmtflags flags_;
  std::streamsize precision_;
};

// Reads the whitespace-separated tokens of a state file (issue #224).  Each
// read takes one whole token and checks it, so a file that ends early, a
// garbled number or a value out of range is an error naming the field,
// never an uninitialized count or a numeric prefix taken for the number.
// `what` is a callable returning the field's description; it is called only
// to build an error, so a well-formed file pays nothing for it.
class StateFileReader {
public:
  explicit StateFileReader(std::istream& is) : is_(&is) {}

  template <typename What> std::string token(const What& what) {
    std::string tok;
    if (!(*is_ >> tok))
      throw std::runtime_error("the file ends before " + std::string(what()));
    return tok;
  }

  // An integer in [lo, hi].
  template <typename What> long long integer(long long lo, long long hi, const What& what) {
    const std::string tok = token(what);
    long long v = 0;
    const char* const first = tok.data();
    const char* const last = first + tok.size();
    const auto [end, ec] = std::from_chars(first, last, v);
    if (ec == std::errc::result_out_of_range)
      throw std::runtime_error(std::string(what()) + " is " + tok + ", out of range");
    if (ec != std::errc() || end != last)
      throw std::runtime_error(std::string(what()) + " is '" + tok + "', not an integer");
    if (v < lo || v > hi)
      throw std::runtime_error(std::string(what()) + " is " + tok + ", outside [" +
                               std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v;
  }

  // A 64-bit value written in hexadecimal.
  template <typename What> std::uint64_t hex64(const What& what) {
    const std::string tok = token(what);
    std::uint64_t v = 0;
    const char* const first = tok.data();
    const char* const last = first + tok.size();
    const auto [end, ec] = std::from_chars(first, last, v, 16);
    if (ec != std::errc() || end != last)
      throw std::runtime_error(std::string(what()) + " is '" + tok +
                               "', not a 64-bit hexadecimal number");
    return v;
  }

  // A finite real number.
  template <typename What> double real(const What& what) {
    const std::string tok = token(what);
    // Through a stream in the classic locale, as written: strtod would
    // follow the embedding program's LC_NUMERIC.
    std::istringstream in(tok);
    in.imbue(std::locale::classic());
    double v = 0;
    in >> v;
    if (!in || in.peek() != std::char_traits<char>::eof())
      throw std::runtime_error(std::string(what()) + " is '" + tok + "', not a number");
    // libc++ and libstdc++ already fail `>>` on inf, nan and overflow;
    // this is for a library that returns an infinity instead.
    if (!std::isfinite(v))
      throw std::runtime_error(std::string(what()) + " is " + tok + ", not finite");
    return v;
  }

private:
  std::istream* is_;
};

class AgentPool {
public:
  explicit AgentPool(const Model& model) : model_(model) {
    type_mol_index_.resize(model.molecule_types.size());
  }

  // Capacity hint for a bulk build: `n_molecules` molecules carrying
  // `n_components` components between them, `per_type[t]` of them of
  // molecule type `t`.  Every arena below otherwise grows by doubling
  // through the whole walk, so the pool is reallocated and copied a
  // logarithmic number of times — and `molecules_` copies a vector per
  // element, so that is the most expensive of them (issue #67).
  //
  // Pure capacity: nothing here changes what the pool holds, and a count
  // that is short only costs the growth it failed to pre-empt.  The
  // totals are `long long` because they are products of a seed count and
  // a per-species molecule count, either of which can be large; the pool
  // addresses molecules and components with `int`, so a total that does
  // not fit one is not a reservation to honour — skip it and let the
  // walk fail where it always would.
  void reserve_for_seed(long long n_molecules, long long n_components, long long n_complexes,
                        const std::vector<long long>& per_type) {
    constexpr long long kMax = std::numeric_limits<int>::max();
    if (n_molecules <= 0 || n_molecules > kMax || n_components < 0 || n_components > kMax)
      return;
    auto const mols = static_cast<size_t>(n_molecules);
    auto const comps = static_cast<size_t>(n_components);

    molecules_.reserve(molecules_.size() + mols);
    type_mol_pos_.reserve(molecules_.size() + mols);
    cx_pos_.reserve(molecules_.size() + mols);
    cx_moves_.reserve(cx_moves_.size() + mols);
    // Sized by the complexes the seed LEAVES, not the one-per-molecule the
    // walk creates before its bonds merge them: a hash map never gives a
    // bucket array back, so reserving the transient peak would hold it for
    // the rest of the run.  A seed bond that closes a cycle rather than
    // merging makes this an under-estimate by one, which costs a rehash
    // near the end and nothing else.
    if (n_complexes > 0 && n_complexes <= kMax)
      complex_members_.reserve(complex_members_.size() + static_cast<size_t>(n_complexes));
    components_.reserve(components_.size() + comps);
    comp_to_mol_.reserve(comp_to_mol_.size() + comps);
    for (size_t t = 0; t < per_type.size() && t < type_mol_index_.size(); ++t) {
      if (per_type[t] > 0 && per_type[t] <= kMax)
        type_mol_index_[t].reserve(type_mol_index_[t].size() + static_cast<size_t>(per_type[t]));
    }
  }

  // Create a new molecule of the given type. Returns molecule ID.
  int add_molecule(int type_index) {
    auto& mtype = model_.molecule_types[type_index];
    int mol_id;
    if (!free_mol_ids_.empty()) {
      mol_id = free_mol_ids_.back();
      free_mol_ids_.pop_back();
      molecules_[mol_id] = MoleculeInstance{};
    } else {
      mol_id = static_cast<int>(molecules_.size());
      molecules_.emplace_back();
    }

    auto& mol = molecules_[mol_id];
    mol.type_index = type_index;
    mol.active = true;

    // Allocate components
    mol.comp_ids.reserve(mtype.components.size());
    for (const auto& component : mtype.components) {
      int comp_id;
      if (!free_comp_ids_.empty()) {
        comp_id = free_comp_ids_.back();
        free_comp_ids_.pop_back();
        components_[comp_id] = ComponentInstance{};
        comp_to_mol_[comp_id] = mol_id;
      } else {
        comp_id = static_cast<int>(components_.size());
        components_.emplace_back();
        comp_to_mol_.push_back(mol_id);
      }
      // Default state: 0 if states exist, -1 if no states
      components_[comp_id].state_index = component.allowed_states.empty() ? -1 : 0;
      mol.comp_ids.push_back(comp_id);
    }

    // New molecule gets its own complex
    int const cx = next_complex_id_++;
    mol.complex_id = cx;
    complex_members_[cx] = {mol_id};
    // Deliberately not `mark_cx_dirty(cx)`.  `cx` was just minted from a
    // counter that never recycles, so no entry for it can exist in any
    // label cache, and `cached_label_of` already treats an absent id as
    // dirty (see `cxs_dirty_`).  The set insert would be information-free
    // — and at seed time it is one per molecule, which is what left the
    // dirty set holding every complex in the model (issue #67).
    //
    // The edit log is a different question: its reader has to SEE the
    // birth rather than ask whether an edit is outstanding, so it still
    // gets the id.
    if (track_cx_edits_)
      cx_edits_.push_back(cx);
    cx_moves_.push_back(mol_id);
    if (mol_id >= static_cast<int>(cx_pos_.size()))
      cx_pos_.resize(molecules_.size(), -1);
    cx_pos_[mol_id] = 0;

    if (mol_id >= static_cast<int>(type_mol_pos_.size()))
      type_mol_pos_.resize(molecules_.size(), -1);
    type_mol_pos_[mol_id] = static_cast<int>(type_mol_index_[type_index].size());
    type_mol_index_[type_index].push_back(mol_id);
    ++active_mol_count_;
    return mol_id;
  }

  // Delete a molecule (handles unbinding all bonds first).
  void delete_molecule(int mol_id) {
    auto& mol = molecules_[mol_id];
    if (!mol.active)
      return;

    // Unbind all bonds
    for (int const cid : mol.comp_ids) {
      if (components_[cid].bond_partner >= 0)
        remove_bond(cid);
    }

    // Remove from complex
    auto cxit = complex_members_.find(mol.complex_id);
    if (cxit != complex_members_.end()) {
      auto& members = cxit->second;
      drop_member(members, mol_id);
      if (members.empty()) {
        cxs_died_.push_back(cxit->first);
        cxs_dirty_.erase(cxit->first); // dead complex: drop any pending dirty mark
        complex_members_.erase(cxit);
      } else {
        mark_cx_dirty(cxit->first); // surviving complex lost a member -> relabel
      }
    }

    // Remove from type index.  Swap-with-back, not an order-preserving
    // erase: a linear `std::remove` here is O(population of the type),
    // paid on every deletion, and that alone made per-event cost grow
    // with system size (issue #62).  Nothing downstream depends on the
    // list's order — `molecules_of_type` consumers either scan it whole
    // or sample from it by weight, and the Fenwick samplers are keyed by
    // molecule id, not by position — so the cheap removal is free of
    // semantic consequence.  `type_mol_pos_` keeps each live molecule's
    // slot so the swap is O(1); `kPoolIndexSelfCheck` (Debug and ASan
    // builds) proves that slot against the list itself on every removal.
    auto& tlist = type_mol_index_[mol.type_index];
    int const pos = type_mol_pos_[mol_id];
    if constexpr (kPoolIndexSelfCheck) {
      if (pos < 0 || pos >= static_cast<int>(tlist.size()) || tlist[pos] != mol_id) {
        fprintf(stderr,
                "[pool_index_selfcheck] type_mol_pos_ out of step: mol=%d type=%d "
                "pos=%d list_size=%d list_at_pos=%d\n",
                mol_id, mol.type_index, pos, static_cast<int>(tlist.size()),
                (pos >= 0 && pos < static_cast<int>(tlist.size())) ? tlist[pos] : -1);
        std::abort();
      }
    }
    int const moved = tlist.back();
    tlist[pos] = moved;
    type_mol_pos_[moved] = pos;
    tlist.pop_back();
    type_mol_pos_[mol_id] = -1;

    // Free component slots
    for (int const cid : mol.comp_ids) {
      components_[cid] = ComponentInstance{};
      comp_to_mol_[cid] = -1;
      free_comp_ids_.push_back(cid);
    }

    mol.active = false;
    mol.comp_ids.clear();
    free_mol_ids_.push_back(mol_id);
    cx_moves_.push_back(mol_id);
    --active_mol_count_;
    if constexpr (kPoolIndexSelfCheck) {
      // Independent reading: every inactive slot is on the free list and
      // nothing else is, so the arena minus the free list is the live count.
      auto const independent = static_cast<int>(molecules_.size() - free_mol_ids_.size());
      if (active_mol_count_ != independent) {
        fprintf(stderr, "[pool_index_selfcheck] active_mol_count_ drift: tally=%d arena-free=%d\n",
                active_mol_count_, independent);
        std::abort();
      }
    }
  }

  void set_state(int comp_id, int new_state) {
    components_[comp_id].state_index = new_state;
    // No membership change, but the complex's canonical label depends on
    // component states, so its cached label is now stale.
    mark_cx_dirty(molecules_[comp_to_mol_[comp_id]].complex_id);
  }

  void add_bond(int comp_a, int comp_b) {
    components_[comp_a].bond_partner = comp_b;
    components_[comp_b].bond_partner = comp_a;

    int const mol_a = comp_to_mol_[comp_a];
    int const mol_b = comp_to_mol_[comp_b];
    int const cx_a = molecules_[mol_a].complex_id;
    int const cx_b = molecules_[mol_b].complex_id;

    if (cx_a != cx_b) {
      merge_complexes(cx_a, cx_b);
    } else {
      // P7: both endpoints already in the same complex — the new bond
      // closes a cycle (|edges| increases by 1, |vertices| unchanged).
      // The complex id is unchanged but its graph (and label) changed.
      ++cycle_bond_count_[cx_a];
      mark_cx_dirty(cx_a);
    }
  }

  // Remove bond at comp_a (and its partner). May split complex.
  void remove_bond(int comp_a) {
    if constexpr (kRemoveBondProfile)
      remove_profile_.remove_bond_calls++;
    int const comp_b = components_[comp_a].bond_partner;
    if (comp_b < 0)
      return;

    components_[comp_a].bond_partner = -1;
    components_[comp_b].bond_partner = -1;

    int const mol_a = comp_to_mol_[comp_a];
    int const mol_b = comp_to_mol_[comp_b];
    int const old_cx = molecules_[mol_a].complex_id;

    // A bond was removed from old_cx, so its graph (and label) changed.
    // old_cx always survives remove_bond, so dirtying it here is
    // unconditional; a split additionally dirties the new complex, inside
    // split_complex_if_needed.  On a split either end can be the one that
    // stays in old_cx: the piece whose search ends first gets the new id.
    mark_cx_dirty(old_cx);

    // Check if complex needs splitting
    split_complex_if_needed(mol_a, mol_b, old_cx);
  }

  // Bucket a size into one of 7 histogram slots:
  //   0: 1   1: 2   2: 3-4   3: 5-8   4: 9-16   5: 17-32   6: 33+
  static int profile_size_bucket(size_t n) {
    if (n <= 1)
      return 0;
    if (n == 2)
      return 1;
    if (n <= 4)
      return 2;
    if (n <= 8)
      return 3;
    if (n <= 16)
      return 4;
    if (n <= 32)
      return 5;
    return 6;
  }

  // Accessors
  const MoleculeInstance& molecule(int mol_id) const { return molecules_[mol_id]; }
  const ComponentInstance& component(int comp_id) const { return components_[comp_id]; }
  int mol_of_comp(int comp_id) const { return comp_to_mol_[comp_id]; }
  const std::vector<int>& molecules_of_type(int type_index) const {
    return type_mol_index_[type_index];
  }
  int complex_of(int mol_id) const { return molecules_[mol_id].complex_id; }
  const std::vector<int>& molecules_in_complex(int cx_id) const {
    static const std::vector<int> empty;
    auto it = complex_members_.find(cx_id);
    return (it != complex_members_.end()) ? it->second : empty;
  }

  // All live complexes, keyed by complex id -> the molecule ids it
  // contains.  The species enumerator (issue #9 §2) walks this to visit
  // the pool one connected complex at a time.  Empty member lists are
  // pruned eagerly (see delete_molecule / merge_complexes), so every
  // entry is a non-empty live complex.
  const std::unordered_map<int, std::vector<int>>& complexes() const { return complex_members_; }

  // P7: number of cycle bonds in complex `cx_id` (|edges| - |vertices| + 1
  // for the connected subgraph).  Returns 0 for tree complexes or unknown
  // complex ids.  Updated incrementally by add_bond / remove_bond /
  // merge_complexes / split_complex_if_needed.  Consumers use this to
  // short-circuit graph connectivity checks that would be no-ops on trees.
  int cycle_bond_count(int cx_id) const {
    auto it = cycle_bond_count_.find(cx_id);
    return (it != cycle_bond_count_.end()) ? it->second : 0;
  }

  // O(1).  The SSA loop consults this every event when a molecule limit
  // is set, so a scan of the pool here turned `-gml` into a per-event
  // O(population) tax even when the cap could never bind (issue #62).
  // Maintained by add_molecule / delete_molecule and recomputed on
  // load_state.
  int active_molecule_count() const { return active_mol_count_; }

  int molecule_count() const { return static_cast<int>(molecules_.size()); }

  // High-water mark of the component arena, INCLUDING slots currently on
  // the free list.  A caller that wants an O(1) side table keyed by
  // global component id sizes it by this, not by the live count.
  int component_slot_count() const { return static_cast<int>(components_.size()); }

  // Increment / decrement state
  void increment_state(int comp_id) {
    auto& c = components_[comp_id];
    int const mol_id = comp_to_mol_[comp_id];
    auto& mtype = model_.molecule_types[molecules_[mol_id].type_index];
    // Find which component this is
    auto& mol = molecules_[mol_id];
    for (int i = 0; i < static_cast<int>(mol.comp_ids.size()); ++i) {
      if (mol.comp_ids[i] == comp_id) {
        int const max_state = static_cast<int>(mtype.components[i].allowed_states.size()) - 1;
        if (c.state_index < max_state)
          c.state_index++;
        mark_cx_dirty(mol.complex_id); // state feeds the canonical label
        return;
      }
    }
  }

  void decrement_state(int comp_id) {
    auto& c = components_[comp_id];
    if (c.state_index > 0)
      c.state_index--;
    mark_cx_dirty(molecules_[comp_to_mol_[comp_id]].complex_id);
  }

  // --- State serialization ---

  void write_state(std::ostream& os) const {
    os << molecules_.size() << "\n";
    for (auto& m : molecules_) {
      os << m.type_index << " " << m.complex_id << " " << (m.active ? 1 : 0) << " "
         << m.comp_ids.size();
      for (int const cid : m.comp_ids)
        os << " " << cid;
      os << "\n";
    }
    os << components_.size() << "\n";
    for (auto& c : components_)
      os << c.state_index << " " << c.bond_partner << "\n";
    os << comp_to_mol_.size() << "\n";
    for (int const v : comp_to_mol_)
      os << v << " ";
    os << "\n";
    os << complex_members_.size() << "\n";
    for (auto& [cx, members] : complex_members_) {
      os << cx << " " << members.size();
      for (int const mid : members)
        os << " " << mid;
      os << "\n";
    }
    os << next_complex_id_ << "\n";
    os << free_mol_ids_.size() << "\n";
    for (int const v : free_mol_ids_)
      os << v << " ";
    os << "\n";
    os << free_comp_ids_.size() << "\n";
    for (int const v : free_comp_ids_)
      os << v << " ";
    os << "\n";
  }

  // What parse_state read and checked, held apart from the pool so that a
  // bad file leaves the pool as it was (issue #224).
  struct LoadedState {
    std::vector<MoleculeInstance> molecules;
    std::vector<ComponentInstance> components;
    std::vector<int> comp_to_mol;
    std::unordered_map<int, std::vector<int>> complex_members;
    int next_complex_id = 0;
    std::vector<int> free_mol_ids;
    std::vector<int> free_comp_ids;
  };

  // Reads the pool's part of a state file (as write_state writes it) and
  // checks it against the model and against itself (issue #224).  It used
  // to read with bare `is >> x`: a file that ended early left a count
  // uninitialized and resized a table to it (a hang or `vector` error), and
  // an id was used to index a table unchecked (a segfault).  Now every
  // count and id is range-checked as it is read, and then:
  //   * an active molecule lists exactly its type's components, each in a
  //     state that component declares (-1 where it declares none), and no
  //     component is listed twice; an inactive one lists none;
  //   * the owner table agrees with the molecules, and an unused component
  //     has no state and no bond;
  //   * every bond is mutual, not to itself, and inside one complex;
  //   * every complex is non-empty and connected, holds only active
  //     molecules that name it, and every active molecule is in exactly
  //     the complex it names;
  //   * the complex-id counter is past every live complex, so a new complex
  //     cannot take a live id;
  //   * the free lists hold exactly the unused molecule and component slots,
  //     once each.
  // Throws std::runtime_error saying what is wrong.  The pool is unchanged.
  LoadedState parse_state(std::istream& is) const {
    StateFileReader in(is);
    LoadedState s;
    constexpr long long kMaxCount = std::numeric_limits<int>::max();
    // A count is only a claim until its entries have been read: reserve no
    // more than this up front, so a corrupt count cannot allocate.
    constexpr long long kReserveCap = 1 << 16;
    auto const n_types = static_cast<long long>(model_.molecule_types.size());
    auto reserve = [&](auto& v, long long n) {
      v.reserve(static_cast<std::size_t>(std::min(n, kReserveCap)));
    };
    auto str = [](long long v) { return std::to_string(v); };

    // Molecules: type, complex id, active flag, component count, ids.
    long long const n_mol = in.integer(0, kMaxCount, [] { return "the molecule count"; });
    reserve(s.molecules, n_mol);
    for (long long i = 0; i < n_mol; ++i) {
      auto mol = [&] { return "molecule " + str(i); };
      MoleculeInstance m;
      m.type_index =
          static_cast<int>(in.integer(-1, n_types - 1, [&] { return mol() + "'s molecule type"; }));
      m.complex_id = static_cast<int>(in.integer(std::numeric_limits<int>::min(), kMaxCount,
                                                 [&] { return mol() + "'s complex id"; }));
      m.active = in.integer(0, 1, [&] { return mol() + "'s active flag"; }) == 1;
      long long const n_comps =
          in.integer(0, kMaxCount, [&] { return mol() + "'s component count"; });
      if (m.active) {
        if (m.type_index < 0)
          throw std::runtime_error(mol() + " is active but has no molecule type");
        const auto& mt = model_.molecule_types[static_cast<std::size_t>(m.type_index)];
        if (n_comps != static_cast<long long>(mt.components.size()))
          throw std::runtime_error(mol() + " (" + mt.name + ") lists " + str(n_comps) +
                                   " components, but " + mt.name + " declares " +
                                   str(static_cast<long long>(mt.components.size())));
      } else if (n_comps != 0) {
        throw std::runtime_error(mol() + " is not active but lists " + str(n_comps) +
                                 " components");
      }
      m.comp_ids.reserve(static_cast<std::size_t>(n_comps));
      for (long long j = 0; j < n_comps; ++j)
        m.comp_ids.push_back(static_cast<int>(in.integer(
            0, kMaxCount - 1, [&] { return mol() + "'s component " + str(j) + " id"; })));
      s.molecules.push_back(std::move(m));
    }

    // Components: state index, bond partner.
    long long const n_comp = in.integer(0, kMaxCount, [] { return "the component count"; });
    reserve(s.components, n_comp);
    for (long long c = 0; c < n_comp; ++c) {
      ComponentInstance ci;
      ci.state_index = static_cast<int>(
          in.integer(-1, kMaxCount, [&] { return "component " + str(c) + "'s state"; }));
      ci.bond_partner = static_cast<int>(
          in.integer(-1, n_comp - 1, [&] { return "component " + str(c) + "'s bond partner"; }));
      s.components.push_back(ci);
    }

    // The owner of each component.
    long long const n_owner = in.integer(0, kMaxCount, [] { return "the component-owner count"; });
    if (n_owner != n_comp)
      throw std::runtime_error("the component-owner count is " + str(n_owner) +
                               ", but the file has " + str(n_comp) + " components");
    reserve(s.comp_to_mol, n_comp);
    for (long long c = 0; c < n_comp; ++c)
      s.comp_to_mol.push_back(static_cast<int>(
          in.integer(-1, n_mol - 1, [&] { return "the owner of component " + str(c); })));

    // Complexes: id, member count, member ids.  At most one per molecule.
    long long const n_cx = in.integer(0, n_mol, [] { return "the complex count"; });
    for (long long k = 0; k < n_cx; ++k) {
      auto cplx = [&] { return "complex entry " + str(k); };
      auto const cx =
          static_cast<int>(in.integer(0, kMaxCount - 1, [&] { return cplx() + "'s complex id"; }));
      long long const nm = in.integer(1, n_mol, [&] { return cplx() + "'s member count"; });
      auto [it, inserted] = s.complex_members.try_emplace(cx);
      if (!inserted)
        throw std::runtime_error("complex " + str(cx) + " appears twice");
      auto& members = it->second;
      reserve(members, nm);
      for (long long j = 0; j < nm; ++j)
        members.push_back(static_cast<int>(in.integer(
            0, n_mol - 1, [&] { return "complex " + str(cx) + "'s member " + str(j); })));
    }

    s.next_complex_id =
        static_cast<int>(in.integer(0, kMaxCount, [] { return "the next complex id"; }));

    long long const n_free_mol = in.integer(0, n_mol, [] { return "the free-molecule count"; });
    reserve(s.free_mol_ids, n_free_mol);
    for (long long k = 0; k < n_free_mol; ++k)
      s.free_mol_ids.push_back(static_cast<int>(
          in.integer(0, n_mol - 1, [&] { return "free-molecule entry " + str(k); })));

    long long const n_free_comp = in.integer(0, n_comp, [] { return "the free-component count"; });
    reserve(s.free_comp_ids, n_free_comp);
    for (long long k = 0; k < n_free_comp; ++k)
      s.free_comp_ids.push_back(static_cast<int>(
          in.integer(0, n_comp - 1, [&] { return "free-component entry " + str(k); })));

    check_loaded_state(s);
    return s;
  }

  // Replaces the pool with a state parse_state returned, and rebuilds what
  // is derived from it.
  void adopt_state(LoadedState s) {
    molecules_ = std::move(s.molecules);
    components_ = std::move(s.components);
    comp_to_mol_ = std::move(s.comp_to_mol);
    complex_members_ = std::move(s.complex_members);
    next_complex_id_ = s.next_complex_id;
    free_mol_ids_ = std::move(s.free_mol_ids);
    free_comp_ids_ = std::move(s.free_comp_ids);
    // The pool is replaced whole: every prior dirty mark refers to a
    // complex id that no longer exists.  Clearing the set here pairs with
    // the wholesale cx_label_cache_ clear in Engine::Impl::read_state.
    cxs_dirty_.clear();
    cx_edits_.clear();
    cx_pos_.assign(molecules_.size(), -1);
    for (const auto& [cx, members] : complex_members_)
      for (std::size_t i = 0; i < members.size(); ++i)
        cx_pos_[members[i]] = static_cast<int>(i);
    // Rebuild type_mol_index (and its position side table, plus the live
    // molecule tally) from loaded molecules
    type_mol_index_.clear();
    type_mol_index_.resize(model_.molecule_types.size());
    type_mol_pos_.assign(molecules_.size(), -1);
    active_mol_count_ = 0;
    for (int i = 0; i < static_cast<int>(molecules_.size()); ++i) {
      if (molecules_[i].active) {
        auto& tlist = type_mol_index_[molecules_[i].type_index];
        type_mol_pos_[i] = static_cast<int>(tlist.size());
        tlist.push_back(i);
        ++active_mol_count_;
      }
    }

    // P7: recompute cycle-bond counts per complex from the restored graph,
    // using |edges| - |vertices| + 1 on each connected component.  Bonds
    // are double-counted via endpoints, so halve at the end.
    cycle_bond_count_.clear();
    std::unordered_map<int, int> half_edges; // cx_id -> 2 * edges
    std::unordered_map<int, int> vertices;   // cx_id -> |mols|
    for (const auto& m : molecules_) {
      if (!m.active)
        continue;
      ++vertices[m.complex_id];
      for (int const cid : m.comp_ids) {
        if (components_[cid].bond_partner >= 0)
          ++half_edges[m.complex_id];
      }
    }
    for (const auto& [cx, half] : half_edges) {
      int const edges = half / 2;
      int const verts = vertices[cx];
      int const cycles = edges - (verts - 1);
      if (cycles > 0)
        cycle_bond_count_[cx] = cycles;
    }
  }

  void read_state(std::istream& is) { adopt_state(parse_state(is)); }

private:
  // The cross-checks parse_state documents; the ranges were checked as the
  // values were read.
  void check_loaded_state(const LoadedState& s) const {
    auto str = [](long long v) { return std::to_string(v); };
    auto const n_mol = static_cast<int>(s.molecules.size());
    auto const n_comp = static_cast<int>(s.components.size());

    // Each active molecule's components: in range and listed once, then
    // owned by it and in a state their component declares.
    auto site = [&](int i, std::size_t j) {
      const auto& mt = model_.molecule_types[static_cast<std::size_t>(
          s.molecules[static_cast<std::size_t>(i)].type_index)];
      return "molecule " + str(i) + " (" + mt.name + ") component " + mt.components[j].name;
    };
    std::vector<int> listed_by(static_cast<std::size_t>(n_comp), -1);
    for (int i = 0; i < n_mol; ++i) {
      const auto& m = s.molecules[static_cast<std::size_t>(i)];
      for (std::size_t j = 0; j < m.comp_ids.size(); ++j) { // none if inactive
        int const cid = m.comp_ids[j];
        if (cid >= n_comp)
          throw std::runtime_error(site(i, j) + " has id " + str(cid) + ", but the file has only " +
                                   str(n_comp) + " components");
        auto const ucid = static_cast<std::size_t>(cid);
        if (listed_by[ucid] != -1)
          throw std::runtime_error("component " + str(cid) + " is listed by molecule " +
                                   str(listed_by[ucid]) + " and again by " + site(i, j));
        listed_by[ucid] = i;
      }
    }
    for (int i = 0; i < n_mol; ++i) {
      const auto& m = s.molecules[static_cast<std::size_t>(i)];
      if (!m.active)
        continue;
      const auto& mt = model_.molecule_types[static_cast<std::size_t>(m.type_index)];
      for (std::size_t j = 0; j < m.comp_ids.size(); ++j) {
        auto const ucid = static_cast<std::size_t>(m.comp_ids[j]);
        if (s.comp_to_mol[ucid] != i)
          throw std::runtime_error(site(i, j) + " is component " + str(m.comp_ids[j]) +
                                   ", but the owner table gives it to molecule " +
                                   str(s.comp_to_mol[ucid]));
        int const state = s.components[ucid].state_index;
        auto const n_states = static_cast<int>(mt.components[j].allowed_states.size());
        if (n_states == 0 ? state != -1 : (state < 0 || state >= n_states))
          throw std::runtime_error(
              site(i, j) + " has state " + str(state) + ", but " + mt.components[j].name +
              " declares " +
              (n_states == 0 ? std::string("no states") : str(n_states) + " states"));
      }
    }

    // The owner table names no molecule that does not list the component,
    // and an unused component carries no state or bond.
    for (int c = 0; c < n_comp; ++c) {
      auto const uc = static_cast<std::size_t>(c);
      int const owner = s.comp_to_mol[uc];
      if (owner >= 0 && listed_by[uc] != owner)
        throw std::runtime_error("the owner table gives component " + str(c) + " to molecule " +
                                 str(owner) + ", which does not list it");
      if (owner < 0 && (s.components[uc].state_index != -1 || s.components[uc].bond_partner != -1))
        throw std::runtime_error("component " + str(c) +
                                 " belongs to no molecule but has a state or a bond");
    }

    // Bonds: mutual, not to the same component, inside one complex.
    for (int c = 0; c < n_comp; ++c) {
      int const p = s.components[static_cast<std::size_t>(c)].bond_partner;
      if (p < 0)
        continue;
      if (p == c)
        throw std::runtime_error("component " + str(c) + " is bonded to itself");
      int const back = s.components[static_cast<std::size_t>(p)].bond_partner;
      if (back != c)
        throw std::runtime_error("component " + str(c) + " is bonded to component " + str(p) +
                                 ", whose bond partner is " + str(back));
      int const mol_c = s.comp_to_mol[static_cast<std::size_t>(c)];
      int const mol_p = s.comp_to_mol[static_cast<std::size_t>(p)];
      int const cx_c = s.molecules[static_cast<std::size_t>(mol_c)].complex_id;
      int const cx_p = s.molecules[static_cast<std::size_t>(mol_p)].complex_id;
      if (cx_c != cx_p)
        throw std::runtime_error("the bond between components " + str(c) + " and " + str(p) +
                                 " joins molecule " + str(mol_c) + " in complex " + str(cx_c) +
                                 " to molecule " + str(mol_p) + " in complex " + str(cx_p));
    }

    // Complexes: members active, naming the complex, each in one complex,
    // connected by bonds; every active molecule in its complex; the id
    // counter past every live id.
    std::vector<int> seen_in(static_cast<std::size_t>(n_mol), -1);
    long long max_cx = -1;
    for (const auto& [cx, members] : s.complex_members) {
      max_cx = std::max<long long>(max_cx, cx);
      for (int const mid : members) {
        auto const um = static_cast<std::size_t>(mid);
        const auto& m = s.molecules[um];
        if (!m.active)
          throw std::runtime_error("complex " + str(cx) + " lists molecule " + str(mid) +
                                   ", which is not active");
        if (m.complex_id != cx)
          throw std::runtime_error("complex " + str(cx) + " lists molecule " + str(mid) +
                                   ", which names complex " + str(m.complex_id));
        if (seen_in[um] != -1)
          throw std::runtime_error("complex " + str(cx) + " lists molecule " + str(mid) + " twice");
        seen_in[um] = cx;
      }
    }
    for (int i = 0; i < n_mol; ++i) {
      const auto& m = s.molecules[static_cast<std::size_t>(i)];
      if (m.active && seen_in[static_cast<std::size_t>(i)] == -1)
        throw std::runtime_error("molecule " + str(i) + " names complex " + str(m.complex_id) +
                                 ", which does not list it");
    }
    if (s.next_complex_id <= max_cx)
      throw std::runtime_error("the next complex id is " + str(s.next_complex_id) +
                               ", but complex " + str(max_cx) + " is live");
    std::vector<int> stack;
    std::vector<char> reached(static_cast<std::size_t>(n_mol), 0);
    for (const auto& [cx, members] : s.complex_members) {
      std::size_t n_reached = 1;
      reached[static_cast<std::size_t>(members.front())] = 1;
      stack.assign(1, members.front());
      while (!stack.empty()) {
        int const mid = stack.back();
        stack.pop_back();
        for (int const cid : s.molecules[static_cast<std::size_t>(mid)].comp_ids) {
          int const p = s.components[static_cast<std::size_t>(cid)].bond_partner;
          if (p < 0)
            continue;
          int const other = s.comp_to_mol[static_cast<std::size_t>(p)];
          if (reached[static_cast<std::size_t>(other)] == 0) {
            reached[static_cast<std::size_t>(other)] = 1;
            ++n_reached;
            stack.push_back(other);
          }
        }
      }
      if (n_reached != members.size())
        throw std::runtime_error("complex " + str(cx) + " lists " +
                                 str(static_cast<long long>(members.size())) +
                                 " molecules, but its bonds connect only " +
                                 str(static_cast<long long>(n_reached)) + " of them");
    }

    // Free lists: exactly the unused slots, once each.
    std::vector<char> on_list(static_cast<std::size_t>(n_mol), 0);
    for (int const mid : s.free_mol_ids) {
      auto const um = static_cast<std::size_t>(mid);
      if (s.molecules[um].active)
        throw std::runtime_error("the free-molecule list names molecule " + str(mid) +
                                 ", which is active");
      if (on_list[um] != 0)
        throw std::runtime_error("the free-molecule list names molecule " + str(mid) + " twice");
      on_list[um] = 1;
    }
    for (int i = 0; i < n_mol; ++i)
      if (!s.molecules[static_cast<std::size_t>(i)].active &&
          on_list[static_cast<std::size_t>(i)] == 0)
        throw std::runtime_error("molecule " + str(i) +
                                 " is not active but is not on the free-molecule list");
    on_list.assign(static_cast<std::size_t>(n_comp), 0);
    for (int const cid : s.free_comp_ids) {
      auto const uc = static_cast<std::size_t>(cid);
      if (s.comp_to_mol[uc] >= 0)
        throw std::runtime_error("the free-component list names component " + str(cid) +
                                 ", which belongs to molecule " + str(s.comp_to_mol[uc]));
      if (on_list[uc] != 0)
        throw std::runtime_error("the free-component list names component " + str(cid) + " twice");
      on_list[uc] = 1;
    }
    for (int c = 0; c < n_comp; ++c)
      if (s.comp_to_mol[static_cast<std::size_t>(c)] < 0 &&
          on_list[static_cast<std::size_t>(c)] == 0)
        throw std::runtime_error("component " + str(c) +
                                 " belongs to no molecule but is not on the free-component list");
  }

  // Take `mol_id` out of `members`, its complex's list: the last member takes
  // its place.  Nothing depends on the order of the list.
  void drop_member(std::vector<int>& members, int mol_id) {
    int const pos = cx_pos_[mol_id];
    if constexpr (kPoolIndexSelfCheck) {
      if (pos < 0 || pos >= static_cast<int>(members.size()) || members[pos] != mol_id) {
        fprintf(stderr, "[pool_index_selfcheck] cx_pos_ out of step: mol=%d pos=%d members=%d\n",
                mol_id, pos, static_cast<int>(members.size()));
        std::abort();
      }
    }
    int const moved = members.back();
    members[pos] = moved;
    cx_pos_[moved] = pos;
    members.pop_back();
    cx_pos_[mol_id] = -1;
  }

  // Put complexes `cx_a` and `cx_b`, which a new bond joins, into one.  The one
  // with more members keeps its id (`cx_a` on a tie) and takes in the other's,
  // so the cost is the smaller one's size (issue #132).
  void merge_complexes(int cx_a, int cx_b) {
    bool const a_stays = complex_members_[cx_a].size() >= complex_members_[cx_b].size();
    int const cx_keep = a_stays ? cx_a : cx_b;
    int const cx_merge = a_stays ? cx_b : cx_a;
    auto& keep = complex_members_[cx_keep];
    for (int const mid : complex_members_[cx_merge]) {
      molecules_[mid].complex_id = cx_keep;
      cx_pos_[mid] = static_cast<int>(keep.size());
      keep.push_back(mid);
      cx_moves_.push_back(mid);
    }
    complex_members_.erase(cx_merge);
    cxs_died_.push_back(cx_merge);

    // cx_keep absorbed cx_merge's molecules, so its cached label is stale;
    // cx_merge is gone, so drop any dirty mark it carried.
    mark_cx_dirty(cx_keep);
    cxs_dirty_.erase(cx_merge);

    // P7: combined complex inherits the sum of both counters.  The bridging
    // bond that triggered this merge is a tree edge in the merged complex
    // (it was the unique path between the two sub-complexes before merge),
    // so no new cycle is created by the merge itself.
    auto it = cycle_bond_count_.find(cx_merge);
    if (it != cycle_bond_count_.end()) {
      cycle_bond_count_[cx_keep] += it->second;
      cycle_bond_count_.erase(it);
    }
  }

  // A search over bonds from one end of a removed bond: the molecules found so
  // far, in the order found, and the next component of theirs to look at.
  struct PieceSearch {
    std::vector<int> mols;
    std::size_t next_mol = 0;
    std::size_t next_comp = 0;
    int half_edges = 0; // of the components looked at; a bond has two

    void start(int mol) {
      mols.assign(1, mol);
      next_mol = 0;
      next_comp = 0;
      half_edges = 0;
    }
  };

  // Whether the ends of a removed bond are still connected.  If not, `piece` is
  // the side (0 or 1) of `piece_search_` that holds one whole piece.
  //
  // The two searches take turns, a component at a time, until they meet or one
  // has nothing left to look at.  So telling two pieces apart costs the size of
  // the smaller one, however large the other is (issue #132).  By component and
  // not by molecule, since one molecule can have hundreds of them.
  bool ends_still_joined(int mol_a, int mol_b, int& piece) {
    if (search_mark_.size() < molecules_.size())
      search_mark_.resize(molecules_.size(), 0);
    search_epoch_ += 2;
    piece_search_[0].start(mol_a);
    piece_search_[1].start(mol_b);
    search_mark_[mol_a] = search_epoch_;
    search_mark_[mol_b] = search_epoch_ + 1;
    search_steps_ = 0;
    for (int side = 1;; side = 1 - side) {
      PieceSearch& s = piece_search_[side];
      while (s.next_mol < s.mols.size() &&
             s.next_comp == molecules_[s.mols[s.next_mol]].comp_ids.size()) {
        ++s.next_mol;
        s.next_comp = 0;
      }
      if (s.next_mol == s.mols.size()) {
        piece = side;
        return false;
      }
      ++search_steps_;
      int const cid = molecules_[s.mols[s.next_mol]].comp_ids[s.next_comp++];
      int const partner = components_[cid].bond_partner;
      if (partner < 0)
        continue;
      ++s.half_edges;
      int const neighbor = comp_to_mol_[partner];
      uint64_t const own = search_epoch_ + static_cast<uint64_t>(side);
      if (search_mark_[neighbor] == own)
        continue;
      if (search_mark_[neighbor] >= search_epoch_)
        return true; // the other search has been here
      search_mark_[neighbor] = own;
      s.mols.push_back(neighbor);
    }
  }

  void split_complex_if_needed(int mol_a, int mol_b, int old_cx) {
    // Search from both ends of the bond; if they are not joined any more,
    // split.  P7: the search also counts the bonds of the piece it finds whole,
    // which divides the cycle count between the two pieces.
    bool prof_sampled = false;
    std::chrono::steady_clock::time_point prof_t_total_start;
    if constexpr (kRemoveBondProfile) {
      remove_profile_.split_calls++;
      prof_sampled = (remove_profile_.split_calls % kRemoveBondProfileSampleEvery) == 0;
      if (prof_sampled) {
        remove_profile_.sampled_calls++;
        prof_t_total_start = std::chrono::steady_clock::now();
      }
    }

    auto& members = complex_members_[old_cx];
    if constexpr (kRemoveBondProfile) {
      int const b = profile_size_bucket(members.size());
      remove_profile_.cx_size_all[b]++;
    }

    if (members.size() <= 1) {
      // Singleton: if we got here via remove_bond, the removed bond was a
      // self-bond on one molecule — that bond was a cycle bond, so the
      // complex's cycle count must drop by 1.
      auto it = cycle_bond_count_.find(old_cx);
      if (it != cycle_bond_count_.end()) {
        if (--it->second <= 0)
          cycle_bond_count_.erase(it);
      }
      if constexpr (kRemoveBondProfile) {
        remove_profile_.singleton_short_circuit++;
        if (prof_sampled) {
          auto t1 = std::chrono::steady_clock::now();
          remove_profile_.total_ns +=
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - prof_t_total_start).count();
        }
      }
      return;
    }

    if constexpr (kRemoveBondProfile) {
      remove_profile_.bfs_calls++;
      int const b = profile_size_bucket(members.size());
      remove_profile_.cx_size_bfs[b]++;
      auto sz = static_cast<uint64_t>(members.size());
      remove_profile_.cx_size_sum_bfs += sz;
      remove_profile_.cx_size_max_bfs = std::max(sz, remove_profile_.cx_size_max_bfs);
    }

    std::chrono::steady_clock::time_point prof_t_bfs_start;
    if constexpr (kRemoveBondProfile) {
      if (prof_sampled)
        prof_t_bfs_start = std::chrono::steady_clock::now();
    }

    int side = 0;
    bool const joined = ends_still_joined(mol_a, mol_b, side);
    PieceSearch const& piece = piece_search_[side];

    std::chrono::steady_clock::time_point prof_t_bfs_end;
    if constexpr (kRemoveBondProfile) {
      if (prof_sampled) {
        prof_t_bfs_end = std::chrono::steady_clock::now();
        remove_profile_.bfs_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(prof_t_bfs_end - prof_t_bfs_start)
                .count();
      }
      auto he = static_cast<uint64_t>(piece_search_[0].half_edges) +
                static_cast<uint64_t>(piece_search_[1].half_edges);
      remove_profile_.half_edges_sum += he;
      remove_profile_.half_edges_max = std::max(he, remove_profile_.half_edges_max);
      remove_profile_.half_edges_hist[profile_size_bucket(he)]++;
    }

    int const old_cycle = cycle_bond_count(old_cx);

    if (joined) {
      // Still connected — removed bond was a cycle bond in the surviving
      // complex, so decrement (|edges| dropped by 1, |vertices| unchanged).
      int const new_cycle = old_cycle - 1;
      if (new_cycle > 0)
        cycle_bond_count_[old_cx] = new_cycle;
      else
        cycle_bond_count_.erase(old_cx);
      if constexpr (kRemoveBondProfile) {
        remove_profile_.cycle_bond_removals++;
        if (prof_sampled) {
          auto t1 = std::chrono::steady_clock::now();
          remove_profile_.total_ns +=
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - prof_t_total_start).count();
        }
      }
      return;
    }

    if constexpr (kRemoveBondProfile) {
      remove_profile_.tree_bond_splits++;
      remove_profile_.cx_size_split[profile_size_bucket(members.size())]++;
    }

    std::chrono::steady_clock::time_point prof_t_part_start;
    if constexpr (kRemoveBondProfile) {
      if (prof_sampled)
        prof_t_part_start = std::chrono::steady_clock::now();
    }

    // Split: the piece found whole gets a new complex, and the rest keep the
    // old one.  The removed bond was a tree edge across the cut, so the cycles
    // of the two pieces add up to the count before it.  The piece's come from
    // its edges - molecules + 1, and the rest have the remainder.
    int const new_cx = next_complex_id_++;
    mark_cx_dirty(new_cx); // the split-off piece is a brand new complex
    std::vector<int>& new_members = complex_members_[new_cx];
    new_members.reserve(piece.mols.size());
    for (int const mid : piece.mols) {
      drop_member(members, mid);
      molecules_[mid].complex_id = new_cx;
      cx_pos_[mid] = static_cast<int>(new_members.size());
      new_members.push_back(mid);
      cx_moves_.push_back(mid);
    }

    int const piece_cycle = (piece.half_edges / 2) - (static_cast<int>(piece.mols.size()) - 1);
    if (old_cycle > piece_cycle)
      cycle_bond_count_[old_cx] = old_cycle - piece_cycle;
    else
      cycle_bond_count_.erase(old_cx);
    if (piece_cycle > 0)
      cycle_bond_count_[new_cx] = piece_cycle;

    if constexpr (kRemoveBondProfile) {
      if (prof_sampled) {
        auto t1 = std::chrono::steady_clock::now();
        remove_profile_.partition_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - prof_t_part_start).count();
        remove_profile_.total_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - prof_t_total_start).count();
      }
    }
  }

  // model_ is a const reference because Engine never owns or rebinds the
  // model — it's passed in from the surrounding Simulator and outlives
  // the Engine for the duration of any session.  Rule-of-zero with a
  // value or unique_ptr would force a copy or move and break that
  // contract.  NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  const Model& model_; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  std::vector<MoleculeInstance> molecules_;
  std::vector<ComponentInstance> components_;
  std::vector<int> comp_to_mol_;
  std::unordered_map<int, std::vector<int>> complex_members_;
  int next_complex_id_ = 0;
  std::vector<std::vector<int>> type_mol_index_;
  // mol_id -> its slot in type_mol_index_[type], or -1 when the molecule
  // is not live.  Sized by the molecule arena's high-water mark, so a
  // reused mol_id slot is already addressable.
  std::vector<int> type_mol_pos_;
  // mol_id -> its slot in complex_members_[its complex], or -1 when the
  // molecule is not live.
  std::vector<int> cx_pos_;
  // Scratch of ends_still_joined.  A molecule is marked with search_epoch_ by
  // the first search and search_epoch_ + 1 by the second.
  PieceSearch piece_search_[2];
  std::vector<uint64_t> search_mark_;
  uint64_t search_epoch_ = 0;
  int64_t search_steps_ = 0;
  int active_mol_count_ = 0;
  std::vector<int> free_mol_ids_;
  std::vector<int> free_comp_ids_;

public:
  // Cx IDs that died (via merge or last-member delete) since the
  // observer (species-obs tracker) last consumed this list.  Cheap
  // side-channel so flush can iterate only the handful of dead cxs
  // instead of the full stored cx_match_count map.
  std::vector<int> cxs_died_;
  void consume_dead_cxs(std::vector<int>& out) {
    out.swap(cxs_died_);
    cxs_died_.clear();
  }

  // Molecules whose complex membership changed since the observer last drained
  // this — a merge moving one side's members, a split moving the severed
  // piece, a birth, or a death.  Issue #33's per-complex reactant tallies are
  // keyed by complex, so they have to learn about these: a molecule far from
  // the edited bond has its complex reassigned without ever entering
  // fire_rule's affected-molecule BFS, which is exactly what a tally keyed off
  // `affected` would miss.
  //
  // Ids only — the reader re-reads the destination from the pool, so this list
  // never has to be replayed in order and a molecule that moved twice in one
  // event settles correctly either way.  The mutators that append here already
  // walk the molecules they are moving, so this costs a push_back and no
  // asymptotics.  Kept unconditional (rather than gated on "some rule needs
  // it") so the pool has no dependency on rule classification; the engine
  // clears it in one branch when no rule counts per complex.
  std::vector<int> cx_moves_;
  void consume_cx_moves(std::vector<int>& out) {
    out.swap(cx_moves_);
    cx_moves_.clear();
  }

  // Cx IDs whose cached canonical label is stale — a structural mutator
  // edited the complex since its label was last (re)computed (issue #9
  // §2 step 5, plan decision #6).  The structural mutators above own the
  // marking: it is pure cx-id bookkeeping with no canonical dependency,
  // so placing it on AgentPool catches every mutation site uniformly
  // (fire_rule's op loop, the add_molecules API, and read_state) instead
  // of relying on each caller to remember.  The label cache itself and
  // the lazy recompute live on Engine::Impl (it owns extract_complex /
  // canonical_label); Engine::Impl::cached_label_of consults this set on
  // read and erases an id once it recomputes.
  //
  // Bounded by the live complex count, not the run length: a mutator
  // that kills a complex (merge / last-member delete) erases its id
  // here, so the set never holds a dead id.  An absent id is treated as
  // dirty too (a just-born complex has no cache entry), so missing a
  // mark for a brand-new complex is harmless; missing one for an *edited
  // existing* complex is the bug the decision-#6 self-check catches.
  std::unordered_set<int> cxs_dirty_;

  // The same marks as `cxs_dirty_`, as a drainable list rather than a
  // set — for an observer that has to SEE each edit rather than ask
  // whether one is outstanding.  Two consumers cannot share the set: it
  // is cleared by whoever reads it first, so the second never learns of
  // the edit.
  //
  // Issue #52's canonical per-complex representative is the consumer: a
  // state change inside a complex reorders its canonical form without
  // moving any molecule between complexes, so `cx_moves_` above never
  // mentions it, yet the molecule that should price the complex has
  // changed.  Gated because it is pure overhead for every other model —
  // the flag is set at rule setup only when some rule needs a canonical
  // representative, which needs a pure-context reactant pattern carrying
  // a per-molecule local function tag.  Duplicates are fine; the reader
  // de-duplicates.
  std::vector<int> cx_edits_;
  bool track_cx_edits_ = false;
  void consume_cx_edits(std::vector<int>& out) {
    out.swap(cx_edits_);
    cx_edits_.clear();
  }

private:
  // O(1) cache-invalidation hook for the structural mutators above: a
  // single set insert per edited complex.  This is the entire event-loop
  // cost the cached-incremental label mode adds (plan §5); canonical
  // labeling itself never runs here.
  void mark_cx_dirty(int cx_id) {
    cxs_dirty_.insert(cx_id);
    if (track_cx_edits_)
      cx_edits_.push_back(cx_id);
  }

  // P7: |edges| - |vertices| + 1 per complex, maintained incrementally.
  // Absent entries mean 0 (tree or unknown complex).
  std::unordered_map<int, int> cycle_bond_count_;

public:
  const RemoveBondProfile& remove_profile() const { return remove_profile_; }
  // How many components the search after the last bond removal looked at.
  int64_t last_search_steps() const { return search_steps_; }

private:
  RemoveBondProfile remove_profile_;
};

} // namespace rulemonkey::engine_detail
