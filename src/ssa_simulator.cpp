// bngsim/src/ssa_simulator.cpp — SSA and PSA stochastic simulators
//
// SSA: Gillespie's direct method with dependency graph + 4-ary sum tree.
// PSA: Partial Scaling Algorithm (Lin, Feng, Hlavacek, J. Chem. Phys. 150, 244101, 2019).
//
// Optimizations:
//   1. Dependency graph: After reaction fires, only recompute propensities
//      for reactions whose propensity is affected by the changed species.
//      O(k) where k ≈ 5–20, instead of O(N) over all reactions.
//   2. 4-ary sum tree: O(log N) reaction selection
//      and O(log N) propensity updates, replacing O(N) linear scan.
//
// Per-instance RNG (std::mt19937_64). Deterministic seeding.
// Simulation time is always tracked so time() expressions stay current.
// (`time` is the only clock symbol; `t` is an ordinary model identifier.)

#include "bngsim/cc_jit.hpp"  // GH #190: system-cc propensity backend (no MIR)
#include "bngsim/mir_jit.hpp" // GH #149: opt-in JIT'd propensity fast path
#include "bngsim/mir_jit_cache.hpp"
#include "bngsim/model.hpp"
#include "bngsim/platform_compat.hpp" // POSIX ssize_t shim for Windows (GH #150)
#include "bngsim/result.hpp"
#include "bngsim/simulator.hpp"
#include "bngsim/types.hpp"
#include "bngsim/wallclock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bngsim {

// Out-of-line, rarely-taken paths kept out of the SSA loop's inlined code.
#if defined(_MSC_VER)
#define BNGSIM_SSA_COLD __declspec(noinline)
#else
#define BNGSIM_SSA_COLD __attribute__((noinline, cold))
#endif
// The same for a lambda, where MSVC takes no attribute (issue #2349).
#if defined(_MSC_VER)
#define BNGSIM_SSA_COLD_LAMBDA
#else
#define BNGSIM_SSA_COLD_LAMBDA __attribute__((noinline, cold))
#endif
// A lambda kept out of line though it is not cold (issue #2349): inlined, the
// refresh after a firing grew the discrete loop past what clang inlines, and a
// model that takes neither branch of it paid 2-5% a firing.
#if defined(_MSC_VER)
#define BNGSIM_SSA_OUT_OF_LINE
#else
#define BNGSIM_SSA_OUT_OF_LINE __attribute__((noinline))
#endif

// ─── Sum tree ────────────────────────────────────────────────────────────────
//
// Supports, for N non-negative weights:
//   - set(i, value): O(log N)
//   - total(): O(1)
//   - find(target): the index whose slice holds target, O(log N)
//
// Used for reaction selection: stores propensities (or scaled propensities
// for PSA), enabling O(log N) sampling instead of O(N) linear scan.
//
// Every internal node is the sum of its children, and an update recomputes
// each node on the leaf's path from them. It used to be a Fenwick tree, whose
// nodes are running sums that an update adjusts by a delta and nothing ever
// re-summed, so each update's rounding stayed in the node for the rest of the
// run (issue #713). A propensity of 1e11 that shared a node with one of 1e-6
// absorbed the small one's first write into its own rounding; when the large
// one decayed to 0 the node kept the residue, 1.1e-16, not 1e-6, and the slow
// channel never fired again, with no warning. A residue of the other sign made
// the total negative, which the loop read as "stuck". Here a node is a fresh
// sum of its current children, so once a large weight is gone, nothing of it
// is left behind.
//
// A leaf's slice is [sum of the weights before it, that sum + its weight). A
// target in [0, total()) therefore never selects a leaf of weight 0: the old
// find took the first index whose running sum reached the target, which for
// target 0 was index 0 whatever its weight.
//
// Why four children: an update's cost is a chain of dependent adds, one per
// level, and the next step reads the root straight away. A binary tree put
// 7 adds on that chain at 97 reactions and cost up to 21% of a step there;
// four children halve the depth, which brings the SSA back to the Fenwick
// tree's speed (0.99x-1.05x of it on the committed SSA suite's small
// networks, 0.8x-0.9x on the large ones).

class SumTree {
  public:
    SumTree() = default;

    // A 4-ary tree: node p's children are 4p-2 .. 4p+1 (the root is 1, its
    // children 2..5), and the leaves are the last level. Four children rather
    // than two halve the depth, which is what an update pays for (see set).
    explicit SumTree(int n) : n_(n) {
        int leaves = 1;
        while (leaves < n) {
            leaves *= 4;
            ++depth_;
        }
        base_ = (leaves - 1) / 3 + 1; // 1-based index of leaf 0
        // Offset by 2 so that every group of four siblings (4p-2 .. 4p+1)
        // starts on a multiple of four doubles.
        node_.assign(static_cast<std::size_t>(base_ + leaves) + 2, 0.0);
    }

    // Set leaf i to value and recompute its ancestors from their children. At
    // each level the sum of the three siblings does not depend on the new
    // value, so only one add per level is on the dependency chain; the running
    // sum is carried in a register. An unchanged value leaves every ancestor as
    // it is: a firing re-sets every reaction that reads a function it moved,
    // and most of those are unchanged.
    void set(int i, double value) {
        int j = base_ + i;
        if (at(j) == value)
            return;
        double v = value;
        at(j) = v;
        while (j > 1) {
            const int w = (j - 2) & 3; // position among its siblings
            const int c0 = j - w;
            v += at(c0 + (w ^ 1)) + (at(c0 + (w ^ 2)) + at(c0 + (w ^ 3)));
            j = (j + 2) >> 2;
            at(j) = v;
        }
    }

    double total() const { return at(1); }

    // The leaf whose slice holds target, for 0 <= target < total().
    int find(double target) const {
        int j = 1;
        for (int d = 0; d < depth_; ++d) {
            const int c0 = 4 * j - 2;
            const double a = at(c0);
            const double ab = a + at(c0 + 1);
            const double abc = ab + at(c0 + 2);
            if (target < a) {
                j = c0;
            } else if (target < ab) {
                target -= a;
                j = c0 + 1;
            } else if (target < abc) {
                target -= ab;
                j = c0 + 2;
            } else {
                target -= abc;
                j = c0 + 3;
            }
        }
        const int i = j - base_;
        if (i < n_ && at(j) > 0.0)
            return i;
        return nearest_positive(i);
    }

    double value(int i) const { return at(base_ + i); }

    int size() const { return n_; }

  private:
    double &at(int j) { return node_[static_cast<std::size_t>(j) + 2]; }
    double at(int j) const { return node_[static_cast<std::size_t>(j) + 2]; }

    // Rounding can carry a target that lies at the very end of the last
    // positive slice past it, into weight-0 leaves: find's prefix sums are not
    // added in the order set formed the node. It belongs to that last positive
    // leaf. Out of line: it is essentially never taken.
    BNGSIM_SSA_COLD int nearest_positive(int i) const {
        for (int k = std::min(i, n_ - 1); k >= 0; --k)
            if (at(base_ + k) > 0.0)
                return k;
        for (int k = i + 1; k < n_; ++k)
            if (at(base_ + k) > 0.0)
                return k;
        return std::min(i, n_ - 1);
    }

    int n_ = 0;
    int depth_ = 0;
    int base_ = 1;
    std::vector<double> node_;
};

// ─── Dependency Graph ────────────────────────────────────────────────────────
//
// Maps species → set of reactions whose propensity depends on that species.
//
// For Elementary rate laws: propensity depends on reactant species only.
// For MichaelisMenten rate laws: propensity depends on reactant species.
// For a rate that reads a function (a Functional rate law, or any rate
//   parameter a function writes): the species it reads, through the
//   functions, observables and derived parameters behind it
//   (NetworkModel::reaction_rate_reads, issue #2349). Where those cannot be
//   named (a rateOf read, a table function), every species in any observable,
//   and every observable and function is refreshed after every firing.
// Under PSA (ProductDeps): every reaction ALSO depends on its product
//   species, because the leap factor iScaling is the min population over
//   reactants ∪ products (GH #14) — a change to a product can change the
//   reaction's scaled propensity. Exact SSA does not add this (products do
//   not enter the raw rate), keeping its recompute set minimal. Nor does the
//   discrete loop under PSA: it keeps the reactions that only make a species in
//   a list of their own (leap_only), since a firing that moves a product moves
//   their leap at most, never their rate (issue #1949).
//
// When a reaction fires, it changes certain species (reactants consumed,
// products produced). We look up all reactions that depend on any changed
// species, giving us the minimal set of propensities to recompute.

// One list of ints per index, end to end in one block: a list is read without
// following a pointer to it, and a network's lists are one allocation.
struct FlatLists {
    struct View {
        const int *first;
        const int *last;
        const int *begin() const { return first; }
        const int *end() const { return last; }
    };
    std::vector<std::size_t> start{0}; // list i is items[start[i]] .. items[start[i + 1]]
    std::vector<int> items;

    View operator[](int i) const {
        const auto k = static_cast<std::size_t>(i);
        return {items.data() + start[k], items.data() + start[k + 1]};
    }
};

// Where a dependency graph puts a reaction's dependency on its products.
enum class ProductDeps {
    None,   // exact SSA: a rate does not read them
    Merged, // PSA's continuous loop: among the affected reactions
    Apart,  // PSA's discrete loop: in leap_only
};

struct DependencyGraph {
    // species_to_reactions[s] = sorted list of 0-based reaction indices
    // whose propensity depends on species s (0-based).
    std::vector<std::vector<int>> species_to_reactions;

    // reaction_to_affected_species[r] = sorted list of 0-based species indices
    // that change when reaction r fires (union of reactants + products, excluding fixed).
    std::vector<std::vector<int>> reaction_to_affected_species;

    // GH #190 — reaction_to_affected_reactions[r] = sorted, deduplicated list of
    // reactions whose propensity must be recomputed after reaction r fires. This
    // is a pure function of topology (the union over r's changed species of
    // species_to_reactions), so it is precomputed ONCE at build() rather than
    // re-derived with a per-step std::sort + std::unique + vector inserts. The
    // SSA hot loop then reads it as a const reference — zero per-step allocation.
    FlatLists reaction_to_affected_reactions;

    // Issue #1949 — leap_only[s]: the reactions whose leap under PSA reads
    // species s, a product, and whose rate does not. Empty unless asked for.
    FlatLists leap_only;

    // has_functional_rates: true if any reaction uses Functional rate laws
    bool has_functional_rates = false;

    // Issue #2349 — what a firing must refresh before the propensities it moves
    // are read again. reads_functions: some propensity reads a function. Then
    // after_fire[r] holds, for a firing of r, the observables and function
    // groups (in evaluation order) that a reaction it affects reads and that
    // the firing can have moved: an observable over a species it changed, a
    // group whose value reads one or the clock. Everything else a propensity
    // reads is as the last refresh left it, its inputs unmoved. refresh_all:
    // what some rate reads could not be decided, so every firing refreshes
    // every observable and function, as before #2349.
    bool reads_functions = false;
    bool refresh_all = false;
    std::vector<NetworkModel::ReadPlan> after_fire;
    // lean_triggers: the model has events, and what their triggers read is
    // decided (trigger_read_plan, not `full`). after_fire then also refreshes
    // what a trigger reads that the firing moved, so the triggers' sweep after
    // a firing reads them without a sync of every slot.
    bool lean_triggers = false;
    NetworkModel::ReadPlan trigger_reads;
    // Of trigger_reads, the groups that read the clock, in evaluation order:
    // what a look at the triggers at another time, the state held, reads again
    // (issue #2349), the rest being as the last refresh left it.
    NetworkModel::ReadPlan trigger_clock;
    // Per event, with lean_triggers: whether its trigger reads the state (a
    // species, an observable, or a function of one). One that reads only the
    // clock and constants cannot move with a firing, only with time, which the
    // window probe reads (issue #2349).
    std::vector<char> trigger_reads_state;

    // Build dependency graph from model. product_deps: whether, and where, to
    // register each reaction's dependency on its product species (under PSA, where
    // iScaling is bounded by the min population over reactants ∪ products).
    // full_refresh (BNGSIM_SSA_FULL_REFRESH, an ablation): the graph before
    // issue #2349, every Functional rate on every species in any observable and
    // every observable and function refreshed after every firing, against
    // which the targeted refresh is held to the same trajectory bit for bit.
    // rates_compiled: the propensities are compiled (issue #2349, part 2), and
    // each computes what it reads from the state itself, so a firing refreshes
    // only what a trigger reads.
    void build(const NetworkModel &model, ProductDeps product_deps, bool full_refresh = false,
               bool rates_compiled = false) {
        const int ns = model.n_species();
        const int nr = model.n_reactions();
        const auto &reactions = model.reactions();
        const auto &species_list = model.species();
        const auto &observables = model.observables();

        has_functional_rates = false;
        reads_functions = false;
        refresh_all = false;
        after_fire.clear();
        lean_triggers = false;
        trigger_reads = {};
        trigger_clock = {};
        trigger_reads_state.clear();
        species_to_reactions.assign(ns, {});
        reaction_to_affected_species.resize(nr);

        // What each rate reads beyond its reactants (issue #2349).
        std::vector<NetworkModel::RateReads> reads = model.reaction_rate_reads();
        if (full_refresh) {
            for (int r = 0; r < nr; ++r) {
                auto &rr = reads[static_cast<std::size_t>(r)];
                rr.reads_functions = reactions[r].rate_law_type == RateLawType::Functional;
                rr.decided = false;
            }
        }
        for (const auto &rr : reads) {
            if (!rr.reads_functions)
                continue;
            reads_functions = true;
            refresh_all = refresh_all || !rr.decided;
        }

        // 1. Determine which species are "observable species" —
        //    species that appear in ANY observable group.
        //    Functional rate laws' propensities depend on these indirectly.
        std::vector<bool> is_observable_species(ns, false);
        for (const auto &obs : observables) {
            for (const auto &entry : obs.entries) {
                int si = entry.species_index - 1; // 1-based → 0-based
                if (si >= 0 && si < ns) {
                    is_observable_species[si] = true;
                }
            }
        }

        // 2. For each reaction, determine propensity dependencies
        std::vector<std::vector<int>> leap_readers(
            product_deps == ProductDeps::Apart ? static_cast<std::size_t>(ns) : 0);
        for (int r = 0; r < nr; ++r) {
            const auto &rxn = reactions[r];

            // Dependencies from reactant species (direct population dependency)
            std::set<int> deps;
            for (int ri : rxn.reactant_indices) {
                int si = ri - 1; // 1-based → 0-based
                if (si >= 0 && si < ns) {
                    deps.insert(si);
                }
            }

            // For MichaelisMenten: also depends on reactant species (already added above)

            if (rxn.rate_law_type == RateLawType::Functional)
                has_functional_rates = true;
            // A rate that reads a function: the species it reads (issue #2349),
            // or, where those cannot be named, every species in any observable.
            const auto &rr = reads[static_cast<std::size_t>(r)];
            if (rr.reads_functions && rr.decided) {
                for (int s : rr.species)
                    if (s >= 0 && s < ns)
                        deps.insert(s);
            } else if (rr.reads_functions) {
                for (int s = 0; s < ns; ++s) {
                    if (is_observable_species[s]) {
                        deps.insert(s);
                    }
                }
            }

            // GH #14 — under PSA the scaled propensity's leap factor (iScaling) is
            // bounded by the min population over reactants ∪ products, so a change
            // to any product population can change this reaction's effective
            // propensity. Register that dependency (PSA only).
            if (product_deps != ProductDeps::None) {
                for (int pi : rxn.product_indices) {
                    int si = pi - 1;
                    if (si < 0 || si >= ns)
                        continue;
                    if (product_deps == ProductDeps::Merged) {
                        deps.insert(si);
                    } else if (deps.count(si) == 0) {
                        auto &made_by = leap_readers[static_cast<std::size_t>(si)];
                        if (made_by.empty() || made_by.back() != r)
                            made_by.push_back(r);
                    }
                }
            }

            // Register this reaction's dependency on each species
            for (int s : deps) {
                species_to_reactions[s].push_back(r);
            }
        }

        leap_only.start.assign(1, 0);
        leap_only.items.clear();
        for (const auto &made_by : leap_readers) {
            leap_only.items.insert(leap_only.items.end(), made_by.begin(), made_by.end());
            leap_only.start.push_back(leap_only.items.size());
        }

        // Remove duplicates in species_to_reactions (shouldn't have any with set, but be safe)
        for (auto &vec : species_to_reactions) {
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
        }

        // 3. For each reaction, determine which species change when it fires
        for (int r = 0; r < nr; ++r) {
            const auto &rxn = reactions[r];
            std::set<int> affected;
            for (int ri : rxn.reactant_indices) {
                int si = ri - 1;
                if (si >= 0 && si < ns && !species_list[si].fixed) {
                    affected.insert(si);
                }
            }
            for (int pi : rxn.product_indices) {
                int si = pi - 1;
                if (si >= 0 && si < ns && !species_list[si].fixed) {
                    affected.insert(si);
                }
            }
            reaction_to_affected_species[r].assign(affected.begin(), affected.end());
        }

        // 4. GH #190 — precompute the per-fired-reaction affected-reaction sets.
        //    For each reaction r, the reactions needing a propensity refresh after
        //    r fires are the union, over r's changed species, of species_to_reactions.
        //    Topology is fixed for the run, so derive each sorted/deduped set once
        //    here instead of re-deriving it (clear + insert + sort + unique) every
        //    step in the hot loop.
        std::size_t with_repeats = 0;
        for (int r = 0; r < nr; ++r)
            for (int s : reaction_to_affected_species[r])
                with_repeats += species_to_reactions[s].size();
        auto &starts = reaction_to_affected_reactions.start;
        auto &items = reaction_to_affected_reactions.items;
        starts.assign(1, 0);
        starts.reserve(static_cast<std::size_t>(nr) + 1);
        items.clear();
        items.reserve(with_repeats);
        for (int r = 0; r < nr; ++r) {
            const auto from = static_cast<std::ptrdiff_t>(items.size());
            for (int s : reaction_to_affected_species[r]) {
                const auto &rxns = species_to_reactions[s];
                items.insert(items.end(), rxns.begin(), rxns.end());
            }
            std::sort(items.begin() + from, items.end());
            items.erase(std::unique(items.begin() + from, items.end()), items.end());
            starts.push_back(items.size());
        }

        // 5. Issue #2349 — per fired reaction, the observables and function
        //    groups to refresh before what the firing moved is read again: of
        //    those an affected propensity reads (and, where the triggers'
        //    sweep follows every firing, those a trigger reads), an observable
        //    over a species the firing changed, and a group whose value reads
        //    one or the clock (a rate held between breakpoints reads its value
        //    at the firing, as the full refresh read it). A group or observable
        //    left out has inputs the firing did not move, so it holds what the
        //    last refresh (or sync) gave it.
        if (model.n_events() > 0 && !full_refresh) {
            const NetworkModel::ReadPlan &tp = model.trigger_read_plan();
            lean_triggers = !tp.full;
            if (lean_triggers)
                trigger_reads = tp;
        }
        const bool for_rates = reads_functions && !refresh_all && !rates_compiled;
        if (!for_rates && !lean_triggers)
            return;
        const std::vector<NetworkModel::GroupReads> groups = model.function_group_reads();
        if (lean_triggers) {
            for (int g : trigger_reads.groups)
                if (groups[static_cast<std::size_t>(g)].clock)
                    trigger_clock.groups.push_back(g);
            // The plan is transitive: its observables and species include those
            // the functions it reads read.
            const auto &events = model.events();
            trigger_reads_state.assign(events.size(), 1);
            for (std::size_t ei = 0; ei < events.size(); ++ei) {
                const NetworkModel::ReadPlan &tp1 =
                    model.kept_read_plan({events[ei].trigger_expr_idx});
                trigger_reads_state[ei] =
                    tp1.full || !tp1.observables.empty() || !tp1.species.empty() ? 1 : 0;
            }
        }
        const auto &obs_list = observables;
        std::vector<int> stamp(static_cast<std::size_t>(ns), -1);
        std::vector<int> obs_seen(obs_list.size(), -1), group_seen(groups.size(), -1);
        after_fire.assign(static_cast<std::size_t>(nr), {});
        for (int q = 0; q < nr; ++q) {
            for (int s : reaction_to_affected_species[q])
                stamp[s] = q;
            const auto moved = [&](const std::vector<int> &sp) {
                for (int s : sp)
                    if (s >= 0 && s < ns && stamp[s] == q)
                        return true;
                return false;
            };
            auto &plan = after_fire[static_cast<std::size_t>(q)];
            const auto add = [&](const NetworkModel::ReadPlan &reads_of) {
                for (int o : reads_of.observables) {
                    const auto oi = static_cast<std::size_t>(o);
                    if (obs_seen[oi] == q)
                        continue;
                    obs_seen[oi] = q;
                    bool hit = false;
                    for (const auto &entry : obs_list[oi].entries) {
                        const int si = entry.species_index - 1;
                        hit = hit || (si >= 0 && si < ns && stamp[si] == q);
                    }
                    if (hit)
                        plan.observables.push_back(o);
                }
                for (int g : reads_of.groups) {
                    const auto gi = static_cast<std::size_t>(g);
                    if (group_seen[gi] == q)
                        continue;
                    group_seen[gi] = q;
                    if (groups[gi].clock || moved(groups[gi].species))
                        plan.groups.push_back(g);
                }
            };
            if (for_rates)
                for (int a : reaction_to_affected_reactions[q])
                    if (reads[static_cast<std::size_t>(a)].reads_functions)
                        add(reads[static_cast<std::size_t>(a)].plan);
            if (lean_triggers)
                add(trigger_reads);
            std::sort(plan.observables.begin(), plan.observables.end());
            std::sort(plan.groups.begin(), plan.groups.end());
        }
        // Nothing to refresh after any firing (compiled rates, triggers that
        // read only the clock): no refresh is called (issue #2349). Not where a
        // trigger reads a species by name: the refresh writes the species a
        // firing moved into the slots it reads, which no plan lists.
        if (!for_rates && trigger_reads.species.empty() &&
            std::all_of(after_fire.begin(), after_fire.end(), [](const NetworkModel::ReadPlan &p) {
                return !p.full && p.observables.empty() && p.groups.empty() &&
                       p.functions.empty() && p.species.empty();
            }))
            after_fire.clear();
    }

    // GH #190 — reactions needing a propensity recompute after `fired` executes:
    // a view of the list precomputed at build() (sorted, deduped), so the SSA
    // hot loop allocates and sorts nothing per step.
    FlatLists::View affected_reactions(int fired) const {
        return reaction_to_affected_reactions[fired];
    }
};

// ─── Mass-action rate table ──────────────────────────────────────────────────
//
// The propensity of a plain mass-action reaction is a rate constant, its
// reactants' counts and a volume, multiplied together. compute_rxn_rate
// (model.cpp) finds them through the reaction's record, over 300 bytes with its
// lists on the heap, and through the records of its parameters and species. On
// a network of 3,680 reactions, where a firing moves 57 propensities, reading
// those was most of the run. The discrete loop reads them from here instead,
// 32 bytes a reaction.
//
// The arithmetic is compute_rxn_rate's, in its order: the species factor is
// multiplied out first, the rate by it, then by the volume. So a rate taken from
// the table is the same double, and a run is the same run.
//
// A reaction is held only where nothing but a species count can move its rate
// during a run. Any other reaction, and a held one whose rate is negative or not
// a number at some state, is left to set_propensity.
class RateTable {
  public:
    // Lay the table out for the model as it stands. `left_out`: reactions whose
    // rate is held between breakpoints, which the loop re-reads itself. The
    // state the rates are read from has one slot past the species, holding 1:
    // what a row with fewer than two reactants reads for the missing ones.
    void build(const NetworkModel &model, const std::vector<char> &left_out);

    // How many reactions the table holds.
    int size() const { return n_held_; }

    bool holds(int r) const { return rows_[static_cast<std::size_t>(r)].first != NOT_HELD; }

    // Whether a parameter the rows were made from has another value now.
    bool stale(const std::vector<Parameter> &params) const {
        for (const auto &[k, value] : made_from_)
            if (!(params[static_cast<std::size_t>(k)].value == value))
                return true;
        return false;
    }

    // Reaction r's propensity at state x, or a NaN where the table does not hold
    // it.
    double rate(int r, const double *x) const {
        const Row &w = rows_[static_cast<std::size_t>(r)];
        if (w.first >= 0)
            return w.k * (x[w.first] * (x[w.second] - w.offset)) * w.volume;
        return w.first == WIDE ? wide_rate(w, x) : std::numeric_limits<double>::quiet_NaN();
    }

    // A propensity the loop can take as it is: not negative (such a reaction
    // fires in reverse) and a number.
    static bool plain(double a) { return a >= 0.0 && a <= std::numeric_limits<double>::max(); }

    // Set the propensities of the reactions [q, last) from state x, in order, up
    // to the first that is not plain, and return where that is. In order: a node
    // of the sum tree is added up starting from the child set last, so another
    // order would round it differently. Out of line, so that the loop is compiled
    // as the few instructions it is and not as part of run_internal.
    BNGSIM_SSA_OUT_OF_LINE const int *refresh(const int *q, const int *last, const double *x,
                                              int *dir, SumTree &tree) const {
        for (; q != last; ++q) {
            const double a = rate(*q, x);
            if (!plain(a))
                break;
            dir[*q] = 1;
            tree.set(*q, a);
        }
        return q;
    }

  private:
    // Two reactant slots: k * (x[first] * (x[second] - offset)) * volume.
    // `offset` is 1/V where both are one species, the count its second molecule
    // is drawn from being one less. Three or more reactants, or a species read as
    // an amount in a volume other than 1, have a list of slots of their own:
    // `first` is WIDE and `second` says which.
    struct Row {
        double k = 0.0; // the rate constant times the statistical factor
        double volume = 1.0;
        double offset = 0.0;
        std::int32_t first = NOT_HELD;
        std::int32_t second = 0;
    };
    struct Slot {
        int species;
        double offset; // j/V for the j-th molecule of the species
        double scale;  // V where the species is read as an amount
    };
    static constexpr std::int32_t WIDE = -1;
    static constexpr std::int32_t NOT_HELD = -2;

    BNGSIM_SSA_OUT_OF_LINE double wide_rate(const Row &w, const double *x) const {
        double factor = 1.0;
        const auto i = static_cast<std::size_t>(w.second);
        for (std::size_t j = wide_start_[i]; j < wide_start_[i + 1]; ++j)
            factor *= (x[wide_[j].species] - wide_[j].offset) * wide_[j].scale;
        return w.k * factor * w.volume;
    }

    std::vector<Row> rows_;
    std::vector<Slot> wide_;
    std::vector<std::size_t> wide_start_;
    std::vector<std::pair<int, double>> made_from_; // (parameter, its value)
    int n_held_ = 0;
};

void RateTable::build(const NetworkModel &model, const std::vector<char> &left_out) {
    const auto &reactions = model.reactions();
    const auto &params = model.parameters();
    const auto &species = model.species();
    const auto &reads = model.reaction_rate_reads();
    const int np = static_cast<int>(params.size());
    const int one = static_cast<int>(species.size()); // the slot that holds 1
    rows_.assign(reactions.size(), Row{});
    wide_.clear();
    wide_start_.assign(1, 0);
    made_from_.clear();
    n_held_ = 0;
    std::vector<char> seen(params.size(), 0);
    const auto made_from = [&](int k) {
        if (k < 0 || k >= np || seen[static_cast<std::size_t>(k)])
            return;
        seen[static_cast<std::size_t>(k)] = 1;
        made_from_.emplace_back(k, params[static_cast<std::size_t>(k)].value);
    };
    for (std::size_t r = 0; r < reactions.size(); ++r) {
        const Reaction &rxn = reactions[r];
        const int k = rxn.rate_param_idx0;
        if (rxn.rate_law_type != RateLawType::Elementary || !rxn.apply_species_factor ||
            rxn.is_rate_rule_ode || rxn.ode_only || rxn.ssa_live_volume_idx0 >= 0 ||
            !rxn.ssa_live_volume_terms.empty() || !rxn.ssa_falling_factorial.empty() ||
            reads[r].reads_functions || left_out[r] || k < 0 || k >= np)
            continue;
        Row &w = rows_[r];
        w.k = params[static_cast<std::size_t>(k)].value * rxn.stat_factor;
        const int v = rxn.ssa_volume_param_idx0;
        w.volume =
            v >= 0 && v < np ? params[static_cast<std::size_t>(v)].value : rxn.ssa_volume_factor;
        made_from(k);
        made_from(v);
        ++n_held_;
        // The slots in the order compute_rxn_rate multiplies them.
        const std::size_t from = wide_.size();
        bool scaled = false;
        for (const auto &[si, count] : rxn.reactant_multiplicities) {
            const Species &sp = species[static_cast<std::size_t>(si)];
            const double scale = sp.amount_valued ? sp.volume_factor : 1.0;
            scaled = scaled || scale != 1.0;
            for (int j = 0; j < count; ++j)
                wide_.push_back(
                    {si, j == 0 ? 0.0 : static_cast<double>(j) / sp.volume_factor, scale});
            made_from(sp.volume_param_idx0);
        }
        const std::size_t n = wide_.size() - from;
        if (scaled || n > 2) {
            w.first = WIDE;
            w.second = static_cast<std::int32_t>(wide_start_.size() - 1);
            wide_start_.push_back(wide_.size());
            continue;
        }
        w.first = n > 0 ? wide_[from].species : one;
        w.second = n > 1 ? wide_[from + 1].species : one;
        w.offset = n > 1 ? wide_[from + 1].offset : 0.0;
        wide_.resize(from);
    }
}

// ─── What a firing changes ───────────────────────────────────────────────────
//
// For each reaction, the species one firing moves, in the order the reaction
// names them, with how many molecules it takes and gives of each. Fixed species
// are left out. Laid out flat, for the reason the rate table is.
class FiringChanges {
  public:
    struct Change {
        double volume; // the species' volume_factor
        std::int32_t species;
        std::int32_t taken;
        std::int32_t given;
    };
    struct View {
        const Change *first;
        const Change *last;
        const Change *begin() const { return first; }
        const Change *end() const { return last; }
    };

    // Lay the list out for the model, where it is not laid out for it already:
    // a network's reactions and fixed species do not change, so between runs
    // only a species' volume can.
    void refresh(const NetworkModel &model) {
        if (n_species_ != model.n_species() ||
            start_.size() != static_cast<std::size_t>(model.n_reactions()) + 1 ||
            stale(model.species()))
            build(model);
    }

    View operator[](int r) const {
        const auto k = static_cast<std::size_t>(r);
        return {items_.data() + start_[k], items_.data() + start_[k + 1]};
    }

  private:
    void build(const NetworkModel &model) {
        const auto &species = model.species();
        const int ns = static_cast<int>(species.size());
        n_species_ = -1; // until it is whole
        start_.assign(1, 0);
        items_.clear();
        can_move_.clear();
        for (int si = 0; si < ns; ++si) {
            const Species &sp = species[static_cast<std::size_t>(si)];
            if (sp.volume_param_idx0 >= 0 && !sp.fixed)
                can_move_.emplace_back(si, sp.volume_factor);
        }
        for (const Reaction &rxn : model.reactions()) {
            const std::size_t from = items_.size();
            const auto add = [&](int si, int taken, int given) {
                if (si < 0 || si >= ns || species[static_cast<std::size_t>(si)].fixed)
                    return;
                for (std::size_t j = from; j < items_.size(); ++j)
                    if (items_[j].species == si) {
                        items_[j].taken += taken;
                        items_[j].given += given;
                        return;
                    }
                items_.push_back(
                    {species[static_cast<std::size_t>(si)].volume_factor, si, taken, given});
            };
            for (int ri : rxn.reactant_indices)
                add(ri - 1, 1, 0);
            for (int pi : rxn.product_indices)
                add(pi - 1, 0, 1);
            start_.push_back(items_.size());
        }
        n_species_ = ns;
    }

    // Whether a species' volume has another value now. Asked at every row of a
    // run with a stop condition, so it reads only the volumes that a parameter
    // sets, the only ones that can have moved, and each once.
    bool stale(const std::vector<Species> &species) const {
        return std::any_of(can_move_.begin(), can_move_.end(), [&](const auto &was) {
            return was.second != species[static_cast<std::size_t>(was.first)].volume_factor;
        });
    }

    int n_species_ = -1; // of the model it is laid out for
    std::vector<std::size_t> start_{0};
    std::vector<Change> items_;
    std::vector<std::pair<int, double>> can_move_; // (species, its volume)
};

// ─── SsaSimulator::Impl ─────────────────────────────────────────────────────

// "R<index> (A + B -> C)": the label a reaction is reported under — the .net's
// 1-based index, then the reaction written in species names. Shared by the
// GH #110 reverse-fire diagnostic and the GH #616 reaction-statistics axis.
static std::string reaction_label(const NetworkModel &model, const Reaction &rxn) {
    const auto &names = model.species_names();
    auto join = [&](const std::vector<int> &idx1) {
        std::string s;
        for (int idx : idx1) {
            if (idx <= 0)
                continue; // a .net null species ("0" on the reaction line)
            if (!s.empty())
                s += " + ";
            int si = idx - 1;
            s += (si < static_cast<int>(names.size())) ? names[si] : "?";
        }
        return s.empty() ? std::string("0") : s;
    };
    return "R" + std::to_string(rxn.index) + " (" + join(rxn.reactant_indices) + " -> " +
           join(rxn.product_indices) + ")";
}

static double storage_to_count(double storage_value, double volume_factor);

// Issue #1211 — the species the reaction's rate law reads, with their values at
// the refusal, so the message shows the state the law was undefined at (a count
// of 0 under a division or a log) without a rerun. Zero and non-finite values
// come first, then the rest, at most eight in all and a count of the remainder:
// a functional law over an observable reads every species in it, and on a large
// network the one zero would be buried. Counts are derived from the storage
// value as the trajectory derives them; a slot that is not a count (a rule
// target, a volume) is printed as stored. Empty for the total (r < 0) and when
// the law's reads cannot be decided (a rateOf read, or a table function indexed
// by something that is neither the time, a parameter nor an observable).
BNGSIM_SSA_COLD static std::string law_state_at_refusal(const NetworkModel &model, int r,
                                                        const std::vector<double> &conc,
                                                        const std::vector<char> &is_count) {
    std::vector<int> sup;
    if (r < 0 || r >= static_cast<int>(model.reactions().size()))
        return "";
    // False means the set cannot be decided: what `sup` then holds is partial,
    // and a partial list would read as the whole one, so nothing is named.
    if (!model.reaction_rate_species_support(r, sup))
        return "";
    const auto &names = model.species_names();
    const auto &species_list = model.species();
    std::vector<std::pair<int, double>> values;
    for (int si : sup) {
        if (si < 0 || si >= static_cast<int>(names.size()) || si >= static_cast<int>(conc.size()))
            continue;
        const double v = (si < static_cast<int>(is_count.size()) && is_count[si])
                             ? storage_to_count(conc[si], species_list[si].volume_factor)
                             : conc[si];
        values.emplace_back(si, v);
    }
    // The telling values first, in a stable order: the rest keep the read set's order.
    std::stable_partition(values.begin(), values.end(), [](const std::pair<int, double> &p) {
        return p.second == 0.0 || !std::isfinite(p.second);
    });
    constexpr size_t kShown = 8;
    std::string s;
    for (size_t i = 0; i < values.size() && i < kShown; ++i) {
        char buf[48];
        std::snprintf(buf, sizeof buf, "%.15g", values[i].second);
        if (!s.empty())
            s += ", ";
        s += names[static_cast<size_t>(values[i].first)] + " = " + buf;
    }
    if (values.size() > kShown)
        s += ", and " + std::to_string(values.size() - kShown) + " more";
    return s.empty() ? std::string() : ", with " + s;
}

// Issue #809 — refuse a NaN or infinite propensity, naming the reaction (or,
// with r < 0, the total) and the time. Out of line and cold: it is reached at
// most once per run, and building the message inside the SSA loop's lambdas
// made them too large to inline, which cost 8-22% on small networks.
[[noreturn]] BNGSIM_SSA_COLD static void
throw_nonfinite_propensity(const NetworkModel &model, int r, double value, double t_at, bool psa,
                           const std::string &state = std::string()) {
    // Spelled out for NaN and infinity: glibc prints a NaN whose sign bit is
    // set as "-nan" and macOS prints "nan", and the message should not depend
    // on the platform (or on the sign bit, which carries no meaning).
    auto num = [](double v) {
        if (std::isnan(v))
            return std::string("nan");
        if (std::isinf(v))
            return std::string(v > 0 ? "inf" : "-inf");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        return std::string(buf);
    };
    const std::string what = r >= 0 ? "the propensity of reaction " +
                                          reaction_label(model, model.reactions()[r]) + " is " +
                                          num(value)
                                    : "the total propensity is " + num(value) +
                                          " (every reaction's is finite; their sum overflowed)";
    throw std::runtime_error(
        std::string(psa ? "PSA: " : "SSA: ") + what + " at t = " + num(t_at) + state +
        ". A rate law that evaluates to NaN or infinity has no stochastic meaning: check its "
        "parameters and functions at this state (for example a sqrt or log of a negative value, "
        "a division by zero, or a table function read at a NaN index).");
}

struct SsaSimulator::Impl {
    NetworkModel &model;

    // GH #135 (fix 1a) — the dependency graph is a pure function of the model
    // topology (reactions, observable membership, fixed-species flags), which is
    // fixed for a simulator's lifetime: it binds one model reference at
    // construction. Building it (sets, sorts, the functional-rate all-observable-
    // species expansion) is O(nr·deps) and was previously redone on every run().
    // For an SSA ensemble that re-runs the same simulator across replicates this
    // dominated the per-replicate cost on low-activity models, where the step
    // loop barely runs. Cache it here, build lazily on first run, and reuse it.
    // The sum tree holds per-state propensities and is still built per-run
    // (its O(nr) allocation is trivial next to the graph build).
    // Issue #718 — which state slots hold molecule counts (1) rather than a
    // continuous quantity (0). Structural like the graph, so built once.
    std::vector<char> count_slot;

    DependencyGraph dep_graph;
    bool dep_graph_built = false;
    int dep_graph_ns = -1; // topology fingerprint guarding stale reuse
    int dep_graph_nr = -1;
    // GH #14 — PSA adds product-population deps
    ProductDeps dep_graph_products = ProductDeps::None;
    // Issue #2349 — the graph follows what each rate reads through the model's
    // functions and derived parameters, which a set_param (detaching a derived
    // parameter) or a replaced function body can change between runs.
    std::uint64_t dep_graph_epoch = 0;
    bool dep_graph_full_refresh = false;   // BNGSIM_SSA_FULL_REFRESH, see build()
    bool dep_graph_rates_compiled = false; // issue #2349, part 2: see build()

    // GH #190 — path to the cc-compiled value-specialized propensity-vector .so
    // (symbol bngsim_ssa_propensities), produced by the Python codegen layer
    // (_codegen.prepare_ssa_propensity_lib) and content-cached on disk. When set
    // and the model is recompute-all eligible (pure mass-action exact SSA, no
    // events, small nr), run_internal loads it and takes the RR-style
    // recompute-all + flat-scan loop by DEFAULT — no MIR required. Empty ⇒ the
    // model wasn't eligible / codegen was skipped, and the incremental sum-tree
    // path runs unchanged.
    std::string propensity_lib_path;
    // The library at propensity_lib_path, opened once and kept across runs:
    // opened and closed per run it cost 0.8 ms a run (issue #2349), which a
    // short run, or a batch row, paid whole.
    // Its symbols are looked up once, when it opens.
    std::unique_ptr<DynamicLibrary> propensity_lib;
    std::string propensity_lib_open_path;
    struct PropensityLibSymbols {
        void (*vector)(const double *, const double *, double *) = nullptr;
        double (*per_reaction)(int, const double *, const double *) = nullptr;
        int (*shape)(int) = nullptr;
        // Which reactions per_reaction computes (issue #2349): those whose rate
        // reads a function. The engine computes the rest itself.
        const unsigned char *serves = nullptr;
    } propensity_lib_symbols;
    // The library, model definitions and parameter snapshot at which every
    // case of the library last agreed with the interpreter (issue #2349; see
    // compiled_propensities_agree). Empty until then, and after a mismatch.
    std::string agreed_lib_path;
    std::uint64_t agreed_epoch = 0;
    std::vector<double> agreed_params;
    // The library's cases whose rate reads a function, found at that check.
    std::vector<int> agreed_function_cases;
    const PropensityLibSymbols *open_propensity_lib() {
        if (propensity_lib_path.empty())
            return nullptr;
        if (!propensity_lib || propensity_lib_open_path != propensity_lib_path) {
            propensity_lib.reset();
            propensity_lib_symbols = {};
            propensity_lib = std::make_unique<DynamicLibrary>(propensity_lib_path);
            propensity_lib_open_path = propensity_lib_path;
            auto &sym = propensity_lib_symbols;
            sym.vector =
                propensity_lib->try_symbol<decltype(sym.vector)>("bngsim_ssa_propensities");
            sym.per_reaction =
                propensity_lib->try_symbol<decltype(sym.per_reaction)>("bngsim_ssa_propensity");
            sym.shape =
                propensity_lib->try_symbol<decltype(sym.shape)>("bngsim_ssa_propensity_shape");
            sym.serves =
                propensity_lib->try_symbol<decltype(sym.serves)>("bngsim_ssa_propensity_serves");
        }
        return &propensity_lib_symbols;
    }
    // Issue #1213 — see SsaSimulator::set_codegen.
    bool codegen_enabled = true;

    // Issue #719 — see SsaSimulator::set_breakpoints. Sorted, unique.
    std::vector<double> breakpoints;
    // Functions constant in time between the breakpoints (set_piecewise_constant_functions).
    std::vector<std::string> pc_functions;
    // Events whose trigger text is constant in time between the breakpoints
    // (set_piecewise_constant_triggers).
    std::vector<int> pc_triggers;
    // Every time one of their conditions changes, unfolded (see the setter).
    std::vector<double> pc_trigger_stops;
    // Those of pc_triggers whose thresholds are themselves among the stops.
    std::vector<int> placed_triggers;
    // What the last run made of them (SsaSimulator::held_triggers).
    std::vector<int> held_triggers;
    long held_reads = 0;
    // What each reaction's firing changes, kept across runs for the reason the
    // dependency graph is.
    FiringChanges firing_changes;

    // How many reactions the last run took from its rate table
    // (SsaSimulator::rate_table_size).
    int rate_table_size = 0;

    // GH #616 — record per-reaction firing counts and propensity integrals at
    // every output time (set_record_reaction_stats). The labels the result
    // reports the reaction axis under are built once per simulator, on the
    // first run that asks for them.
    bool record_reaction_stats = false;
    std::vector<std::string> reaction_labels;

    Impl(NetworkModel &m) : model(m) {}

    // Build the dependency graph if not already cached for the current topology.
    // The (ns, nr) fingerprint defends against a model whose structure changed
    // under the simulator (unusual — topology is normally fixed once loaded).
    DependencyGraph &dependency_graph(ProductDeps product_deps, bool rates_compiled) {
        const int ns = model.n_species();
        const int nr = model.n_reactions();
        const std::uint64_t epoch = model.definitions_epoch();
        const char *fr = std::getenv("BNGSIM_SSA_FULL_REFRESH");
        const bool full_refresh = fr && fr[0] != '\0' && fr[0] != '0';
        if (!dep_graph_built || dep_graph_ns != ns || dep_graph_nr != nr ||
            dep_graph_products != product_deps || dep_graph_epoch != epoch ||
            dep_graph_full_refresh != full_refresh || dep_graph_rates_compiled != rates_compiled) {
            dep_graph.build(model, product_deps, full_refresh, rates_compiled);
            dep_graph_built = true;
            dep_graph_ns = ns;
            dep_graph_nr = nr;
            dep_graph_products = product_deps;
            dep_graph_epoch = epoch;
            dep_graph_full_refresh = full_refresh;
            dep_graph_rates_compiled = rates_compiled;
        }
        return dep_graph;
    }
};

// The molecule count a stored value stands for (issue #692): storage is n/V, so
// n = c·V, which lands within rounding of a whole number when n is one. Such a
// count is put back on the whole number; a fractional one (an event can assign
// it) is returned as it is. `+ 0.0` turns a -0.0 into 0.
static double storage_to_count(double storage_value, double volume_factor) {
    const double n = storage_value * volume_factor;
    const double whole = std::round(n);
    if (std::fabs(n - whole) <=
        8.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(whole)))
        return whole + 0.0;
    return n;
}

static double round_initial_population_to_storage(double storage_value, double volume_factor) {
    if (!std::isfinite(storage_value) || !std::isfinite(volume_factor) || volume_factor <= 0.0) {
        return storage_value;
    }

    double amount = storage_value * volume_factor;
    double rounded_amount = (amount >= 0.0) ? std::floor(amount + 0.5) : std::ceil(amount - 0.5);
    return rounded_amount / volume_factor;
}

// ─── Public interface ────────────────────────────────────────────────────────

SsaSimulator::SsaSimulator(NetworkModel &model) : impl_(std::make_unique<Impl>(model)) {}

SsaSimulator::~SsaSimulator() = default;

void SsaSimulator::set_record_reaction_stats(bool enabled) {
    impl_->record_reaction_stats = enabled;
}

void SsaSimulator::set_piecewise_constant_functions(const std::vector<std::string> &names) {
    impl_->pc_functions = names;
}

void SsaSimulator::set_piecewise_constant_triggers(const std::vector<int> &events,
                                                   const std::vector<double> &stops,
                                                   const std::vector<int> &placed) {
    impl_->pc_triggers = events;
    impl_->placed_triggers = placed;
    impl_->pc_trigger_stops.clear();
    for (double x : stops)
        if (std::isfinite(x))
            impl_->pc_trigger_stops.push_back(x);
}

std::vector<int> SsaSimulator::held_triggers() const { return impl_->held_triggers; }
long SsaSimulator::held_trigger_reads() const { return impl_->held_reads; }
int SsaSimulator::rate_table_size() const { return impl_->rate_table_size; }

void SsaSimulator::set_breakpoints(const std::vector<double> &times) {
    auto &bp = impl_->breakpoints;
    bp.clear();
    for (double x : times)
        if (std::isfinite(x))
            bp.push_back(x);
    std::sort(bp.begin(), bp.end());
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
}

void SsaSimulator::set_propensity_library(const std::string &so_path) {
    impl_->propensity_lib_path = so_path;
}

void SsaSimulator::set_codegen(bool enabled) { impl_->codegen_enabled = enabled; }

// A run that raises leaves the model as it found it. The loop writes its
// running state into the model as it goes (the species it syncs for observables,
// functions and triggers, and the clock), so a run stopped part way, by a
// timeout or a refusal, left a mid-run state under a clock and events still at
// t_start, and the next run continued from it with no error.
template <class Run> static Result restoring_on_raise(NetworkModel &model, Run &&run) {
    auto &species = const_cast<std::vector<Species> &>(model.species());
    std::vector<double> conc(species.size());
    for (std::size_t i = 0; i < species.size(); ++i)
        conc[i] = species[i].concentration;
    const double t0 = model.current_time();
    try {
        return run();
    } catch (...) {
        for (std::size_t i = 0; i < species.size(); ++i)
            species[i].concentration = conc[i];
        model.set_current_time(t0);
        model.update_observables(conc.data());
        model.evaluate_functions(t0);
        throw;
    }
}

// Issue #2352: the cap on a run's firings as the loops read it, INT64_MAX where
// none is set. run_network reads -M 0 as "fire nothing" and floors a fraction;
// here a cap is a whole number of firings, 1 or more, or it is refused. A cap
// with a stop (issue #2018), which is asked at the grid's rows, is refused: the
// row a cap adds is not one of them.
static std::int64_t checked_step_cap(const char *where, std::optional<std::int64_t> max_sim_steps,
                                     const StopCheck &stop) {
    if (!max_sim_steps)
        return std::numeric_limits<std::int64_t>::max();
    if (*max_sim_steps < 1)
        throw std::invalid_argument(std::string(where) + ": max_sim_steps must be 1 or more, got " +
                                    std::to_string(*max_sim_steps) +
                                    ". Leave it unset for a run with no cap.");
    if (stop)
        throw std::invalid_argument(std::string(where) +
                                    ": max_sim_steps cannot be given together with a stop "
                                    "condition, which is asked at the grid's rows.");
    return *max_sim_steps;
}

// Issue #2352: the firings between two rows a run writes at firings, as the
// loops read it, INT64_MAX where none is set. run_network reads -I 0 as a step
// limit that never advances and floors a fraction; here it is a whole number
// of firings, 1 or more, or it is refused. So is one given with a stop (issue
// #2018), which is asked at the grid's rows: these rows are not among them.
static std::int64_t checked_step_interval(const char *where,
                                          std::optional<std::int64_t> output_step_interval,
                                          const StopCheck &stop) {
    if (!output_step_interval)
        return std::numeric_limits<std::int64_t>::max();
    if (*output_step_interval < 1)
        throw std::invalid_argument(std::string(where) +
                                    ": output_step_interval must be 1 or more, got " +
                                    std::to_string(*output_step_interval) +
                                    ". Leave it unset for a run with no rows between the grid's.");
    if (stop)
        throw std::invalid_argument(std::string(where) +
                                    ": output_step_interval cannot be given together with a "
                                    "stop condition, which is asked at the grid's rows.");
    return *output_step_interval;
}

// Issue #2352: a run's stop_if as the loops read it, the id of the expression
// in the model's evaluator, or -1 where none is given. The text is compiled as
// a function body of the model is (NetworkModel::compiled_expression: once a
// text, the same id after), so it reads the observables, the parameters, the
// functions and time() as one does. A text that is blank or does not compile
// is refused, and so is one given with a stop (issue #2018), which is asked at
// the grid's rows. So is any stop_if on a model with a concentration species in
// a compartment whose size moves during the run (issue #1464): the condition
// would read its stored count over the load-time size, not the value the
// result reports, and the loader refuses every other such reader.
static int checked_stop_if(NetworkModel &model, const char *where,
                           const std::optional<std::string> &stop_if, const StopCheck *stop) {
    if (!stop_if)
        return -1;
    if (stop_if->find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::invalid_argument(std::string(where) +
                                    ": stop_if is empty. Leave it unset for a run with no "
                                    "condition.");
    if (stop != nullptr && *stop)
        throw std::invalid_argument(std::string(where) +
                                    ": stop_if cannot be given together with a stop "
                                    "condition, which is asked at the grid's rows.");
    for (const auto &sp : model.species())
        if (sp.ssa_live_volume_idx0 >= 0 || sp.ssa_live_volume_param_idx0 >= 0)
            throw std::invalid_argument(
                std::string(where) + ": stop_if is not supported for a model whose species '" +
                sp.name +
                "' is reported in a compartment whose size moves during the run: "
                "the condition would read its stored count, not the value the result reports.");
    try {
        return model.compiled_expression(*stop_if);
    } catch (const std::exception &e) {
        throw std::invalid_argument(std::string(where) + ": stop_if '" + *stop_if +
                                    "' is not an expression of this model: " + e.what());
    }
}

void SsaSimulator::check_stop_if(const std::string &stop_if) {
    checked_stop_if(impl_->model, "SsaSimulator::check_stop_if", stop_if, nullptr);
}

Result SsaSimulator::run(const TimeSpec &times, uint64_t seed, double timeout_seconds,
                         const StopCheck &stop, std::optional<std::int64_t> max_sim_steps,
                         const std::optional<std::string> &stop_if,
                         std::optional<std::int64_t> output_step_interval) {
    const std::int64_t step_cap = checked_step_cap("SsaSimulator::run", max_sim_steps, stop);
    const std::int64_t step_interval =
        checked_step_interval("SsaSimulator::run", output_step_interval, stop);
    const int stop_if_expr = checked_stop_if(impl_->model, "SsaSimulator::run", stop_if, &stop);
    // poplevel = 0.0 means no scaling (exact SSA)
    return restoring_on_raise(impl_->model, [&] {
        return run_internal(times, seed, 0.0, timeout_seconds, stop, step_cap, stop_if_expr,
                            step_interval);
    });
}

Result SsaSimulator::run_psa(const TimeSpec &times, uint64_t seed, double poplevel,
                             double timeout_seconds, const StopCheck &stop,
                             std::optional<std::int64_t> max_sim_steps,
                             const std::optional<std::string> &stop_if,
                             std::optional<std::int64_t> output_step_interval) {
    if (!(poplevel > 1.0)) { // NaN too: it read as no scaling, exact SSA
        throw std::invalid_argument(
            "PSA poplevel (N_c) must be > 1. Got " + std::to_string(poplevel) +
            ". For exact stochastic simulation, use run() instead of run_psa().");
    }
    const std::int64_t step_cap = checked_step_cap("SsaSimulator::run_psa", max_sim_steps, stop);
    const std::int64_t step_interval =
        checked_step_interval("SsaSimulator::run_psa", output_step_interval, stop);
    const int stop_if_expr = checked_stop_if(impl_->model, "SsaSimulator::run_psa", stop_if, &stop);
    return restoring_on_raise(impl_->model, [&] {
        return run_internal(times, seed, poplevel, timeout_seconds, stop, step_cap, stop_if_expr,
                            step_interval);
    });
}

// ─── Unified SSA/PSA simulation loop ─────────────────────────────────────────
//
// When poplevel = 0: exact SSA (no scaling).
// When poplevel > 1: PSA with N_c = poplevel.
//
// PSA Algorithm 1 from Lin, Feng, Hlavacek (2019):
//   For each reaction r:
//     N_min^r = min population over reactants ∪ products (Eq. 14 + run_network's
//               default product-scale check; GH #14). Reactants bound depletion,
//               products bound overshoot of a small produced species. Synthesis
//               (∅ → A) has no reactants, so A alone bounds it.
//     λ_r = 1 / max(1, ⌊N_min^r / N_c⌋)
//     scaled_rate_r = λ_r * propensity_r
//   When reaction r fires:
//     Update each species s by (1/λ_r) * ξ_{r,s}
//
// Optimizations:
//   - Dependency graph: only recompute propensities for affected reactions
//   - Sum tree: O(log N) reaction selection + O(log N) propensity updates

Result SsaSimulator::run_internal(const TimeSpec &times_in, uint64_t seed, double poplevel,
                                  double timeout_seconds, const StopCheck &stop,
                                  const std::int64_t step_cap, const int stop_if_expr,
                                  const std::int64_t step_interval) {
    // Issue #1504 — a last time of inf ran a birth-death model until the budget
    // and for ever without one, and a NaN came back as a row at t = nan.
    times_in.require_walkable("SsaSimulator::run");
    auto &model = impl_->model;
    // Issue #1059: the run keeps its own clock as time elapsed since an origin
    // (t_start, see elapsed_clock_origin in bngsim/types.hpp), and hands the
    // model origin + elapsed wherever the model reads the clock
    // (evaluate_functions, set_current_time). Far from the origin the doubles
    // are coarse, 1.2e-4 apart at t = 1e12, and the continuous loop placed its
    // firings on panels in absolute time, where a waiting time below that
    // spacing was lost: z = -289 at t + 2 from t_start = 1e12 for a decay whose
    // rate reads time(). Counted from the origin, the panels and the firings are
    // as fine as at 0. Only a start far enough out for the spacing to matter
    // moves the origin, so every other run is the one it was, to the bit
    // (origin + x == x at origin 0). The rows report the times asked for, and
    // the state and the events carried to the next run their absolute times.
    const double origin = elapsed_clock_origin(times_in);
    TimeSpec shifted = times_in;
    if (origin != 0.0) {
        shifted.t_start = times_in.t_start - origin;
        shifted.t_end = times_in.t_end - origin;
        // The rows asked for, each moved onto the run's clock. A grid drawn
        // again there (t_start + i*dt) rounds apart from the one the rows
        // report, by an ulp of t0: a row reported past an event's time was
        // taken before it.
        shifted.sample_times = times_in.output_times();
        for (double &x : shifted.sample_times)
            x -= origin;
    }
    const TimeSpec &times = shifted;
    WallClockBudget budget(timeout_seconds);
    const int ns = model.n_species();
    const int nr = model.n_reactions();
    const int n_obs = model.n_observables();
    const bool use_psa = (poplevel > 1.0);

    if (ns == 0) {
        throw std::runtime_error("Cannot simulate: model has no species");
    }

    // GH #106: rateOf(species) is the instantaneous ODE derivative dx/dt, which
    // has no well-defined meaning in a discrete stochastic trajectory (libRoad-
    // Runner likewise only evaluates rateOf for deterministic ODE simulation).
    // Reject loudly rather than silently feeding a stale/zero derivative into a
    // trigger or rate-rule term. Use method="ode" for rateOf models.
    if (model.uses_rateof()) {
        throw std::runtime_error(
            "This model uses the SBML rateOf csymbol (instantaneous dx/dt), which "
            "is only supported for ODE simulation (method=\"ode\"); rateOf has no "
            "well-defined value in a stochastic (SSA) trajectory.");
    }

    // Delayed events run under SSA and PSA as under ODE (issue #526): a
    // triggered instance with a positive delay waits in the pending queue of
    // the event support below, and executes at its time.

    // Per-instance RNG with deterministic seed
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    // Random tie-break among equal-priority simultaneous events (SBML L3v2
    // §4.11.6, issue #755). A stream of its own, derived from the run seed, so
    // it is reproducible per seed and a tie never shifts the reaction stream:
    // a model with no tie draws nothing from it and runs exactly as before.
    std::mt19937_64 event_rng(seed ^ 0x9E3779B97F4A7C15ULL);
    // A draw in an event assignment takes its number from the same stream
    // (issue #2351), so a model without one runs exactly as before.
    EventRngBinding event_rng_binding(model, event_rng);

    // GH #149 ablation — fast RNG (BNGSIM_SSA_FAST_RNG=1). std::mt19937_64 +
    // uniform_real_distribution is the slow std combo; SSA draws 2 uniforms +
    // a log per step, so the RNG is a classic per-step cost. xoshiro256++ seeded
    // via splitmix64 produces a [0,1) double in a handful of instructions. This
    // changes the random stream (a different—but valid—SSA realization), so it is
    // a TIMING ablation only: it isolates how much of the per-step cost is the
    // generator vs everything else. OFF by default (bit-identical std path).
    uint64_t xs[4];
    {
        uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 4; ++i) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t w = z;
            w = (w ^ (w >> 30)) * 0xBF58476D1CE4E5B9ULL;
            w = (w ^ (w >> 27)) * 0x94D049BB133111EBULL;
            xs[i] = w ^ (w >> 31);
        }
    }
    const bool fast_rng = [] {
        const char *f = std::getenv("BNGSIM_SSA_FAST_RNG");
        return f && f[0] != '\0' && f[0] != '0';
    }();

    // GH #190 — reaction-selection structure (opt-in; default sum tree). bngsim
    // selects with a 4-ary sum tree (issue #713; it was a Fenwick tree): O(1)
    // total, O(log n) find, plus an O(log n) update
    // per affected reaction. For SMALL reaction counts a flat cumulative array
    // (O(n) total + O(n) linear scan, but a single contiguous, branch-predictable,
    // L1-resident pass — RoadRunner's direct method) wins the per-selection
    // constant factors: the microbench (dev/notes/gh190_select_microbench.cpp)
    // measured 1.4-1.9x on the isolated selection workload for nr<=44. BUT once
    // the per-step affected-set sort/dedup is precomputed (below), selection is a
    // small fraction of per-step cost and the flat win washes out end-to-end
    // (flat≈tree within noise on the high-activity suite models). So the flat
    // path stays OPT-IN — validated and bit-identical, useful for selection-bound
    // regimes and ablation, but not the default (no measured end-to-end gain, and
    // the index-order sum is a different—if equivalent—realization). Select with:
    //   unset/"fenwick"   sum tree (default; the name predates issue #713)
    //   "flat"            force the flat array
    //   "auto"            size-adaptive: flat when nr <= FLAT_SELECT_MAX_NR
    // Unset, a small model whose propensities are compiled selects flat too
    // (issue #2349, below), as the fast loop always has.
    constexpr int FLAT_SELECT_MAX_NR = 64;
    const bool select_chosen = std::getenv("BNGSIM_SSA_SELECT") != nullptr;
    bool use_flat_select = [&] {
        const char *f = std::getenv("BNGSIM_SSA_SELECT");
        if (!f)
            return false;
        if (std::strcmp(f, "flat") == 0)
            return true;
        if (std::strcmp(f, "auto") == 0)
            return nr <= FLAT_SELECT_MAX_NR;
        return false; // "fenwick" / unrecognized → sum tree (default)
    }();
    auto next_u01 = [&]() -> double {
        if (!fast_rng)
            return uniform(rng);
        auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
        const uint64_t result = rotl(xs[0] + xs[3], 23) + xs[0];
        const uint64_t t = xs[1] << 17;
        xs[2] ^= xs[0];
        xs[3] ^= xs[1];
        xs[1] ^= xs[2];
        xs[0] ^= xs[3];
        xs[2] ^= t;
        xs[3] = rotl(xs[3], 45);
        return (result >> 11) * (1.0 / 9007199254740992.0); // 2^-53
    };

    // Output time points
    std::vector<double> t_out = times.output_times();
    // Not const: a stop (issue #2018) ends the run at the row it holds at by
    // making that row the last, so every loop below ends as at the last row.
    int n_out = static_cast<int>(t_out.size());

    // Working arrays: species populations (0-based). conc[] holds each species
    // in its storage units, n/V, which is what rate laws, observables and the
    // recorded trajectory read. counts[] holds the molecule count n itself, which
    // is what a firing changes (see fire_reaction).
    //
    // Only a molecule count is rounded to a whole number (issue #718). The SBML
    // loader also gives a state slot to quantities that are not counts: a
    // parameter, compartment or stoichiometry symbol that an event or a rate
    // rule writes, and an assignment- or rate-rule target. It marks them
    // Species::continuous. Rounding every slot ran a rate constant of 0.5 as 1
    // and 0.4 as 0, a volume of 0.4 as 0, and put a rate-rule variable back on
    // a whole number at the start of every run_until leg. A rate-rule target
    // built without the mark is recognised by its reaction. A fixed (boundary)
    // species is a count and is rounded, as run_network rounds every species
    // before an SSA. Each count this moves is reported
    // (ssa_diagnostics.n_rounded_populations), on every leg: the Python
    // validator only sees the state at Simulator construction.
    if (static_cast<int>(impl_->count_slot.size()) != ns) {
        auto &is_count = impl_->count_slot;
        is_count.assign(ns, 1);
        for (int i = 0; i < ns; ++i)
            if (model.species()[i].continuous)
                is_count[i] = 0;
        for (const auto &rxn : model.reactions())
            if (rxn.is_rate_rule_ode)
                for (int pi : rxn.product_indices)
                    if (pi >= 1 && pi <= ns)
                        is_count[pi - 1] = 0;
    }
    const std::vector<char> &is_count = impl_->count_slot;

    // A concentration species in a compartment whose size moves (an event, a
    // rate rule or an assignment rule sets it) is stored as its count over the
    // load-time size, volume_factor, so that a resize leaves the count alone
    // (issue #741). The model holds that only where an SSA run left it; at the
    // initial conditions, or after an ODE run, it holds the concentration, and
    // the count is that times the size the compartment has now. Read as stored,
    // a start size written over the load-time one was lost: c written to 3
    // from 2 started X = 50 at 100 molecules for 150 (issue #1463). The size of
    // a compartment an assignment rule sets is its rule's value at t_start.
    std::vector<double> start_scale;
    bool live_tags = false, live_param_tags = false;
    for (const auto &sp : model.species()) {
        live_tags = live_tags || sp.ssa_live_volume_idx0 >= 0 || sp.ssa_live_volume_param_idx0 >= 0;
        live_param_tags = live_param_tags || sp.ssa_live_volume_param_idx0 >= 0;
    }
    // The size of species s's compartment now (conc: the state slots, or
    // nullptr for the model's own), NaN when s has none that moves.
    auto live_size = [&](int s, const double *cv) -> double {
        const Species &sv = model.species()[static_cast<std::size_t>(s)];
        if (sv.ssa_live_volume_idx0 >= 0 && sv.ssa_live_volume_idx0 < ns)
            return cv ? cv[sv.ssa_live_volume_idx0]
                      : model.species()[static_cast<std::size_t>(sv.ssa_live_volume_idx0)]
                            .concentration;
        if (sv.ssa_live_volume_param_idx0 >= 0 &&
            sv.ssa_live_volume_param_idx0 < model.n_parameters())
            return model.parameters()[static_cast<std::size_t>(sv.ssa_live_volume_param_idx0)]
                .value;
        return std::numeric_limits<double>::quiet_NaN();
    };
    if (live_tags && !model.ssa_counts_stored()) {
        if (live_param_tags) {
            std::vector<double> c0(ns);
            for (int i = 0; i < ns; ++i)
                c0[i] = model.species()[i].concentration;
            model.update_observables(c0.data());
            model.evaluate_functions(times_in.t_start);
        }
        start_scale.assign(ns, 1.0);
        for (int i = 0; i < ns; ++i) {
            const double v = live_size(i, nullptr);
            const double vf = model.species()[i].volume_factor;
            if (std::isfinite(v) && v >= 0.0 && vf > 0.0)
                start_scale[i] = v / vf;
        }
    }

    long n_rounded = 0;
    int first_rounded = -1;
    // conc has one slot more, which holds 1: what the rate table reads where a
    // reaction has fewer than two reactants (RateTable).
    std::vector<double> conc(static_cast<std::size_t>(ns) + 1, 1.0);
    std::vector<double> counts(ns);
    for (int i = 0; i < ns; ++i) {
        const auto &sp = model.species()[i];
        const double stored =
            start_scale.empty() ? sp.concentration : sp.concentration * start_scale[i];
        if (!is_count[i]) {
            conc[i] = stored;
            counts[i] = conc[i] * sp.volume_factor; // a continuous value, not snapped
            continue;
        }
        conc[i] = round_initial_population_to_storage(stored, sp.volume_factor);
        counts[i] = storage_to_count(conc[i], sp.volume_factor);
        // The same test _ssa_validation applies: a count that moved by more
        // than conversion noise, relative to the count, was fractional. It is
        // relative all the way down, so 5e-10 of a molecule rounded to 0 (a
        // model written in moles) is reported rather than read as noise.
        const double amount = stored * sp.volume_factor;
        const double whole = conc[i] * sp.volume_factor;
        if (std::isfinite(amount) && std::fabs(amount - whole) > 1e-9 * std::fabs(amount)) {
            ++n_rounded;
            if (first_rounded < 0)
                first_rounded = i;
        }
    }

    // Propensity arrays
    // Unscaled propensities (magnitudes). Not kept for a reaction the rate table
    // holds, whose propensity is in the selection structure alone.
    std::vector<double> propensities(nr, 0.0);
    std::vector<double> scaling_factors(nr, 1.0); // λ_r per reaction (PSA)

    // GH #15 — PSA partial-scaling diagnostics (accumulators; only used when
    // use_psa). The (m_r, a_r) pair in force for each reaction is banked lazily:
    // whenever set_propensity recomputes reaction r it first flushes the previous
    // pair over [psa_last_t[r], psa_now] into the dwell integrals, then records
    // the new pair. A closing sweep after the loop flushes the tail. This is
    // O(affected) per step — exactly the reactions the dep-graph already
    // recomputes — plus one O(nr) sweep at the end. psa_now mirrors the current
    // simulated time; it is updated whenever `t` advances so every set_propensity
    // call flushes against the correct clock.
    const std::size_t psa_n = use_psa ? static_cast<std::size_t>(nr) : 0;
    std::vector<double> psa_m_at(psa_n, 1.0);             // m_r currently in force
    std::vector<double> psa_a_at(psa_n, 0.0);             // unscaled a_r in force
    std::vector<double> psa_last_t(psa_n, times.t_start); // last flush time per rxn
    std::vector<double> psa_mbar_int(psa_n, 0.0);         // ∫ m_r dt
    std::vector<double> psa_qexc_int(psa_n, 0.0);         // ∫ (m_r−1)·a_r dt
    double psa_exact_int = 0.0;                           // ∫ Σ_r a_r dt
    double psa_scaled_int = 0.0;                          // ∫ Σ_r a_r/m_r dt
    double psa_peak_pop = 0.0;                            // running max participating count
    double psa_now = times.t_start;                       // mirror of current sim time
    // Issue #1949: the discrete loop (psa_totals) banks a reaction only while it
    // is scaled, or as it starts or stops being. Its total propensity is the
    // scaled rate of every reaction, so one product a step (psa_advance) is
    // ∫ Σ_r a_r/m_r dt, and what the scaled reactions bank over their dwells is
    // what the exact integral has beyond it. Every affected reaction banked at
    // every firing cost a run in which nothing scaled as much as its firings.
    bool psa_totals = false;
    double psa_saved_int = 0.0; // ∫ Σ_r (a_r − a_r/m_r) dt, where psa_totals
    auto psa_flush = [&](int r) {
        const double dt = psa_now - psa_last_t[r];
        if (dt > 0.0) {
            const double m = psa_m_at[r];
            const double a = psa_a_at[r];
            psa_mbar_int[r] += m * dt;
            if (!psa_totals) {
                psa_qexc_int[r] += (m - 1.0) * a * dt;
                psa_exact_int += a * dt;
                psa_scaled_int += (a / m) * dt; // m >= 1 by construction
            } else if (m > 1.0) {               // at m = 1, a is not kept
                psa_qexc_int[r] += (m - 1.0) * a * dt;
                psa_saved_int += (a - a / m) * dt;
            }
        }
        psa_last_t[r] = psa_now;
    };
    // The discrete loop's clock moves to t_to, the total propensity having been
    // `total` since it last moved.
    auto psa_advance = [&](double t_to, double total) {
        if (use_psa && t_to > psa_now)
            psa_scaled_int += total * (t_to - psa_now);
        psa_now = t_to;
    };

    // GH #110 — sign-split firing direction per reaction. +1 forward (rate >= 0,
    // reactants → products), -1 reverse (rate < 0, products → reactants). The
    // sum tree and propensities[] hold |rate| for selection; rxn_dir[r]
    // records which way reaction r runs at its last propensity evaluation.
    std::vector<int> rxn_dir(nr, 1);

    // GH #110 — boundary diagnostics accumulated over the run, surfaced as one
    // filterable warning per case by the Python layer. Indices resolved to
    // names after the loop (out of the hot path).
    long neg_cross_count = 0;    // species count crossings from >= 0 to < 0
    int first_neg_species = -1;  // 0-based species index of the first crossing
    long reverse_fire_count = 0; // reactions fired in reverse (negative rate)
    int first_reverse_rxn = -1;  // 0-based reaction index of the first reverse fire

    const int n_func = model.n_functions();
    const auto &reactions = model.reactions();
    const auto &species_list = model.species();
    const auto &events = model.events();
    const int n_events = static_cast<int>(events.size());

    // One firing of a reaction: every reactant down, then every product up.
    //
    // A species is stored as n/V (V = its volume_factor), so a firing of dn
    // molecules moves the stored value by dn/V. It used to add dn/V to the stored
    // value, and every such add rounded, and the rounding walked: after 1e5
    // firings at V = 10 an extinct species sat at -1.9e-7 molecules, which the
    // negative-count diagnostic reported as a crossing, and a residue of the other
    // sign left it a propensity it could fire on. The firing now moves the count,
    // which is a whole number held exactly, and the stored value is derived from
    // it with the one division the old update also made. So a count n is always
    // stored as the same double n/V, the one round_initial_population_to_storage
    // and the falling factorial's j/V (model.cpp) form, which makes the j-th
    // factor exactly 0 at n = j. At V = 1 (every `.net` model) the stored value
    // is the count, and the arithmetic is the old add, bit for bit.
    //
    // The count moves a molecule at a time: an event can leave it on a fraction,
    // where one step by the net change would round differently. A crossing below
    // zero is the firing's net effect, judged after both sides: a reactant that
    // is also a product (`3A -> A + B`) dips through zero between them without
    // going there, and was reported as a crossing.
    FiringChanges &firing_changes = impl_->firing_changes;
    firing_changes.refresh(model);
    auto fire_reaction = [&](int r, double rstep) {
        for (const auto &c : firing_changes[r]) {
            double n = counts[c.species];
            for (int j = 0; j < c.taken; ++j)
                n -= rstep;
            for (int j = 0; j < c.given; ++j)
                n += rstep;
            const double before = conc[c.species];
            const double after = n / c.volume;
            counts[c.species] = n;
            conc[c.species] = after;
            if (before >= 0.0 && after < 0.0) {
                ++neg_cross_count;
                if (first_neg_species < 0)
                    first_neg_species = c.species;
            }
        }
    };
    // An event assignment writes a stored value through here, so the count
    // stays the count of the stored value. A value within rounding of a whole
    // count is stored as exactly n/V; a fractional one is kept as written.
    auto store_value = [&](int si, double value) {
        const double n = storage_to_count(value, species_list[si].volume_factor);
        counts[si] = n;
        conc[si] = n == std::round(n) ? n / species_list[si].volume_factor : value;
    };

    // ─── The dependency graph ────────────────────────────────────────────────
    // Cached on the Impl across run() calls — topology-only, seed-independent.
    // Built (or reused) once the propensity backend is chosen, below: compiled
    // propensities read what a firing moves for themselves (issue #2349).
    DependencyGraph &dep_graph = impl_->dep_graph;

    // ─── Build the selection tree ────────────────────────────────────────────
    // Stores effective propensities: unscaled for SSA, scaled for PSA.
    SumTree ftree(nr);

    // GH #190 — flat cumulative-propensity array (mirrors what goes into the
    // sum tree). Allocated only on the flat selection path; sel_set/sel_total/
    // sel_find below dispatch to one structure or the other.
    std::vector<double> flat_eff;
    if (use_flat_select)
        flat_eff.assign(nr, 0.0);
    auto sel_set = [&](int r, double value) {
        if (use_flat_select)
            flat_eff[r] = value;
        else
            ftree.set(r, value);
    };
    auto sel_total = [&]() -> double {
        if (!use_flat_select)
            return ftree.total();
        double s = 0.0; // fresh O(n) sum each step (drift-free, RR's direct method)
        for (int r = 0; r < nr; ++r)
            s += flat_eff[r];
        return s;
    };
    // The index whose slice [running sum before it, running sum through it)
    // holds `target`. The flat path scans left-to-right in index order (the
    // same selection semantics as the tree's descent), terminating early once
    // the running sum passes the target; for small nr this contiguous pass
    // beats the tree's descent. The comparison is strict so a weight-0 entry,
    // whose slice is empty, is never taken (issue #713).
    auto sel_find = [&](double target) -> int {
        if (!use_flat_select)
            return ftree.find(target);
        double cum = 0.0;
        int last_positive = nr - 1;
        for (int r = 0; r < nr; ++r) {
            cum += flat_eff[r];
            if (flat_eff[r] > 0.0)
                last_positive = r;
            if (cum > target)
                return r;
        }
        return last_positive;
    };

    // Issue #809 — a propensity that is NaN or infinite has no stochastic
    // meaning, and the loop cannot recover from one: a NaN total fails the
    // `a0 <= 0` stuck test and gives a NaN waiting time, so the SSA never
    // reached another sample and spun forever, while PSA returned the frozen
    // initial state as a trajectory. Refuse it where it is computed, naming the
    // reaction and the time, as the ODE path refuses a non-finite RHS.
    auto refuse_nonfinite_propensity = [&](int r, double value, double t_at) {
        throw_nonfinite_propensity(model, r, value, origin + t_at, use_psa,
                                   law_state_at_refusal(model, r, conc, is_count));
    };
    // Issue #2349: a compiled propensity that is not a number is taken again by
    // the interpreter, from what the rate reads refreshed at this state, so a
    // run refuses only what the interpreter refuses.
    auto interpreted_propensity = [&](int r) BNGSIM_SSA_COLD_LAMBDA {
        model.evaluate_read_plan(model.current_time(), conc.data(),
                                 model.reaction_rate_reads()[static_cast<std::size_t>(r)].plan);
        return model.compute_propensity(r, conc.data());
    };

    // ─── Structure-specialized propensity-vector backend (GH #149 / #190) ─────
    // RoadRunner fills the whole propensity vector with one native call; bngsim
    // evaluates per-reaction (compute_propensity), which #149 profiled as the
    // dominant per-step cost. The structure-specialized vector
    // (emit_ssa_propensity_source_structure: rate constants read from a runtime
    // params[] arg, only the structural stat·svf factor baked) is compiled ONCE
    // per model and reused across every parameter point (a fit) and replicate (an
    // ensemble) — no per-point recompile. It can be supplied three ways, all
    // resolving to one prop_jit_fn pointer so the loops stay backend-agnostic:
    //   • DEFAULT (no env): a cc-compiled .so handed down by the Python codegen
    //     layer (set_propensity_library) — engages the RR-style recompute-all
    //     loop for eligible small mass-action exact models. No MIR needed.
    //     Compiler-less fallback: if no cc .so was supplied (the host has no C
    //     compiler) but this build embeds MIR, the same vector is JIT'd
    //     in-process via MirJit so compiler-less + MIR-built distributions still
    //     get the fast path (GH #139/#140 role) instead of interpreted.
    //   • BNGSIM_SSA_PROP_CC=1: compile in-process via cc (CcJit). Ablation.
    //   • BNGSIM_SSA_PROP_JIT=1: in-process MIR JIT (MirJit, needs a MIR build).
    // The actual decision is made below, AFTER the event / rate-rule / time-
    // dependent gates are known; the declarations live here so the propensity
    // lambdas can capture them. Any setup failure falls back to compute_propensity.
    bool prop_jit_active = false;
    bool ssa_fast_loop = false; // RR-style recompute-all + flat-scan branch
    // Issue #2349 (part 2): the fast loop with per-reaction propensities,
    // refreshing after a firing only the reactions it affects.
    bool fast_partial = false;
    // GH #190 — the propensity backend actually used this run, recorded into the
    // result's SsaDiagnostics for accurate reporting. "cc"/"mir" once a compiled
    // kernel is in use, else "interpreted".
    std::string prop_backend = "interpreted";
    std::vector<double> a_jit;
    // GH #190 — the structure-specialized kernel reads each reaction's rate
    // constant from this runtime parameter-value buffer rather than from a baked
    // literal, so ONE compiled kernel serves every parameter point (a fit) and
    // every replicate (an ensemble) with no per-point recompile. Snapshotted from
    // the model at setup and refreshed after any event that can mutate a parameter.
    std::vector<double> param_vals;
    void (*prop_jit_fn)(const double *, const double *, double *) = nullptr;
    // Issue #2349 (part 2): one reaction's propensity, Functional ones included,
    // from the library's bngsim_ssa_propensity, for either loop.
    double (*prop_rxn_fn)(int, const double *, const double *) = nullptr;
    std::shared_ptr<const MirJit> prop_jit; // from MirJitCache: one compile per source
    std::unique_ptr<CcJit> prop_cc;
    // impl_->propensity_lib's symbols, the library kept open across runs.
    const Impl::PropensityLibSymbols *prop_lib = nullptr;
    // Issue #2349: the reactions prop_rxn_fn computes, from the library.
    const unsigned char *rxn_served = nullptr;
    // Issue #2349: then each species' volume factor, at p[np + i], which a
    // compiled Functional propensity reads a stored value's amount by.
    auto refresh_param_vals = [&]() {
        const auto &ps = model.parameters();
        const auto &sl = model.species();
        param_vals.resize(ps.size() + sl.size());
        for (std::size_t i = 0; i < ps.size(); ++i)
            param_vals[i] = ps[i].value;
        for (std::size_t i = 0; i < sl.size(); ++i)
            param_vals[ps.size() + i] = sl[i].volume_factor;
    };
    // Refill the whole propensity buffer from current conc[] (one native call).
    auto refresh_jit_propensities = [&]() {
        if (prop_jit_active)
            prop_jit_fn(conc.data(), param_vals.data(), a_jit.data());
    };

    // Allocate result
    Result result;
    result.allocate(n_out, ns, n_obs);
    result.set_species_names(model.species_names());
    // GH #71: project trajectory columns to reported species only when the
    // model has unreported state (event-mutated parameter/compartment promoted
    // to a species). All-reported models leave the projection empty, byte-
    // identical column set.
    {
        auto reported = model.reported_species_indices();
        if (reported.size() != static_cast<std::size_t>(model.n_species())) {
            result.set_reported_species_indices(std::move(reported));
        }
    }
    result.set_observable_names(model.observable_names());
    if (n_func > 0) {
        result.set_expression_names(model.function_names());
    }

    // Observable buffer
    std::vector<double> obs_buf(n_obs);

    // ─── GH #616: per-reaction firing counts and propensity integrals ─────────
    //
    // Opt-in (set_record_reaction_stats). For each reaction r the run keeps
    //   rs_count[r]     — fires of r so far (a reverse fire is a fire of r),
    //   rs_a[r]         — |a_r| in force since rs_last_t[r],
    //   rs_integral[r]  — ∫ |a_r| ds from t_start to rs_last_t[r],
    // so that ∫_{t_start}^{t} |a_r| ds = rs_integral[r] + rs_a[r]·(t − rs_last_t[r])
    // at any t ≥ rs_last_t[r] before a_r next changes. The integral is banked
    // lazily, at the moment a propensity is REWRITTEN (set_propensity, or the
    // fast loop's per-step refill), so the incremental dependency-graph path
    // pays O(affected) per step for this exactly as it does for the propensities
    // themselves; the read-out at an output time is one O(nr) pass. |a_r| is the
    // magnitude the selection used (GH #110 sign-split), so N_r − ∫|a_r| is the
    // compensated counting process of the channel AS SAMPLED, and its mean is
    // zero — the identity the Python tests hold the instrumentation to. PSA is
    // excluded: a scaled channel fires m_r molecules at intensity a_r/m_r, which
    // is not the exact process these statistics describe.
    const bool rec_stats = impl_->record_reaction_stats && !use_psa;
    std::vector<double> rs_count, rs_a, rs_last_t, rs_integral, rs_scratch;
    if (rec_stats) {
        rs_count.assign(nr, 0.0);
        rs_a.assign(nr, 0.0);
        rs_last_t.assign(nr, times.t_start);
        rs_integral.assign(nr, 0.0);
        rs_scratch.assign(nr, 0.0);
        result.allocate_reaction_stats(n_out, nr);
        if (impl_->reaction_labels.size() != static_cast<std::size_t>(nr)) {
            impl_->reaction_labels.clear();
            impl_->reaction_labels.reserve(nr);
            for (int r = 0; r < nr; ++r)
                impl_->reaction_labels.push_back(reaction_label(model, reactions[r]));
        }
        result.set_reaction_labels(impl_->reaction_labels);
    }
    // Bank the propensity in force over the dwell ending at t_now, then install
    // the one taking effect.
    auto rs_bank = [&](int r, double t_now, double a_new) {
        rs_integral[r] += rs_a[r] * (t_now - rs_last_t[r]);
        rs_last_t[r] = t_now;
        rs_a[r] = a_new;
    };
    // Write the statistics as of output time t_at into result row idx.
    auto rs_record = [&](int idx, double t_at) {
        for (int r = 0; r < nr; ++r)
            rs_scratch[r] = rs_integral[r] + rs_a[r] * (t_at - rs_last_t[r]);
        result.record_reaction_stats(idx, rs_count.data(), rs_scratch.data());
    };

    // ─── Event support (SBML L3) ─────────────────────────────────────────────
    //
    // Events under SSA mirror the cvode path's semantics (cvode_simulator.cpp
    // process_firing_batch + t=0 init), but trigger detection within a τ-step
    // is by bisection over (t, t+τ] rather than continuous root-find — state
    // is piecewise-constant during τ, so any time-dependent trigger is a
    // 1-D function of t and is well-resolved by bisection. State-dependent
    // triggers can only flip at fire boundaries (state is constant during τ);
    // a post-fire trigger sweep handles those.
    //
    // A delayed event (issue #526) is queued at its trigger, as the ODE engine
    // queues it, and its execution is one more time the loops stop at:
    // probe_events_in_window and the continuous loop's panel end both look at
    // the earliest pending time, and the batch there takes it up.
    std::vector<bool> trigger_was_true(n_events, false);
    auto &eval_ref = model.evaluator();
    auto &sp_vec_ref = const_cast<std::vector<Species> &>(model.species());

    // Helper: write conc[] back to the species list and refresh observables /
    // functions at time `t_eval` so trigger and assignment-RHS expressions
    // see consistent state.
    auto sync_state = [&](double t_eval) {
        for (int si = 0; si < ns; ++si) {
            sp_vec_ref[si].concentration = conc[si];
        }
        model.update_observables(conc.data());
        model.evaluate_functions(origin + t_eval);
    };

    // Issue #1464: the observables and expressions of output row k, recorded
    // from the state cc at t_eval, read a concentration species in a
    // compartment whose size moves at count/V_live, as the ODE run reads it,
    // not at the stored count/V_static. Every other reader of such a species
    // (a rate law, a rule a rate law or trigger reads, a trigger, an event
    // assignment) is refused by the loader, so only the reports read it; after
    // the row, the model goes back to the stored state the run goes on from.
    // A no-op unless the model has such a species (live_tags) and the size has
    // moved; then the row's species stay as stored, and the report rescales
    // them (Simulator._apply_varvol_*). An observable B := 2*X read 64 for 32
    // after c: 2 -> 4. The size of a compartment an assignment rule sets is the
    // rule's value at the row's time, read on the concentrations
    // (NetworkModel::ssa_rule_values), as the ODE run reads it: read on the
    // counts, c2 := V0 + Y with Y = 20 molecules at c1 = 4 was 13 for 8, and
    // the row's observable S, p := 2*S and q := S*S/10 read 10, 20 and 10 for
    // 16.25, 32.5 and 26.41 (issue #1754).
    std::vector<double> live_view, rule_sizes;
    auto relive_row = [&](int k, double t_eval, const double *cc) {
        if (!live_tags)
            return;
        const double t_abs = origin + t_eval;
        for (int si = 0; si < ns; ++si)
            sp_vec_ref[si].concentration = cc[si];
        if (live_param_tags)
            rule_sizes = model.ssa_rule_values(t_abs, cc, true);
        live_view.assign(cc, cc + ns);
        bool moved = false;
        for (int si = 0; si < ns; ++si) {
            const Species &sv = sp_vec_ref[si];
            double v = live_size(si, cc);
            if (sv.ssa_live_volume_idx0 < 0 && sv.ssa_live_volume_param_idx0 >= 0 &&
                sv.ssa_live_volume_param_idx0 < static_cast<int>(rule_sizes.size()))
                v = rule_sizes[static_cast<std::size_t>(sv.ssa_live_volume_param_idx0)];
            const double vf = sp_vec_ref[si].volume_factor;
            if (std::isfinite(v) && v > 0.0 && v != vf) {
                live_view[si] = cc[si] * vf / v;
                moved = true;
            }
        }
        if (!moved)
            return;
        for (int si = 0; si < ns; ++si)
            sp_vec_ref[si].concentration = live_view[si];
        model.update_observables(live_view.data());
        model.evaluate_functions(t_abs);
        for (int j = 0; j < n_obs; ++j)
            obs_buf[j] = model.observables()[j].total;
        result.record(k, result.time()[static_cast<std::size_t>(k)], nullptr, obs_buf.data());
        if (n_func > 0) {
            auto fvals = model.function_values();
            result.record_expressions(k, fvals.data());
        }
        for (int si = 0; si < ns; ++si)
            sp_vec_ref[si].concentration = cc[si];
        model.update_observables(cc);
        model.evaluate_functions(t_abs);
        // obs_buf goes back to the stored state's too: a row the stuck loops
        // record from it without a resize of its own read this row's resized
        // observables, X = 20 at c's load-time size beside [X] = 10.
        for (int j = 0; j < n_obs; ++j)
            obs_buf[j] = model.observables()[j].total;
    };

    // Issues #719/#751/#753 — the continuous path (see the loop for models with
    // time-dependent rates or rate rules, below). A *dynamic* reaction is one
    // whose propensity changes between firings: a Functional rate law, or a
    // reactant that is a rate-rule target. Its propensity is not held in the
    // selection tree (which then holds only the constant part of a0); the loop
    // integrates it over time instead. Empty, and cont_mode false, for every
    // model without time-dependent rates or rate rules.
    bool cont_mode = false;
    std::vector<char> is_dyn(nr, 0);
    std::vector<int> dyn;

    // The species a fire of reaction r changes by more than poplevel molecules
    // (|net stoichiometry| > N_c), with that change. The leap below takes no
    // more than floor(n/N_c) of the smallest population, which can overdraw
    // only such a species: `3A ->` at N_c = 2 with A = 4 leapt by 2 and took 6.
    // Empty for every reaction when N_c is at least the largest stoichiometry,
    // which is every usual setting, and then the leap is run_network's exactly.
    std::vector<std::vector<std::pair<int, double>>> psa_overdraw(use_psa ? nr : 0);
    if (use_psa) {
        for (int r = 0; r < nr; ++r) {
            // |net| cannot exceed either side's length, so a reaction with both
            // at most N_c long has nothing to cap, and is skipped unhashed: the
            // map per reaction cost a 58k-reaction model 36% over short legs.
            if (static_cast<double>(reactions[r].reactant_indices.size()) <= poplevel &&
                static_cast<double>(reactions[r].product_indices.size()) <= poplevel)
                continue;
            std::unordered_map<int, double> net;
            for (int ci : reactions[r].reactant_indices)
                net[ci - 1] -= 1.0;
            for (int ci : reactions[r].product_indices)
                net[ci - 1] += 1.0;
            for (const auto &[si, d] : net) {
                if (si >= 0 && si < ns && !species_list[si].fixed && std::fabs(d) > poplevel)
                    psa_overdraw[r].emplace_back(si, std::fabs(d));
            }
        }
    }

    // The species whose populations bound reaction r's leap, each once, laid out
    // flat: reading them through the reaction's record and the species' was a
    // third of what PSA added to a firing (issue #1949).
    std::vector<std::size_t> leap_start;
    std::vector<int> leap_species;
    if (use_psa) {
        leap_start.reserve(static_cast<std::size_t>(nr) + 1);
        leap_start.push_back(0);
        for (int r = 0; r < nr; ++r) {
            const auto from = static_cast<std::ptrdiff_t>(leap_species.size());
            for (const auto *side : {&reactions[r].reactant_indices, &reactions[r].product_indices})
                for (int ci : *side)
                    if (ci >= 1 && ci <= ns &&
                        std::find(leap_species.begin() + from, leap_species.end(), ci - 1) ==
                            leap_species.end())
                        leap_species.push_back(ci - 1);
            leap_start.push_back(leap_species.size());
        }
    }
    // Each species' volume_factor, which a resize between firings can move:
    // read again wherever firing_changes is.
    std::vector<double> leap_volume;
    // Whether species s held 2 N_c molecules or more when the leaps of the
    // reactions that only make it were last settled, or may have since. Below
    // that it holds every leap it bounds at 1.
    std::vector<char> leap_moves;
    auto read_leap_volumes = [&]() {
        if (!use_psa)
            return;
        leap_volume.resize(static_cast<std::size_t>(ns));
        for (int si = 0; si < ns; ++si)
            leap_volume[si] = species_list[si].volume_factor;
        leap_moves.assign(static_cast<std::size_t>(ns), 1);
    };
    read_leap_volumes();

    // GH #14 — the PSA leap m_r for reaction r at the current populations,
    // updating the peak-population diagnostic (GH #15).
    auto psa_leap = [&](int r) -> double {
        // GH #14 — PSA leap factor (iScaling = 1/λ_r) is governed by the
        // smallest population among ALL species the reaction changes: its
        // reactants (a leap cannot consume more than are present) AND its
        // products (a leap must not overshoot a currently-small produced
        // species). This is the union min over reactants ∪ products, matching
        // run_network's default heterogeneous adaptive scaling (rxn_rate_scaled
        // with pScaleChecker=true, Network3/network.cpp). A synthesis reaction
        // (∅ → A) has no reactants, so its bound comes from the product A: it
        // scales once A is large and runs as exact SSA while A is small —
        // unlike run_network, which scales synthesis by a fixed N_c regardless
        // of A. Direction is irrelevant here since both sides are inspected.
        double n_min = std::numeric_limits<double>::max();
        const std::size_t last = leap_start[r + 1];
        for (std::size_t k = leap_start[r]; k < last; ++k) {
            const int si = leap_species[k];
            const double count = conc[si] * leap_volume[si];
            n_min = std::min(n_min, count);
            psa_peak_pop = std::max(psa_peak_pop, count); // GH #15
        }
        // Only a null reaction (no reactants and no products) leaves the
        // sentinel; it changes nothing, so leave it unscaled. Below 2 N_c the
        // leap is 1, with no division.
        if (n_min < 2.0 * poplevel || n_min == std::numeric_limits<double>::max())
            return 1.0;
        double m = std::max(1.0, std::floor(n_min / poplevel));
        // ...and never more than a species changed by more than N_c per fire
        // holds (see psa_overdraw). Either direction: a reverse fire consumes
        // the products.
        for (const auto &[si, d] : psa_overdraw[r]) {
            const double count = conc[si] * leap_volume[si];
            m = std::min(m, std::max(1.0, std::floor(count / d)));
        }
        return m;
    };

    // Reaction r's unscaled propensity is now `a` (>= 0): take its leap, bank the
    // dwell that ends here where it has to be (GH #15), and return what the
    // selection holds, a / m_r.
    auto psa_take = [&](int r, double a) -> double {
        const double m = a > 0.0 ? psa_leap(r) : 1.0;
        if (psa_totals && m == 1.0 && psa_m_at[r] == 1.0)
            return a;
        scaling_factors[r] = 1.0 / m;
        psa_flush(r);
        psa_m_at[r] = m;
        psa_a_at[r] = a;
        return scaling_factors[r] * a;
    };

    // Helper: (re)compute one reaction's propensity, direction, PSA scaling,
    // and sum-tree entry from the current conc[]. GH #110: the rate law is
    // evaluated literally and may be negative; we store |rate| for selection and
    // record the sign in rxn_dir[r] (+1 forward, -1 reverse). The selection
    // magnitude is direction-agnostic, so a reaction whose rate law goes
    // negative still contributes |rate| to a0 and, when selected, fires in
    // reverse (see the firing step) — making the SSA's expected drift equal the
    // ODE RHS at every state. The PSA leap (psa_leap) reads both sides, so it
    // holds whichever direction the reaction fires in.
    auto set_propensity = [&](int r) {
        // GH #81 — a rate-rule ODE reaction (`dX/dt = f`, compiled to `[] → [X]`)
        // is NOT a stochastic channel: its target is integrated deterministically
        // (forward Euler) below. Keep it out of the tree selection so it never
        // contributes to a0 and is never picked as a fire.
        if (reactions[r].is_rate_rule_ode) {
            sel_set(r, 0.0);
            return;
        }
        // GH #81 (Tier 2) — an ODE-only reaction (the #86 concentration-dilution
        // term for a rate-rule compartment) is excluded from SSA entirely: it is
        // neither a stochastic channel nor integrated. Under SSA the molecule
        // count is conserved across a volume change; the volume's effect on
        // reaction rates is carried by the ssa_live_volume_* propensity
        // correction, not by diluting the stored count.
        if (reactions[r].ode_only) {
            sel_set(r, 0.0);
            return;
        }
        const bool served = prop_rxn_fn && rxn_served[r];
        double signed_prop = prop_jit_active ? a_jit[r]
                             : served        ? prop_rxn_fn(r, conc.data(), param_vals.data())
                                             : model.compute_propensity(r, conc.data());
        if (!std::isfinite(signed_prop)) {
            if (served)
                signed_prop = interpreted_propensity(r);
            if (!std::isfinite(signed_prop))
                refuse_nonfinite_propensity(r, signed_prop, psa_now);
        }
        int dir = (signed_prop < 0.0) ? -1 : 1;
        double prop = (dir < 0) ? -signed_prop : signed_prop; // |signed_prop|
        rxn_dir[r] = dir;
        propensities[r] = prop;

        if (cont_mode && is_dyn[r]) {
            // A dynamic reaction (see above): its propensity is integrated by the
            // continuous loop, not held in the tree. What is set here is what
            // stays fixed until the next firing: the PSA leap, from the
            // populations. The dwell integrals bank a zero rate; the loop adds
            // the reaction's integrated propensity itself.
            if (rec_stats)
                rs_bank(r, psa_now, 0.0);
            if (use_psa) {
                const double m_r = psa_leap(r);
                scaling_factors[r] = 1.0 / m_r;
                psa_flush(r);
                psa_m_at[r] = m_r;
                psa_a_at[r] = 0.0;
            }
            sel_set(r, 0.0);
            return;
        }
        if (rec_stats) // GH #616 — psa_now mirrors t (kept current on every advance)
            rs_bank(r, psa_now, prop);

        sel_set(r, use_psa ? psa_take(r, prop) : prop);
    };

    // The rates held constant between breakpoints (pc_rxns, classified below;
    // is_pc by reaction), and where pc_refresh_at last read them: inside the
    // interval they are constant on (NaN before the first read).
    std::vector<int> pc_rxns;
    std::vector<char> is_pc;
    double pc_clock = std::numeric_limits<double>::quiet_NaN();
    // Issue #1059: a held rate that a firing or an event has set at the current
    // time is set again where pc_refresh_at read it. From a far t_start, origin
    // + t, a time just past a breakpoint, rounds back onto it, where `time() >
    // t0 + 1` is still false: read there, the rate the breakpoint had switched
    // on went back to 0 for the rest of its interval (99999 of 100000 left where
    // e^-1 of them should be). Only the held rates among `rxns` are set; the
    // model is left at the time it was at, where the rates that read the clock
    // continuously (the continuous loop's) and the triggers read it.
    auto reread_held_rates = [&](const auto &rxns) {
        if (origin == 0.0 || !std::isfinite(pc_clock))
            return;
        if (std::none_of(rxns.begin(), rxns.end(), [&](int r) { return is_pc[r] != 0; }))
            return;
        const double now = model.current_time();
        model.evaluate_functions(origin + pc_clock);
        for (int r : rxns)
            if (is_pc[r])
                set_propensity(r);
        model.evaluate_functions(now);
    };

    // The plain mass-action rates laid out flat, for the discrete loop (see
    // RateTable). Built below, once the loop and the held rates are chosen.
    RateTable rate_table;
    bool use_rate_table = false;
    // Whether a compiled library serves the table's reactions too. Its rates
    // read the parameters as they stood when the run began or an event last
    // fired, so the table's then do as well, whatever a stop callback sets. A
    // library serves every plain mass-action reaction or, on a large network,
    // none. Not under PSA, whose rates all follow the parameters.
    bool table_keeps_start = false;
    impl_->rate_table_size = 0;
    // Laid out again where a parameter it was made from has moved.
    auto reread_rate_table = [&]() {
        if (use_rate_table && rate_table.stale(model.parameters()))
            rate_table.build(model, is_pc);
    };
    // Set the propensities of `rxns`, in order: from the table up to the first
    // that is not there or not plain, that one by set_propensity, and on.
    auto set_from_table = [&](FlatLists::View rxns) {
        const int *q = rxns.first;
        while (q != rxns.last) {
            if (rate_table.holds(*q)) {
                if (use_flat_select) {
                    const double a = rate_table.rate(*q, conc.data());
                    if (RateTable::plain(a)) {
                        rxn_dir[*q] = 1;
                        flat_eff[*q++] = a;
                        continue;
                    }
                } else {
                    q = rate_table.refresh(q, rxns.last, conc.data(), rxn_dir.data(), ftree);
                    if (q == rxns.last)
                        break;
                }
            }
            set_propensity(*q++);
        }
    };
    // The reactions whose rate the loop takes straight from the compiled library,
    // in the runs the table serves: there a propensity is no more than its value,
    // its sign and its place in the selection. No held rate is among them: the
    // library reads no clock. Empty where there are none.
    std::vector<char> direct_rates;
    // set_from_table for a run that has some: what the table does not hold comes
    // from the library, and by set_propensity where it is not there either or is
    // not a number.
    auto set_from_library = [&](FlatLists::View rxns) {
        const double *const x = conc.data();
        const double *const p = param_vals.data();
        const char *const direct = direct_rates.data();
        const int *q = rxns.first;
        while (q != rxns.last) {
            const int r = *q;
            if (direct[r]) {
                const double v = prop_rxn_fn(r, x, p);
                if (std::isfinite(v)) {
                    rxn_dir[r] = v < 0.0 ? -1 : 1;
                    sel_set(r, v < 0.0 ? -v : v);
                    ++q;
                    continue;
                }
            } else if (rate_table.holds(r)) {
                if (use_flat_select) {
                    const double a = rate_table.rate(r, x);
                    if (RateTable::plain(a)) {
                        rxn_dir[r] = 1;
                        flat_eff[r] = a;
                        ++q;
                        continue;
                    }
                } else {
                    q = rate_table.refresh(q, rxns.last, x, rxn_dir.data(), ftree);
                    if (q == rxns.last)
                        break;
                    if (*q != r)
                        continue; // the next may be the library's
                }
            }
            set_propensity(*q++);
        }
    };

    // The same under PSA, each rate scaled by its leap as it is set: from the
    // table, from the library, and otherwise by set_propensity. In order, as
    // set_from_table is.
    auto set_scaled = [&](FlatLists::View rxns) BNGSIM_SSA_OUT_OF_LINE {
        for (const int *q = rxns.first; q != rxns.last; ++q) {
            const int r = *q;
            double a = rate_table.rate(r, conc.data());
            int dir = 1;
            if (!RateTable::plain(a) && !direct_rates.empty() && direct_rates[r]) {
                a = prop_rxn_fn(r, conc.data(), param_vals.data());
                if (a < 0.0) {
                    dir = -1;
                    a = -a;
                }
            }
            if (!RateTable::plain(a)) {
                set_propensity(r);
                continue;
            }
            rxn_dir[r] = dir;
            propensities[r] = a;
            sel_set(r, psa_take(r, a));
        }
    };
    // ...and then the leaps of the reactions that only make a species the firing
    // moved (issue #1949). Their rates are as they were, so only one whose leap
    // has changed is set again. Where such a species was and is below 2 N_c, no
    // leap it bounds was or is above 1, and there is nothing to look at but the
    // peak population, which counts the species of a reaction that can fire.
    auto settle_leaps = [&](int fired) BNGSIM_SSA_OUT_OF_LINE {
        for (int si : impl_->dep_graph.reaction_to_affected_species[fired]) {
            const double count = conc[si] * leap_volume[si];
            const bool moves = count >= 2.0 * poplevel;
            const auto makers = impl_->dep_graph.leap_only[si];
            if (!moves && !leap_moves[si]) {
                if (count > psa_peak_pop && std::any_of(makers.begin(), makers.end(), [&](int r) {
                        return propensities[r] > 0.0;
                    }))
                    psa_peak_pop = count;
                continue;
            }
            leap_moves[si] = moves;
            for (int r : makers)
                if (propensities[r] > 0.0 && psa_leap(r) != psa_m_at[r])
                    sel_set(r, psa_take(r, propensities[r]));
        }
    };

    // Helper: recompute ALL propensities + sum-tree entries. Called after
    // an event fires (assignments can touch any species, so the dep-graph
    // narrow-update is unsafe).
    auto recompute_all_propensities = [&]() {
        if (prop_jit_active || prop_rxn_fn)
            refresh_param_vals();   // an event may have mutated a rate parameter
        refresh_jit_propensities(); // GH #149: refill a_jit[] from current conc[]
        reread_rate_table();
        for (int r = 0; r < nr; ++r) {
            const double a = use_rate_table ? rate_table.rate(r, conc.data()) : -1.0;
            if (RateTable::plain(a)) {
                rxn_dir[r] = 1;
                if (use_psa)
                    propensities[r] = a;
                sel_set(r, use_psa ? psa_take(r, a) : a);
            } else {
                set_propensity(r);
            }
        }
        reread_held_rates(pc_rxns);
        std::fill(leap_moves.begin(), leap_moves.end(), 1);
    };

    // ─── GH #81: rate-rule ODE targets (deterministic sub-step integration) ──
    //
    // A reaction flagged is_rate_rule_ode was compiled from an SBML rate rule
    // `dX/dt = f` into the Functional reaction `[] → [X]`. Under ODE the engine
    // accumulates `derivs[X] += f` (÷V_c(X) for the per-species/hOSU case);
    // under exact SSA, X is a deterministic continuous quantity and must be
    // integrated the same way, NOT sampled as a stochastic birth/death channel
    // (that would inject Poisson noise, round X to integers, and — when |f| is
    // large — swamp the propensity sum). We collect the target of each such
    // reaction and advance it by forward Euler at each sub-step; the propensity
    // refresh that already runs for time-dependent rates then lets every
    // reaction reading X follow its continuous trajectory.
    struct RateRuleOde {
        int rxn;          // reaction index (for compute_propensity → RHS f)
        int target0;      // 0-based target species index (X)
        bool per_species; // hOSU target: divide f by V_c(X), mirroring compute_derivs
        double vf;        // V_c(X) = species volume_factor
    };
    std::vector<RateRuleOde> rate_rule_odes;
    for (int r = 0; r < nr; ++r) {
        const auto &rxn = reactions[r];
        if (!rxn.is_rate_rule_ode)
            continue;
        if (rxn.product_indices.empty())
            continue; // defensive: a rate rule always has exactly one product
        int t0 = rxn.product_indices[0] - 1;
        if (t0 < 0 || t0 >= ns)
            continue;
        rate_rule_odes.push_back(
            {r, t0, rxn.per_species_volume_scaling, species_list[t0].volume_factor});
    }
    const bool has_rate_rules = !rate_rule_odes.empty();

    // process_firing_batch — SBML L3v2 §4.11.6 simultaneous-event execution,
    // the same drain as cvode_simulator.cpp's process_firing_batch (GH #242).
    //
    // The batch is a dynamic MULTISET of execution instances, one per rising
    // edge, not the fixed list the caller hands in. This used to be a copy of
    // the ODE drain from before GH #242, and it differed in two ways, each
    // silent:
    //   - An assignment that turned another event's trigger true did not add it
    //     to the batch, and every caller then synced trigger_was_true to the
    //     post-batch truth, which recorded the new rising edge as "already
    //     true". A cascaded event never fired, at that instant or later
    //     (issue #761; SBML suite 00978 gave x, y, z = 0, 0, 0 against 5, 1, 3).
    //   - Among instances at the same maximum priority the lowest index always
    //     ran first, so the last-declared writer won every replicate and an
    //     ensemble collapsed onto one branch where §4.11.6 and the ODE engine
    //     pick at random (issue #755).
    //
    // So, as in the ODE drain:
    //  1. Seed one instance per event in `firing_in`; `prev` is the trigger
    //     baseline, with each seed marked true (it has just risen). Each
    //     instance freezes its useValuesFromTriggerTime values at its own
    //     trigger time: the pre-batch state for a seed.
    //  2. Drain highest priority first, re-evaluating priorities before every
    //     pick. Among not-done instances at the same maximum priority pick one
    //     at random from `event_rng`. A single candidate draws nothing, so a
    //     model with no tie never advances that stream.
    //  3. After each fire, refresh observables and functions and re-check every
    //     trigger against `prev`: a rising edge enqueues a new instance (its
    //     values frozen now), a falling edge cancels the not-done instances of
    //     a non-persistent event.
    //  4. CASCADE_LIMIT stops an algebraic loop (A arms B arms A ...).
    //  5. On exit trigger_was_true holds the settled truth of every trigger.
    //  6. Delays (issue #526), as in the ODE drain: each instance reads its
    //     delay at its trigger time. A picked instance with a positive delay is
    //     queued to `pending` with its frozen values and changes nothing now.
    //     An execution that has come due joins the batch of its time, after
    //     the instances that rise there, and waits its turn by priority like
    //     them; a non-persistent one whose trigger has lapsed since does not
    //     execute. Wherever a non-persistent event's trigger is read false, its
    //     pending executions are dropped (SBML L3v2 §4.11.3).
    //  7. A strict comparison seeded beside the non-strict one on the same
    //     residual (`time/3 > tau` beside `time/3 >= tau`) is held back, as in
    //     the ODE drain (issue #947): it is triggered once everything else has
    //     settled, at the state that left. `on_crossing` is false at the run's
    //     start, where the seeds were read true rather than seen turning true.
    // Returns true if any event modified conc[].
    struct ExecInstance {
        int event_idx;
        std::vector<double> snapshot_vals; // UVFTT frozen RHS (empty if !UVFTT)
        double delay = 0.0;                // read at the trigger
        bool done = false;
        // A delayed execution that has come due, taken from `pending`.
        bool from_delay = false;
    };
    // Executions waiting for their time, in the order they were queued (which
    // among equal priorities is the order the tie-break gave them).
    struct PendingExec {
        int event_idx;
        double apply_time;
        std::vector<double> frozen_values; // empty unless UVFTT
    };
    std::vector<PendingExec> pending;
    // The earliest time anything in `pending` waits for (+inf with nothing
    // waiting), read once after each change to the queue, as the ODE engine
    // keeps it: asked for after every firing, a pass over the queue each time
    // took a run with 4,800 executions waiting 0.79 s, against 0.06 s read
    // once. EVERY write to `pending` sets `pending_changed`.
    bool pending_changed = true;
    double pending_earliest_read = std::numeric_limits<double>::infinity();
    auto earliest_pending = [&]() -> double {
        if (pending_changed) {
            pending_earliest_read = std::numeric_limits<double>::infinity();
            for (const auto &pe : pending)
                pending_earliest_read = std::min(pending_earliest_read, pe.apply_time);
            pending_changed = false;
        }
        return pending_earliest_read;
    };
    auto drop_pending_of = [&](int ei) {
        pending_changed = true;
        pending.erase(std::remove_if(pending.begin(), pending.end(),
                                     [ei](const PendingExec &pe) { return pe.event_idx == ei; }),
                      pending.end());
    };
    // Far above any legitimate cascade depth (00978 fires ~11; 01533 ~106).
    constexpr int CASCADE_LIMIT = 100000;
    // Up to when the triggers read ahead of the loop are known to hold their
    // recorded truth (probe_events_in_window, issue #2369). An event that
    // executes may move what they read, so it starts the reading again.
    double held_clear_until = -std::numeric_limits<double>::infinity();
    auto process_firing_batch = [&](double t_now, const std::vector<int> &firing_in,
                                    bool on_crossing = true) -> bool {
        if (firing_in.empty() && !(earliest_pending() <= t_now))
            return false;
        held_clear_until = -std::numeric_limits<double>::infinity();

        auto make_instance = [&](int ei) -> ExecInstance {
            ExecInstance inst;
            inst.event_idx = ei;
            const auto &ev = events[ei];
            if (ev.use_values_from_trigger_time) {
                inst.snapshot_vals.reserve(ev.assignments.size());
                for (const auto &[sp_idx0, val_expr_idx] : ev.assignments) {
                    (void)sp_idx0;
                    inst.snapshot_vals.push_back(eval_ref.evaluate(val_expr_idx));
                }
            }
            // A delay must be a finite, non-negative number (SBML L3 §4.11.3),
            // refused by name as the ODE engine refuses it (issue #762). A
            // negative within rounding of zero reads as 0.
            double d = ev.delay_expr_idx >= 0 ? eval_ref.evaluate(ev.delay_expr_idx) : ev.delay;
            const double tol = 1e-9 * std::max(1.0, std::fabs(t_now));
            if (!std::isfinite(d) || d < -tol) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "' fired at t=%g with delay %g", origin + t_now, d);
                throw std::runtime_error(std::string(use_psa ? "PSA" : "SSA") + ": event '" +
                                         ev.id + buf +
                                         "; an event delay must be a finite, non-negative number");
            }
            inst.delay = d < 0.0 ? 0.0 : d;
            return inst;
        };
        // Move the executions due at t_now from `pending` into the batch.
        auto take_due = [&](std::vector<ExecInstance> &queue) -> bool {
            bool any = false;
            auto keep = pending.begin();
            for (auto it = pending.begin(); it != pending.end(); ++it) {
                if (!(t_now >= it->apply_time)) {
                    if (keep != it)
                        *keep = std::move(*it);
                    ++keep;
                    continue;
                }
                ExecInstance inst;
                inst.event_idx = it->event_idx;
                inst.snapshot_vals = std::move(it->frozen_values);
                inst.from_delay = true;
                queue.push_back(std::move(inst));
                any = true;
            }
            pending.erase(keep, pending.end());
            pending_changed = pending_changed || any;
            return any;
        };

        std::vector<bool> prev = trigger_was_true;
        std::vector<ExecInstance> queue;
        queue.reserve(firing_in.size());
        // (strict, its non-strict twin), on a crossing of their residual: a
        // step back in time the twin is false, and the residual moves over
        // that step as it moves over the step before it. The step starts past
        // the bisection's tolerance (BISECT_EPS, 1e-12) and the rounding of the
        // time the model reads, origin + t_now (issue #1059: from a far t_start a
        // step sized on the run's own clock is lost in it, and the pair was one
        // batch), and doubles, as in the ODE drain, where the residual moves
        // by less than its rounding. The probe moves only the time, so a pair
        // a firing turned true (a species jumping past the threshold) is one
        // batch, as is a residual that jumps. (A rate-rule species, which
        // moves between firings, is held fixed too, so its pairs stay one
        // batch, as before.) So a trigger that does not read the clock is
        // never on a crossing here, and is not probed.
        std::vector<std::pair<int, int>> held_strict;
        if (on_crossing && firing_in.size() > 1) {
            constexpr int kHeldProbeDoublings = 20;
            std::vector<int> pairable;
            for (int ei : firing_in)
                if (events[ei].size_jump_compartment.empty())
                    pairable.push_back(ei);
            for (const auto &[ei, twin] : model.strict_beside_non_strict(pairable)) {
                if (!model.event_trigger_reads_time(ei))
                    continue;
                const int gidx = model.event_trigger_residual_expr(ei);
                const double g0 = eval_ref.evaluate(gidx);
                bool on_it = false;
                double d = 2.0 * std::max(4e-12, 64.0 * std::numeric_limits<double>::epsilon() *
                                                     std::max(std::fabs(origin + t_now), 1.0));
                for (int k = 0; k <= kHeldProbeDoublings && !on_it; ++k, d *= 2.0) {
                    model.evaluate_functions(origin + (t_now - d));
                    const bool twin_before = eval_ref.evaluate(events[twin].trigger_expr_idx) > 0.5;
                    const double g1 = eval_ref.evaluate(gidx);
                    model.evaluate_functions(origin + (t_now - 2.0 * d));
                    const double g2 = eval_ref.evaluate(gidx);
                    const double d1 = g0 - g1;
                    const double d2 = g1 - g2;
                    on_it = !twin_before && d1 * d2 > 0.0 &&
                            std::fabs(d1 - d2) <= 0.5 * std::max(std::fabs(d1), std::fabs(d2));
                }
                sync_state(t_now);
                if (on_it)
                    held_strict.emplace_back(ei, twin);
            }
        }
        // Still held: cleared where the trigger changes before the rest has
        // settled, which then triggers it as any other event. Also where an
        // event of the instant moves its residual, which it reads true and is
        // held at: on the crossing the residual is 0 and the strict trigger
        // false, so that write raises it there, a cascade, as in the ODE drain.
        std::vector<char> held;
        std::vector<double> held_at;
        auto residual_of = [&](int ei) {
            return eval_ref.evaluate(model.event_trigger_residual_expr(ei));
        };
        if (!held_strict.empty()) {
            held.assign(static_cast<std::size_t>(n_events), 0);
            held_at.assign(static_cast<std::size_t>(n_events), 0.0);
            for (const auto &pair : held_strict) {
                held[static_cast<std::size_t>(pair.first)] = 1;
                held_at[static_cast<std::size_t>(pair.first)] = residual_of(pair.first);
            }
        }
        for (int ei : firing_in) {
            prev[ei] = true;
            if (!held.empty() && held[static_cast<std::size_t>(ei)] != 0)
                continue;
            queue.push_back(make_instance(ei));
        }
        take_due(queue);

        auto eval_pri = [&](const ExecInstance &inst) -> double {
            const auto &ev = events[inst.event_idx];
            const double p = (ev.priority_expr_idx >= 0) ? eval_ref.evaluate(ev.priority_expr_idx)
                                                         : static_cast<double>(ev.priority);
            // NaN compares false with everything, so the order silently fell
            // back to declaration order. Refuse it.
            if (std::isnan(p))
                throw std::runtime_error("event '" + ev.id + "' has a priority that is NaN at t=" +
                                         std::to_string(origin + t_now) +
                                         "; an event priority must be a number");
            return p;
        };

        bool any_fired = false;
        int fires = 0;
        std::vector<size_t> ties;
        while (true) {
            // Drop executed and cancelled instances once they pile up, so a
            // long cascade (an algebraic loop runs to CASCADE_LIMIT) costs
            // O(fires) rather than O(fires²). Order is kept, so the tie list
            // below is still in index order.
            if (queue.size() > 256)
                queue.erase(std::remove_if(queue.begin(), queue.end(),
                                           [](const ExecInstance &x) { return x.done; }),
                            queue.end());
            // The not-done instances sharing the maximum priority, in index
            // order, so a single candidate is the old lowest-index pick.
            double best_pri = 0.0;
            ties.clear();
            for (size_t k = 0; k < queue.size(); ++k) {
                if (queue[k].done)
                    continue;
                const double pk = eval_pri(queue[k]);
                if (ties.empty() || pk > best_pri) {
                    best_pri = pk;
                    ties.clear();
                    ties.push_back(k);
                } else if (pk == best_pri) {
                    ties.push_back(k);
                }
            }
            // A delay that rounds to nothing queued an execution due now.
            if (ties.empty()) {
                if (take_due(queue))
                    continue;
                // The strict comparisons held back, at the state the rest
                // left (issue #947).
                bool queued_held = false;
                for (const auto &pair : held_strict) {
                    const int ei = pair.first;
                    const auto hi = static_cast<std::size_t>(ei);
                    if (held[hi] == 0 || !prev[hi])
                        continue;
                    held[hi] = 0;
                    queue.push_back(make_instance(ei));
                    queued_held = true;
                }
                held_strict.clear();
                if (queued_held)
                    continue;
                break;
            }
            // As in the ODE drain: delayed executions at one priority keep the
            // order they were queued in, the one the tie-break gave them at
            // their trigger, so only the first of them stands in the draw; and
            // where none of the tied events has a priority at all, an immediate
            // one goes before a delayed one. SBML leaves that order open, and
            // drawing it made the SSA mean of a model without priorities leave
            // the ODE trajectory (an execution of `S = S + 100` due as an event
            // sets S = 0: ODE 100, SSA 0 or 100).
            const bool unprioritised = std::all_of(ties.begin(), ties.end(), [&](size_t idx) {
                const auto &e = events[queue[idx].event_idx];
                return e.priority_expr_idx < 0 && e.priority == 0;
            });
            const bool immediate_tied = std::any_of(
                ties.begin(), ties.end(), [&](size_t idx) { return !queue[idx].from_delay; });
            bool delayed_in_draw = unprioritised && immediate_tied;
            ties.erase(std::remove_if(ties.begin(), ties.end(),
                                      [&](size_t idx) {
                                          if (!queue[idx].from_delay)
                                              return false;
                                          const bool drop = delayed_in_draw;
                                          delayed_in_draw = true;
                                          return drop;
                                      }),
                       ties.end());
            size_t k = ties[0];
            if (ties.size() > 1) {
                std::uniform_int_distribution<size_t> pick(0, ties.size() - 1);
                k = ties[pick(event_rng)];
            }
            queue[k].done = true;

            if (++fires > CASCADE_LIMIT) {
                throw std::runtime_error(
                    "Event cascade exceeded CASCADE_LIMIT at t=" + std::to_string(origin + t_now) +
                    " (same-instant events appear to arm each other in an algebraic loop).");
            }

            const auto &ev = events[queue[k].event_idx];
            // A non-persistent event whose trigger has lapsed since it was
            // triggered does not execute (§4.11.3).
            if (queue[k].from_delay && !ev.persistent &&
                eval_ref.evaluate(ev.trigger_expr_idx) <= 0.5)
                continue;
            if (!queue[k].from_delay && queue[k].delay > 0.0) {
                // Delayed: queued for its time, no state change now, so no
                // cascade re-check follows.
                pending_changed = true;
                pending.push_back(PendingExec{queue[k].event_idx, t_now + queue[k].delay,
                                              ev.use_values_from_trigger_time
                                                  ? queue[k].snapshot_vals
                                                  : std::vector<double>{}});
                continue;
            }
            const auto &assigns = ev.assignments;
            std::vector<double> nv(assigns.size());
            if (ev.use_values_from_trigger_time) {
                nv = queue[k].snapshot_vals;
            } else {
                for (size_t a = 0; a < assigns.size(); ++a) {
                    nv[a] = eval_ref.evaluate(assigns[a].second);
                }
            }
            // A concentration assigned to a species stored as amount/V_static
            // in a moving compartment is stored as c·V_live/V_static, V_live as
            // it stands when this event executes, before its own assignments
            // (a resize among them included) apply (issue #741). In a
            // compartment an assignment rule sizes, V_live is the rule's value
            // there; left out, S = 50 at t = 2 in c := 1 + time was stored over
            // the load-time size 1, [S](3) 12.5 for 37.5 (issue #1659). The rule
            // reads concentrations, so it is evaluated on them, as a row reads
            // it: read on the counts, c2 := V0 + Y with Y = 20 molecules at
            // c1 = 4 was 13 for 8, and S = 20 was stored as 260 molecules for
            // 160 (issue #1754).
            std::vector<double> rule_sizes;
            for (size_t a = 0; a < assigns.size(); ++a) {
                const int sp = assigns[a].first;
                if (sp < 0 || sp >= ns)
                    continue;
                const Species &sv = model.species()[static_cast<size_t>(sp)];
                double v = live_size(sp, conc.data());
                if (sv.ssa_live_volume_idx0 < 0 && sv.ssa_live_volume_param_idx0 >= 0) {
                    if (rule_sizes.empty())
                        rule_sizes = model.ssa_rule_values(origin + t_now, conc.data(), true);
                    if (sv.ssa_live_volume_param_idx0 < static_cast<int>(rule_sizes.size()))
                        v = rule_sizes[static_cast<size_t>(sv.ssa_live_volume_param_idx0)];
                }
                if (!std::isnan(v))
                    nv[a] *= v / sv.volume_factor;
            }
            auto is_ode_only = [&](size_t a) {
                return a < ev.assignment_ode_only.size() && ev.assignment_ode_only[a];
            };
            auto is_resize_rescale = [&](size_t a) {
                return a < ev.assignment_rescale_size_expr.size() &&
                       ev.assignment_rescale_size_expr[a] >= 0;
            };
            // A resize's rescale of a species that is no count (a rule target;
            // a count's is ODE-only, below) is formed here as the ODE forms it
            // (issue #936): base·(size before)/(size after the event's other
            // assignments), the base being the event's own value for the
            // species or else the species' value at execution. Read from its
            // expression, frozen at the trigger with the event's other values,
            // it overwrote what an event of higher priority at the same instant
            // had just written to the species ([S] 0.867 for 1.867), and 0/0 at
            // a resize to 0 of a species at 0 was refused as nan.
            std::vector<std::pair<size_t, double>> rescales;
            for (size_t a = 0; a < assigns.size(); ++a) {
                if (is_ode_only(a) || !is_resize_rescale(a))
                    continue;
                const int sp = assigns[a].first;
                if (sp < 0 || sp >= ns)
                    continue;
                const int b = ev.assignment_rescale_base[a];
                const double base = b >= 0 ? nv[static_cast<size_t>(b)] : conc[sp];
                rescales.emplace_back(a,
                                      base * eval_ref.evaluate(ev.assignment_rescale_size_expr[a]));
            }
            for (size_t a = 0; a < assigns.size(); ++a) {
                // GH #81 (Tier 1): skip ODE-only assignments under SSA. The
                // SBML loader marks the per-species `s := s·V_old/V_new`
                // concentration rescale injected at a compartment resize as
                // ode_only — under SSA the stored value is `amount/V_static`
                // and the count `conc·V_static` must stay unchanged, so the
                // rescale must not run (it would corrupt molecule counts). The
                // compartment's own resize assignment is NOT ode_only, so the
                // live volume the propensity correction reads still updates.
                if (is_ode_only(a) || is_resize_rescale(a))
                    continue;
                int sp_idx0 = assigns[a].first;
                if (sp_idx0 >= 0 && sp_idx0 < ns) {
                    // A NaN or infinite value has no stochastic meaning. One
                    // that a propensity reads is refused there (issue #809);
                    // one that nothing reads was carried into the trajectory,
                    // where the ODE path refuses it.
                    // "nan"/"inf" spelled out: std::to_string prints a NaN
                    // with its sign bit set as "-nan" on glibc.
                    if (!std::isfinite(nv[a]))
                        throw std::runtime_error(
                            std::string(use_psa ? "PSA" : "SSA") + ": event '" + ev.id +
                            "' assigns " +
                            (std::isnan(nv[a]) ? "nan" : (nv[a] > 0 ? "inf" : "-inf")) + " to " +
                            model.species()[sp_idx0].name +
                            " at t=" + std::to_string(origin + t_now) +
                            "; an event assignment must be a finite number");
                    store_value(sp_idx0, nv[a]);
                    sp_vec_ref[sp_idx0].concentration = conc[sp_idx0];
                }
            }
            if (!rescales.empty()) {
                model.update_observables(conc.data());
                model.evaluate_functions(origin + t_now);
                for (const auto &[a, num] : rescales) {
                    const double size = eval_ref.evaluate(ev.assignment_rescale_size_expr[a]);
                    // An amount in no volume has no concentration: refuse it by
                    // name, as the ODE does, rather than carry an inf (or
                    // 0·inf) into the trajectory.
                    if (num != 0.0 && !(std::isfinite(size) && size != 0.0)) {
                        char buf[160];
                        std::snprintf(buf, sizeof buf, "' at t=%g resizes a compartment to %g",
                                      origin + t_now, size);
                        throw std::runtime_error(
                            std::string(use_psa ? "PSA" : "SSA") + ": event '" + ev.id + buf +
                            " while a species in it holds a nonzero amount, whose concentration "
                            "is then undefined");
                    }
                    const int sp = assigns[a].first;
                    store_value(sp, num == 0.0 ? 0.0 : num / size);
                    sp_vec_ref[sp].concentration = conc[sp];
                }
            }
            any_fired = true;

            model.update_observables(conc.data());
            model.evaluate_functions(origin + t_now);

            for (int ei = 0; ei < n_events; ++ei) {
                const bool now_true = eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5;
                if (now_true && !prev[ei]) {
                    queue.push_back(make_instance(ei));
                } else if (!now_true && prev[ei] && !events[ei].persistent) {
                    for (auto &inst : queue)
                        if (!inst.done && inst.event_idx == ei)
                            inst.done = true;
                    drop_pending_of(ei);
                }
                const auto hi = static_cast<std::size_t>(ei);
                if (!held.empty() && held[hi] != 0) {
                    if (now_true != prev[ei]) {
                        held[hi] = 0;
                    } else if (now_true && residual_of(ei) != held_at[hi]) {
                        held[hi] = 0; // raised by this write (see held_at)
                        queue.push_back(make_instance(ei));
                    }
                }
                prev[ei] = now_true;
            }
        }

        trigger_was_true = prev;
        return any_fired;
    };

    // Helper: probe a trigger expression at a given time. Bisects within
    // (lo, hi] to find the rising-edge t_cross to bisect_tol precision. Pre:
    // trigger is FALSE at lo and TRUE at hi (with current conc[]). Returns
    // hi (the smallest known-true point).
    constexpr double BISECT_EPS = 1e-12;
    // Sample-vs-event-time tolerance. Several orders of magnitude wider
    // than BISECT_EPS so the recording loop defers a sample whose time is
    // within bisection imprecision of an event crossing, but not legitimate
    // samples strictly before the event. Defined at function scope so both
    // the a0==0 idle path and the τ-step recording loop can reuse it.
    constexpr double SAMPLE_EVENT_TOL = 1e-9;
    // Both tolerances are absolute, and at large t an absolute 1e-12 is below
    // the spacing of doubles: from t = 8192 one ulp is 2^-39 ≈ 1.8e-12, so
    // `hi - lo` can never fall under BISECT_EPS and the bisection below spun
    // forever at 100% CPU, never reaching the wall-clock budget, which is only
    // checked in the outer loops (issue #716). Floor each at one ulp of the
    // time it is applied at. Below t = 8192 one ulp is under 1e-12, so the
    // floor never engages there and every tolerance is exactly what it was
    // (two ulps would not be: from t = 4096 it exceeds 1e-12 and moved event
    // times). From t = 8192 on, the bisection runs until lo and hi are adjacent
    // doubles, which leaves hi on the first representable time at which the
    // trigger holds. The sample tolerance keeps its 1e3 margin over the
    // bisection's.
    auto bisect_tol = [&](double t) {
        const double ulp =
            std::nextafter(std::fabs(t), std::numeric_limits<double>::infinity()) - std::fabs(t);
        return std::max(BISECT_EPS, ulp);
    };
    auto sample_event_tol = [&](double t) {
        return std::max(SAMPLE_EVENT_TOL, 1e3 * bisect_tol(t));
    };
    // Enough halvings to take any finite window down to one ulp; the
    // no-progress exit below normally ends it long before.
    constexpr int BISECT_MAX_ITERS = 1100;
    // Where in (lo, hi] trigger ei stops reading `at_lo`: a rise when at_lo is
    // false, a fall (which re-arms it) when true. Returns the first time with
    // the new value, to bisection precision.
    // The model's clock moved to t_eval with the state held, for a trigger read
    // at another time. Where what the triggers read is decided, a firing's
    // refresh left it at the current state, so only what of it reads the clock
    // is read again (issue #2349: a look that synced every slot was half of a
    // firing's cost on a model with a timed event); else every function.
    auto clock_to = [&](double t_eval) {
        if (dep_graph.lean_triggers)
            model.evaluate_read_plan(origin + t_eval, conc.data(), dep_graph.trigger_clock);
        else
            model.evaluate_functions(origin + t_eval);
    };
    auto bisect_trigger = [&](int ei, double lo, double hi, bool at_lo) -> double {
        // State is unchanged during the τ-step; only time advances.
        for (int iter = 0; iter < BISECT_MAX_ITERS && hi - lo > bisect_tol(hi); ++iter) {
            double mid = 0.5 * (lo + hi);
            if (mid <= lo || mid >= hi)
                break; // lo and hi are adjacent doubles: nothing left to split
            clock_to(mid);
            const bool v = eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5;
            if (v != at_lo) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return hi;
    };

    // ─── Two-phase t=0 trigger initialization (mirrors ODE) ──────────────────
    //
    // Seed trigger_was_true from each event's `initialValue`, evaluate the
    // actual t=0 trigger, and fire any event whose presumed-prior-state was
    // false but whose actual t=0 value is true — before the initial state
    // is recorded. After firing, re-sync trigger_was_true to the post-fire
    // truth values so subsequent transitions are detected as rising edges.
    //
    // A run that continues the previous one (issue #693) seeds them from the
    // truth that run left instead: a leg boundary is not a simulation start.
    if (n_events > 0) {
        sync_state(times.t_start);

        const NetworkModel::EventCarry *carry = model.event_carry_for(times_in.t_start, n_events);
        if (carry != nullptr)
            for (const auto &pe : carry->pending)
                pending.push_back(
                    PendingExec{pe.event_idx, pe.apply_time - origin, pe.frozen_values});
        pending_changed = true;
        std::vector<int> t0_firing;
        t0_firing.reserve(n_events);
        for (int i = 0; i < n_events; ++i) {
            trigger_was_true[i] =
                carry != nullptr ? carry->trigger[i] != 0 : events[i].initial_value;
            double val = eval_ref.evaluate(events[i].trigger_expr_idx);
            bool now_true = (val > 0.5);
            // A carried execution of a non-persistent event whose trigger now
            // reads false is cancelled here, as wherever a trigger is read
            // false (§4.11.3). Left for the next sweep, it survived an event of
            // this start's batch raising the trigger again, and ran.
            if (!now_true && !events[i].persistent)
                drop_pending_of(i);
            if (now_true && !trigger_was_true[i]) {
                t0_firing.push_back(i);
            }
            trigger_was_true[i] = now_true;
        }

        // The drain leaves trigger_was_true settled, so an event that
        // falsified its own trigger can re-arm on the next rise.
        process_firing_batch(times.t_start, t0_firing, /*on_crossing=*/false);
    }

    // ─── Time-inhomogeneous propensity detection ─────────────────────────────
    //
    // Some rate laws read assignment-rule / function values that depend on
    // time() — e.g. BIOMD0000001040's synthesis rate reads the assignment rule
    // Mpl = A·exp(c·t) − B·exp(d·t). The direct method assumes propensities are
    // constant between fires, and the dependency graph only refreshes a
    // reaction's propensity when one of its *species* changes. A purely
    // time-dependent rate has no species trigger, so it would freeze at its
    // t_start value — and if every t_start propensity is zero (Mpl(0)=0 here),
    // the loop wedges in the a0==0 fast-forward and the trajectory flat-lines.
    //
    // When the model has one, switch the main loop to piecewise-constant
    // sub-stepping: cap each step at dt_max and re-evaluate all functions +
    // propensities at the new time, the same way the ODE RHS refreshes
    // assignment rules on every call. For piecewise-constant propensities the
    // discard-and-resample at the cap is exact (exponential memorylessness);
    // the only approximation is holding the rate constant over dt_max, which
    // vanishes as dt_max → 0.
    //
    // `functions_use_time()` answers this from the function expressions, which
    // is the only way to answer it. This gate used to evaluate every function
    // at t_start, the midpoint and t_end and conclude "time-invariant" when the
    // three values agreed — but a function is not pinned down by three of its
    // values, and the failure is not exotic: a rate of period 5 run over [0,10]
    // is probed at 0, 5 and 10, one whole period apart each time, so it reads
    // as constant, sub-stepping never engages, and the run reports a trajectory
    // computed against a rate that is not the model's (issue #654 — the aliased
    // horizon returned a mean 6.8× the analytic answer, silently). A syntactic
    // check cannot alias. It can over-report — a function that names `time` but
    // is constant over this window now sub-steps — and that direction costs
    // only time.
    //
    // Per reaction since issue #719: a function that reads time but feeds no
    // rate (an output, a trigger) leaves every propensity constant between
    // firings, and a Functional rate that reads no time is constant too.
    //
    // A function the caller resolved as piecewise constant in time (it reads the
    // clock only inside conditions whose crossings are this run's breakpoints)
    // leaves a rate constant between breakpoints: such a rate is static, and is
    // refreshed at each breakpoint instead of integrated (pc_rxns).
    std::vector<char> pc_fn(static_cast<std::size_t>(model.n_functions()), 0);
    if (!impl_->pc_functions.empty()) {
        const std::unordered_set<std::string> names(impl_->pc_functions.begin(),
                                                    impl_->pc_functions.end());
        const auto &fns = model.functions();
        for (std::size_t fi = 0; fi < fns.size(); ++fi)
            pc_fn[fi] = names.count(fns[fi].name) ? 1 : 0;
    }
    std::vector<char> rate_reads_time(nr, 0);
    bool time_dependent_rates = false;
    if (model.functions_use_time()) {
        // One pass for every reaction (issue #2371), not a walk for each.
        const std::vector<char> moving = model.rates_reading_time(&pc_fn);
        const std::vector<char> reading =
            impl_->pc_functions.empty() ? moving : model.rates_reading_time();
        for (int r = 0; r < nr; ++r) {
            if (reactions[r].is_rate_rule_ode || reactions[r].ode_only)
                continue;
            if (moving[static_cast<std::size_t>(r)]) {
                rate_reads_time[r] = 1;
                time_dependent_rates = true;
            } else if (reading[static_cast<std::size_t>(r)]) {
                pc_rxns.push_back(r);
            }
        }
    }

    // Leave the function-bound parameters holding their t_start values, which is
    // where the probe this replaced left them. Nothing above has necessarily
    // evaluated them (the t=0 event batch does, but only when there are events),
    // and the propensity-backend setup below snapshots the live rate parameters.
    if (model.n_functions() > 0)
        model.evaluate_functions(origin + times.t_start);

    // GH #81 — a rate-rule ODE makes every propensity that reads its target a
    // continuously-varying function of time (the target moves between fires),
    // so the piecewise-constant sub-stepping MUST engage even when no function
    // names the clock (a rate rule whose RHS reads only species does not). This
    // is also where the deterministic Euler integration of the targets is
    // driven (one Euler step per sub-step).
    if (has_rate_rules)
        time_dependent_rates = true;
    // Issues #719/#751/#753 — such a model runs on the continuous loop below.
    // Its dynamic reactions (see is_dyn) are those whose rate reads time
    // (rate_reads_time) or a rate-rule target (a reactant, a live compartment
    // volume, or anything a function reads); every other propensity is constant
    // between firings and stays in the selection tree.
    if (time_dependent_rates) {
        std::vector<char> is_cont(ns, 0);
        for (const auto &rr : rate_rule_odes)
            is_cont[rr.target0] = 1;
        std::vector<int> sup;
        for (int r = 0; r < nr; ++r) {
            const auto &rx = reactions[r];
            if (rx.is_rate_rule_ode || rx.ode_only)
                continue;
            bool d = rate_reads_time[r] != 0;
            // A rate-rule target anywhere in what the rate reads: a reactant, or
            // the live compartment volume a mass-action rate divides by. A rate
            // whose reads cannot be decided is taken to read one.
            if (!d && has_rate_rules) {
                if (!model.reaction_rate_species_support(r, sup))
                    d = true;
                else
                    for (int si : sup)
                        if (is_cont[si])
                            d = true;
            }
            if (d) {
                is_dyn[r] = 1;
                dyn.push_back(r);
            }
        }
        cont_mode = true;
        // A rate that also reads a rate-rule target is integrated, not held.
        pc_rxns.erase(
            std::remove_if(pc_rxns.begin(), pc_rxns.end(), [&](int r) { return is_dyn[r] != 0; }),
            pc_rxns.end());
    }
    const bool pc_refresh = !pc_rxns.empty();
    is_pc.assign(static_cast<std::size_t>(nr), 0);
    for (int r : pc_rxns)
        is_pc[r] = 1;

    // ─── Decide the propensity backend + recompute-all fast loop ──────────────
    // Now that the event / rate-rule / time-dependent gates are known, choose how
    // the propensity vector is computed. The RR-style recompute-all + flat-scan
    // loop (GH #190) is eligible only for pure mass-action exact SSA with no
    // events; it is also size-gated (the O(nr) full recompute beats the
    // incremental dep-graph update only for small nr — measured win ≤44, neutral
    // by ~60). Default (no env): if the Python codegen layer handed us a
    // cc-compiled propensity .so and the model is eligible + small, load it and
    // take the fast loop — no MIR required, and production builds reach it. The
    // env overrides (PROP_CC / PROP_JIT in-process compile, RECOMPUTE_ALL) stay
    // available for ablation and bypass the size gate.
    {
        const auto on = [](const char *name) {
            const char *f = std::getenv(name);
            return f && f[0] != '\0' && f[0] != '0';
        };
        const bool want_cc = on("BNGSIM_SSA_PROP_CC");
        const bool want_mir = on("BNGSIM_SSA_PROP_JIT");
        const bool want_inprocess = want_cc || want_mir; // compile the source here
        const bool recompute_all_opt = on("BNGSIM_SSA_RECOMPUTE_ALL");
        // The caller's codegen=False as well as the environment (issue #1213):
        // with no cc library to load, the default below JITs the propensities
        // on a MIR build, which is for an install with no compiler and cannot
        // tell that apart from a caller who asked for the interpreted path.
        const bool codegen_disabled = on("BNGSIM_SSA_NO_CODEGEN") || !impl_->codegen_enabled;

        // Backend-agnostic eligibility for the recompute-all branch.
        const bool recompute_eligible =
            !use_psa && n_events == 0 && !time_dependent_rates && !has_rate_rules && !pc_refresh;
        // Size gate for the DEFAULT path: the O(nr) full recompute beats the
        // incremental dep-graph update only for small nr (measured win ≤44,
        // neutral by ~60). BNGSIM_SSA_RECOMPUTE_ALL forces past it (ablation).
        constexpr int SSA_RECOMPUTE_DEFAULT_MAX_NR = 64;
        const bool size_ok = nr <= SSA_RECOMPUTE_DEFAULT_MAX_NR || recompute_all_opt;

        // DEFAULT (no in-process override): use the Python-provided cc .so when
        // the model is eligible and within the size gate. No MIR, reached by
        // production builds. BNGSIM_SSA_NO_CODEGEN or codegen=False opts out →
        // interpreted path.
        const bool use_default =
            !want_inprocess && !codegen_disabled && recompute_eligible && size_ok;

        using PropFn = void (*)(const double *, const double *, double *);
        try {
            const bool have_lib = !impl_->propensity_lib_path.empty();
            if (have_lib && !want_inprocess && !codegen_disabled)
                prop_lib = impl_->open_propensity_lib();
            PropFn lib_vector = prop_lib ? prop_lib->vector : nullptr;
            if (use_default && lib_vector) {
                prop_jit_fn = lib_vector;
                a_jit.assign(nr, 0.0);
                prop_jit_active = true;
                prop_backend = "cc";
                ssa_fast_loop = true; // eligibility already established
            } else if (use_default && !have_lib && MirJit::available()) {
                // No cc .so — the host has no C compiler, so the Python codegen
                // layer could not build one — but this distribution embeds MIR.
                // JIT the structure-specialized propensity vector in-process so a
                // compiler-less + MIR-built install still takes the RR-parity
                // recompute-all path instead of the interpreted fallback (the
                // GH #139/#140 compiler-less role). Same eligibility + size gate
                // as the cc default; only the realization differs by a few ULP.
                auto emitted = model.emit_ssa_propensity_source_structure();
                if (emitted.second == 0) { // fully covered: every reaction mass-action
                    prop_jit = MirJitCache::get(emitted.first);
                    prop_jit_fn = prop_jit->symbol<PropFn>("bngsim_ssa_propensities");
                    a_jit.assign(nr, 0.0);
                    prop_jit_active = true;
                    prop_backend = "mir";
                    ssa_fast_loop = true; // eligibility already established
                }
            } else if (want_inprocess) {
                auto emitted = model.emit_ssa_propensity_source_structure();
                if (emitted.second == 0) { // fully covered: every reaction mass-action
                    if (want_cc) {
                        prop_cc = std::make_unique<CcJit>(emitted.first);
                        prop_jit_fn = prop_cc->symbol<PropFn>("bngsim_ssa_propensities");
                        prop_backend = "cc";
                    } else {
                        prop_jit = MirJitCache::get(emitted.first);
                        prop_jit_fn = prop_jit->symbol<PropFn>("bngsim_ssa_propensities");
                        prop_backend = "mir";
                    }
                    a_jit.assign(nr, 0.0);
                    prop_jit_active = true;
                    // Ablation: the recompute-all branch runs only when explicitly
                    // requested AND the model is eligible (size gate bypassed).
                    ssa_fast_loop = recompute_all_opt && recompute_eligible;
                }
            }
            // Issue #2349 (part 2): a library of per-reaction propensities,
            // Functional ones included, serves the dependency-graph loop, with
            // or without events, and the fast loop of a small model without
            // them. Not with rates that move between firings (the continuous
            // loop). PSA's loop scales each rate it is served (issue #1949).
            if (!prop_jit_active && prop_lib && !time_dependent_rates && !has_rate_rules &&
                !pc_refresh) {
                const auto rxn_fn = prop_lib->per_reaction;
                const auto shape = prop_lib->shape;
                if (rxn_fn && shape && prop_lib->serves &&
                    shape(0) == static_cast<int>(model.parameters().size()) && shape(1) == ns &&
                    shape(2) == nr) {
                    prop_rxn_fn = rxn_fn;
                    rxn_served = prop_lib->serves;
                    prop_backend = "cc";
                    // Small and with no events, the fast loop's flat pass, which
                    // refreshes what a firing affects (BNGSIM_SSA_GRAPH_LOOP=1
                    // keeps the dependency-graph loop, for comparison).
                    if (use_default && !on("BNGSIM_SSA_GRAPH_LOOP")) {
                        ssa_fast_loop = true;
                        fast_partial = true;
                        a_jit.assign(nr, 0.0);
                    }
                }
            }
            if (!prop_jit_active && !prop_rxn_fn)
                prop_lib = nullptr;
            if (prop_jit_active || prop_rxn_fn)
                refresh_param_vals(); // snapshot the live rate-parameter values
        } catch (const std::exception &) {
            // Any backend setup failure → interpreted compute_propensity path.
            prop_jit_active = false;
            ssa_fast_loop = false;
            prop_backend = "interpreted";
            prop_lib = nullptr;
            prop_cc.reset();
            prop_jit.reset();
            prop_jit_fn = nullptr;
            prop_rxn_fn = nullptr;
            rxn_served = nullptr;
            fast_partial = false;
        }
    }

    // ─── Record initial state (post-t=0-events) ──────────────────────────────
    model.update_observables(conc.data());
    model.evaluate_functions(origin + times.t_start);
    for (int j = 0; j < n_obs; ++j) {
        obs_buf[j] = model.observables()[j].total;
    }
    result.record(0, times.t_start, conc.data(), obs_buf.data());
    if (rec_stats)
        rs_record(0, times.t_start);
    if (n_func > 0) {
        auto fvals = model.function_values();
        result.record_expressions(0, fvals.data());
    }
    if (live_tags)
        relive_row(0, times.t_start, conc.data());

    // Each rate's reads are refreshed for it alone, as the interpreter takes a
    // propensity again (interpreted_propensity), so the check costs what the
    // compiled rates read, not a refresh of the whole model: a network of
    // 60,000 reactions and one function paid 1 ms a run for it. What the probe
    // finds follows from the library, the model's definitions, the parameter
    // snapshot (volumes included) and the probe's own state: a run where none
    // of those changed since every case last agreed checks only the cases
    // that read functions, at its own start state.
    auto compiled_propensities_agree = [&]() BNGSIM_SSA_COLD_LAMBDA {
        refresh_param_vals();
        const auto &rate_reads = model.reaction_rate_reads();
        const double now = model.current_time();
        const bool every_case = impl_->agreed_lib_path != impl_->propensity_lib_open_path ||
                                impl_->agreed_epoch != model.definitions_epoch() ||
                                impl_->agreed_params != param_vals;
        const auto agree_at = [&](int r, const double *x, bool refresh) {
            const auto &reads = rate_reads[static_cast<std::size_t>(r)];
            if (refresh && reads.reads_functions)
                model.evaluate_read_plan(now, x, reads.plan);
            const double a = prop_rxn_fn(r, x, param_vals.data());
            const double b = model.compute_propensity(r, x);
            return a == b || (std::isnan(a) && std::isnan(b)) ||
                   std::fabs(a - b) <= 1e-12 * std::max(std::fabs(a), std::fabs(b));
        };
        // The cases that read functions, which every run checks: found by the
        // pass over every case, and kept with what it agreed at.
        std::vector<int> function_cases;
        if (every_case) {
            for (int r = 0; r < nr; ++r)
                if (rxn_served[r] && !reactions[r].is_rate_rule_ode && !reactions[r].ode_only &&
                    rate_reads[static_cast<std::size_t>(r)].reads_functions)
                    function_cases.push_back(r);
        }
        const std::vector<int> &kept_cases = impl_->agreed_function_cases;
        const auto agree = [&](const double *x, bool refresh) {
            if (!every_case) {
                for (int r : kept_cases)
                    if (!agree_at(r, x, refresh))
                        return false;
                return true;
            }
            for (int r = 0; r < nr; ++r)
                if (rxn_served[r] && !reactions[r].is_rate_rule_ode && !reactions[r].ode_only &&
                    !agree_at(r, x, refresh))
                    return false;
            return true;
        };
        if (!agree(conc.data(), false)) {
            impl_->agreed_lib_path.clear();
            return false;
        }
        if (!every_case)
            return true;
        impl_->agreed_lib_path.clear();
        // The volume factors are the snapshot's, after the parameters.
        const double *volume = param_vals.data() + model.parameters().size();
        std::vector<double> probe(static_cast<std::size_t>(ns));
        for (int si = 0; si < ns; ++si) {
            probe[si] = static_cast<double>(2 + (7 * si) % 11) / volume[si];
            sp_vec_ref[si].concentration = probe[si];
        }
        const bool ok = agree(probe.data(), true);
        // What the probe moved and refreshed, back to the run's state.
        for (int si = 0; si < ns; ++si)
            sp_vec_ref[si].concentration = conc[si];
        for (int r : function_cases)
            model.evaluate_read_plan(now, conc.data(),
                                     rate_reads[static_cast<std::size_t>(r)].plan);
        if (ok) {
            impl_->agreed_lib_path = impl_->propensity_lib_open_path;
            impl_->agreed_epoch = model.definitions_epoch();
            impl_->agreed_params = param_vals;
            impl_->agreed_function_cases = std::move(function_cases);
        }
        return ok;
    };
    // Issue #2349 (part 2): the compiled propensities are held to the
    // interpreter's before the run trusts them, at this state and at one where
    // every species holds a count of its own, so a rate that read the wrong
    // species, volume or parameter would differ. Where they do not agree, the
    // interpreter runs the model.
    if (prop_rxn_fn && !compiled_propensities_agree()) {
        prop_rxn_fn = nullptr;
        rxn_served = nullptr;
        prop_backend = "interpreted";
        prop_lib = nullptr;
        if (fast_partial) {
            ssa_fast_loop = false;
            fast_partial = false;
        }
    }
    psa_totals = use_psa && !cont_mode;
    impl_->dependency_graph(!use_psa    ? ProductDeps::None
                            : cont_mode ? ProductDeps::Merged
                                        : ProductDeps::Apart,
                            prop_rxn_fn != nullptr);
    // Issue #2349: with the propensities compiled, the sum tree's updates and
    // descent were a sixth of a firing on a small model with events (p21, 37
    // reactions); the flat pass is the fast loop's, a fresh sum each draw.
    if (prop_rxn_fn && !ssa_fast_loop && !select_chosen && nr <= FLAT_SELECT_MAX_NR &&
        !use_flat_select) {
        use_flat_select = true;
        flat_eff.assign(static_cast<std::size_t>(nr), 0.0);
    }
    // The table serves the discrete loop alone. The others compute more with a
    // propensity than its value: the continuous loop integrates some, reaction
    // statistics bank each, and the events-free loop of a small model has a
    // compiled vector of its own. PSA scales each rate it takes from here
    // (set_scaled). It comes before a compiled rate of
    // the same reaction, whose arithmetic is the same and which costs a call.
    // The other compiled rates are called where they are needed (direct_rates),
    // in the same runs and for the same reason.
    // BNGSIM_SSA_NO_RATE_TABLE=1 keeps every reaction on set_propensity, for
    // comparison: the same seed gives the same run bit for bit.
    {
        const char *f = std::getenv("BNGSIM_SSA_NO_RATE_TABLE");
        const bool off = f && f[0] != '\0' && f[0] != '0';
        if (!off && !rec_stats && !cont_mode && !prop_jit_active && !ssa_fast_loop) {
            rate_table.build(model, is_pc);
            use_rate_table = rate_table.size() > 0;
            impl_->rate_table_size = rate_table.size();
            for (int r = 0; prop_rxn_fn && !use_psa && r < nr && !table_keeps_start; ++r)
                table_keeps_start = rate_table.holds(r) && rxn_served[r];
            if (prop_rxn_fn) {
                bool any = false;
                direct_rates.assign(static_cast<std::size_t>(nr), 0);
                for (int r = 0; r < nr; ++r)
                    if (rxn_served[r] && !rate_table.holds(r) && !reactions[r].is_rate_rule_ode &&
                        !reactions[r].ode_only)
                        direct_rates[static_cast<std::size_t>(r)] = any = true;
                if (!any)
                    direct_rates.clear();
            }
        }
    }

    // ─── Initial propensity computation (all reactions) ──────────────────────
    recompute_all_propensities();

    // ─── Main simulation loop ────────────────────────────────────────────────

    double t = times.t_start;
    // Issue #1059: what t + tau rounded away at the last firing, carried into the
    // next one (compensated summation). Far from the origin the doubles near t
    // are coarse, 1.2e-4 apart at t = 1e12, and a waiting time below half that
    // was lost whole, or one above it rounded to a whole spacing. The clock fell
    // behind the firings, and a decay ran fast: z = -289 at t + 2 from t_start =
    // 1e12, z = -762 from 1e15. Carried, the absolute time of every firing is the
    // exact sum of the waiting times to within half a spacing, and the error no
    // longer builds up; and a sample, an event or a breakpoint is weighed against
    // that exact time, t - t_carry, so a firing that rounds onto one of them is
    // still on its own side of it. A time set rather than reached, at an event or
    // a breakpoint, starts the sum again. Only the two loops that draw a waiting
    // time from a constant a0 carry; the continuous loop places its firings on
    // panels in absolute time, and keeps the limit (issue #1059).
    double t_carry = 0.0;
    int next_output = 1;
    // 64 bits on every platform: a cap past 2^31 is one a long cannot count to
    // where long is 32 bits (issue #2352).
    std::int64_t total_steps = 0;

    // Issue #2018: the stop, asked of each row once it is recorded, as the
    // result holds it (a resized compartment's observables re-read by
    // relive_row included), at the time the row reports. Where it holds, that
    // row is the run's last: n_out comes down to it, and every loop below
    // ends as it does at the last row.
    bool stop_met = false;
    const std::vector<double> t_reported =
        (stop && origin != 0.0) ? times_in.output_times() : std::vector<double>();
    // What the triggers that read the clock read of the parameters no function
    // writes, each with its value when last asked; read_all where that cannot be
    // said. triggers_moved: one has changed since the triggers were last read.
    struct {
        std::vector<std::pair<int, double>> values;
        bool read_all = false;
        std::uint64_t writes = 0; // NetworkModel::parameter_writes() then
    } trigger_params;
    bool triggers_moved = false;
    auto ask_stop = [&]() {
        if (!stop || stop_met)
            return;
        const int k = next_output - 1;
        const double tk = origin != 0.0 ? t_reported[k] : t_out[k];
        const double *xs = result.species_data().data() + static_cast<std::size_t>(k) * ns;
        const double *os =
            n_obs > 0 ? result.observable_data().data() + static_cast<std::size_t>(k) * n_obs
                      : obs_buf.data();
        if (stop(k, tk, xs, ns, os, n_obs, false)) {
            stop_met = true;
            n_out = next_output;
        }
        // It may have set a parameter: the threshold of a trigger, and then what
        // was read ahead no longer holds, or a rate constant. Asked at every row,
        // so a run whose rows are as dense as its firings keeps its reading
        // ahead where nothing was set.
        bool moved = trigger_params.read_all;
        if (trigger_params.writes != model.parameter_writes()) {
            trigger_params.writes = model.parameter_writes();
            // PSA's compiled rates read what was set too, as its interpreted
            // ones do (issue #1949).
            if (use_psa && prop_rxn_fn)
                refresh_param_vals();
            for (auto &[k, value] : trigger_params.values) {
                const double now = model.parameters()[static_cast<std::size_t>(k)].value;
                if (!(now == value)) {
                    value = now;
                    moved = true;
                }
            }
        }
        if (moved) {
            triggers_moved = true;
            held_clear_until = -std::numeric_limits<double>::infinity();
        }
        if (!table_keeps_start)
            reread_rate_table();
        firing_changes.refresh(model);
        read_leap_volumes();
    };
    ask_stop();

    // Issue #2352: the run's stop_if, as run_network's --stop_cond. It is asked
    // of the state as it stands at the loop's time: the species, then the
    // observables and the functions read from them at that time, as a row
    // reads them, then the condition. It holds where its value is not zero, a
    // NaN included, as in run_network. Asking draws nothing and moves nothing a later draw reads,
    // so with the same seed a run whose condition never holds is the run without one. It is asked
    // here, once, before the first firing, and then by each loop where it asks the cap on the
    // firings, once a firing is complete (the species moved, the propensities refreshed, the events
    // the firing raised at its time run). Between two firings it is not asked, whatever an event, a
    // rate rule or the clock does there, as in run_network. Where it holds before the first firing
    // the run ends at its start, the first row its only one; where it holds after a firing, the run
    // ends at that firing as it does at the cap's (end_at_cap, below).
    bool stop_if_met = false;
    auto stop_if_holds = [&](double t_now) BNGSIM_SSA_OUT_OF_LINE {
        sync_state(t_now);
        const double v = eval_ref.evaluate(stop_if_expr);
        return v != 0.0; // a NaN holds, as in run_network
    };
    if (stop_if_expr >= 0 && !stop_met && stop_if_holds(times.t_start)) {
        stop_if_met = true;
        n_out = next_output;
    }

    // Times at which a rate or a trigger may jump: those the caller resolved
    // (set_breakpoints, from the model's time conditions) and the knots of every
    // time-indexed table function, whose value or slope breaks there. Sorted and
    // unique; read by both loops.
    std::vector<double> bps = impl_->breakpoints;
    for (double x : model.time_table_knots())
        bps.push_back(x);
    for (double &x : bps)
        x -= origin; // on the run's clock (issue #1059)
    std::sort(bps.begin(), bps.end());
    bps.erase(std::unique(bps.begin(), bps.end()), bps.end());

    // The resolution at which a trigger that moves with time is watched where
    // nothing else bounds it: no gap between two looks exceeds this, which is
    // the frozen-rate sub-step the loop used to take.
    const double ev_dt = (times.t_end - times.t_start) / 1000.0;

    // The first time in (t_lo, t_hi] at which any trigger changes value, with
    // the discrete state held where it is (∞ if none): a rise is an event, a
    // fall re-arms the trigger (fire_rising_edges records both). Each trigger
    // is looked at on every breakpoint in the window, between each pair of them
    // (a trigger such as `time > 37.3 && time < 37.5` is false on both edges of
    // its window), and on a grid no coarser than ev_dt; the first interval in
    // which any trigger differs from its recorded truth is bisected. Probing only
    // the window's end saw neither a trigger true between two looks nor one that
    // fell and rose again, so a periodic trigger fired once.
    // Only a trigger that reads the clock can change while the state holds; the
    // rest change at a firing, where fire_rising_edges looks at every trigger.
    std::vector<int> time_triggers;
    for (int ei = 0; ei < n_events; ++ei)
        if (model.event_trigger_reads_time(ei))
            time_triggers.push_back(ei);
    // Of those, the ones that move between two breakpoints: every one but a
    // trigger the caller named (set_piecewise_constant_triggers: its text reads
    // the clock only in comparisons of the clock with a threshold) that reads
    // no state and the clock nowhere but there. Such a trigger takes a new
    // value only where the clock passes one of its thresholds, so it is read
    // ahead, and not before each firing (issue #2369: three timed events were a
    // fifth of a firing's cost). The state is left out because a trigger that
    // reads it is read after the firing with the clock where the last look left
    // it.
    // BNGSIM_SSA_FULL_EVENT_CHECKS=1 reads every trigger that reads the clock
    // before each firing and every trigger after it, for comparison: the same
    // seed gives the same run bit for bit.
    const char *full_checks_set = std::getenv("BNGSIM_SSA_FULL_EVENT_CHECKS");
    const bool full_checks =
        full_checks_set && full_checks_set[0] != '\0' && full_checks_set[0] != '0';
    std::vector<int> moving_triggers = time_triggers;
    std::vector<int> held_triggers;
    // How far a reading ahead may go where no stop is nearer.
    double held_reach = ev_dt;
    impl_->held_triggers.clear();
    impl_->held_reads = 0;
    if (!full_checks && !impl_->pc_triggers.empty() && !time_triggers.empty()) {
        std::vector<char> pc_fn_of(static_cast<std::size_t>(model.n_functions()), 0);
        if (!impl_->pc_functions.empty()) {
            const std::unordered_set<std::string> names(impl_->pc_functions.begin(),
                                                        impl_->pc_functions.end());
            const auto &fns = model.functions();
            for (std::size_t fi = 0; fi < fns.size(); ++fi)
                pc_fn_of[fi] = names.count(fns[fi].name) ? 1 : 0;
        }
        const std::unordered_set<int> named(impl_->pc_triggers.begin(), impl_->pc_triggers.end());
        moving_triggers.clear();
        for (int ei : time_triggers) {
            bool held =
                named.count(ei) != 0 && !model.event_trigger_reads_time(ei, &pc_fn_of, true);
            if (held) {
                const NetworkModel::ReadPlan &reads =
                    model.kept_read_plan({events[ei].trigger_expr_idx});
                held = !reads.full && reads.observables.empty() && reads.species.empty();
            }
            (held ? held_triggers : moving_triggers).push_back(ei);
        }
        // Where every threshold of every held trigger is itself one of the
        // stops, as far as the next stop: nothing changes before it. The caller
        // says so of the comparisons in a trigger's own text, so such a trigger
        // reads the clock nowhere else, in no function either (where there are
        // step functions; without them `held` has just said so). Elsewhere a stop
        // may lie well away from the change it stands for (a threshold whose
        // arithmetic cancels), so no further than ev_dt; and so in a run with a
        // stop callback, which may move a threshold as it goes.
        const std::unordered_set<int> placed(impl_->placed_triggers.begin(),
                                             impl_->placed_triggers.end());
        if (!stop && !held_triggers.empty() &&
            std::all_of(held_triggers.begin(), held_triggers.end(), [&](int ei) {
                return placed.count(ei) != 0 &&
                       (impl_->pc_functions.empty() ||
                        !model.event_trigger_reads_time(ei, nullptr, true));
            }))
            held_reach = std::numeric_limits<double>::infinity();
    }
    if (stop && !time_triggers.empty()) {
        std::vector<int> exprs;
        for (int ei : time_triggers)
            exprs.push_back(events[ei].trigger_expr_idx);
        const NetworkModel::ReadPlan reads = model.read_plan(exprs);
        trigger_params.read_all = reads.full;
        trigger_params.writes = model.parameter_writes();
        for (int k : reads.parameters)
            trigger_params.values.emplace_back(
                k, model.parameters()[static_cast<std::size_t>(k)].value);
    }
    // Where a reading ahead stops: the breakpoints, and every change of a
    // held trigger's conditions the caller resolved, unfolded, on the run's
    // clock. Two a few doubles apart are one breakpoint.
    std::vector<double> held_bps = bps;
    if (!held_triggers.empty()) {
        for (double x : impl_->pc_trigger_stops)
            held_bps.push_back(x - origin);
        std::sort(held_bps.begin(), held_bps.end());
        held_bps.erase(std::unique(held_bps.begin(), held_bps.end()), held_bps.end());
    }
    // One double of the time the model reads at t on the run's clock: from a
    // far start that is coarser than t's own, and a step of less rounds back.
    const auto read_ulp = [&](double t) {
        const double x = std::fabs(origin + t);
        return std::nextafter(x, std::numeric_limits<double>::infinity()) - x;
    };
    // Whether no held trigger changes in (t_lo, t_hi], from the engine's own
    // reading of them and not from where the caller placed the breakpoints (its
    // arithmetic and the evaluator's round a threshold differently, and a stop
    // an ulp of 1e9 from the change is not at it). The triggers are read ahead
    // of the loop: at the next breakpoint, or held_reach on if that is nearer,
    // and half way there, as the window's own looks are placed. Where both hold
    // their recorded truth, nothing changes up to there (held_clear_until) and
    // the windows that end before it are passed with one comparison. Where one
    // differs, the change is bisected and the windows before it are passed; the
    // window that reaches it is looked at as every window was.
    // held_clear_until is set back whenever an event executes or a recorded
    // truth changes: an event may move a threshold.
    const auto held_differs_at = [&](double ts) -> bool {
        ++impl_->held_reads;
        clock_to(ts);
        for (int ei : held_triggers)
            if ((eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5) != trigger_was_true[ei])
                return true;
        return false;
    };
    // A reading ahead costs about three looks, so it is made once the loop's
    // windows have taken kHeldAfter looks since the last one, a window longer
    // than ev_dt taking one for each ev_dt in it: where firings are few between
    // two changes it then adds a bounded part to what the looks cost, and where
    // they are many it is paid back at once.
    constexpr int kHeldAfter = 8;
    int held_looks = 0;
    const auto no_held_change_in = [&](double t_lo, double t_hi) -> bool {
        if (t_hi <= held_clear_until)
            return true;
        const auto nb = std::upper_bound(held_bps.begin(), held_bps.end(), t_lo);
        // A window that holds a breakpoint is looked at as every window was.
        if (nb != held_bps.end() && *nb <= t_hi)
            return false;
        // Nor one no reading could reach the end of.
        if (t_hi - t_lo > held_reach)
            return false;
        held_looks += std::max(1, static_cast<int>(std::ceil((t_hi - t_lo) / ev_dt)));
        if (held_looks < kHeldAfter)
            return false;
        held_looks = 0;
        double ahead = std::min(t_lo + held_reach, times.t_end);
        const bool to_bp = nb != held_bps.end() && *nb <= ahead;
        if (to_bp)
            ahead = *nb;
        if (!(ahead > t_lo))
            return false;
        const double mid = t_lo + 0.5 * (ahead - t_lo);
        const bool has_mid = mid > t_lo && mid < ahead;
        double lo = t_lo, hi = ahead;
        bool differs = true;
        if (has_mid && held_differs_at(mid)) {
            hi = mid;
        } else if (!held_differs_at(ahead)) {
            differs = false;
        } else {
            if (has_mid)
                lo = mid;
            // At a breakpoint the change is expected on it: one look just
            // before it, in place of a bisection down to it.
            // Far enough before it that the model reads another time there.
            const double pre = ahead - 2.0 * std::max(bisect_tol(ahead), read_ulp(ahead));
            if (to_bp && pre > lo) {
                if (held_differs_at(pre))
                    hi = pre;
                else
                    lo = hi; // nothing before the breakpoint
            }
        }
        if (differs && lo < hi) {
            for (int iter = 0; iter < BISECT_MAX_ITERS && hi - lo > bisect_tol(hi); ++iter) {
                const double m = 0.5 * (lo + hi);
                if (m <= lo || m >= hi)
                    break;
                (held_differs_at(m) ? hi : lo) = m;
            }
        } else if (differs) {
            lo = ahead - 2.0 * std::max(bisect_tol(ahead), read_ulp(ahead));
        }
        held_clear_until = differs ? lo : ahead;
        // Left where the loop's time is, as a look that found nothing leaves it.
        clock_to(t_lo);
        return t_hi <= held_clear_until;
    };
    std::vector<char> probe_prev, probe_cur; // the continuous loop's scan
    auto probe_events_in_window = [&](double t_lo, double t_hi) -> double {
        double t_event = std::numeric_limits<double>::infinity();
        // A delayed execution waiting in the window stops the step at its time
        // (issue #526), as a crossing does.
        if (!pending.empty()) {
            const double t_pend = earliest_pending();
            if (t_pend > t_lo && t_pend <= std::min(t_hi, times.t_end))
                t_event = t_pend;
        }
        // Nothing past the run's end can fire in it. The discrete loop asks up
        // to its next firing, which with a tiny total propensity lies far past
        // t_end: the grid then ran to it (millions of looks, past the timeout,
        // and past INT_MAX in the look count).
        t_hi = std::min(t_hi, times.t_end);
        if (time_triggers.empty() || !(t_hi > t_lo))
            return t_event;
        // The triggers that may change in this window: the held ones only where
        // one of their stops lies in it.
        const bool skip_held = !held_triggers.empty() && no_held_change_in(t_lo, t_hi);
        const std::vector<int> &watched = skip_held ? moving_triggers : time_triggers;
        if (skip_held && impl_->held_triggers.empty())
            impl_->held_triggers = held_triggers;
        if (watched.empty())
            return t_event;
        // Until a trigger changes, its recorded truth is what each look compares
        // with, so nothing is copied or stored per window.
        bool first = true;
        double t_prev = t_lo;
        const auto look = [&](double ts) -> bool {
            if (first && !dep_graph.lean_triggers)
                sync_state(ts);
            else
                clock_to(ts);
            first = false;
            bool changed = false;
            for (int ei : watched) {
                const bool was = trigger_was_true[ei];
                if ((eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5) == was)
                    continue;
                changed = true;
                t_event = std::min(t_event, bisect_trigger(ei, t_prev, ts, was));
                clock_to(ts); // the bisection moved the functions' time
            }
            t_prev = ts;
            return changed;
        };
        // One window segment: its interior on a grid no coarser than ev_dt, at
        // least one interior look between two breakpoints, then its end.
        const auto segment = [&](double a, double b, bool both_bp) -> bool {
            const int n = std::max(both_bp ? 2 : 1, static_cast<int>(std::ceil((b - a) / ev_dt)));
            for (int k = 1; k < n; ++k)
                if (look(a + (b - a) * k / n))
                    return true;
            return look(b);
        };
        double a = t_lo;
        bool a_bp = false;
        if (!bps.empty()) {
            a_bp = std::binary_search(bps.begin(), bps.end(), t_lo);
            for (auto it = std::upper_bound(bps.begin(), bps.end(), t_lo);
                 it != bps.end() && *it < t_hi; ++it) {
                if (segment(a, *it, a_bp))
                    return t_event;
                a = *it;
                a_bp = true;
            }
        }
        segment(a, t_hi, a_bp && std::binary_search(bps.begin(), bps.end(), t_hi));
        // The model is left synced at the last time looked at. Nothing reads it
        // as t_lo's: a rate here reads no clock (or the model would be on the
        // continuous loop), and the trigger sweep and every event path sync
        // first.
        return t_event;
    };
    // The same, asked before every firing: at once where no trigger can change
    // and no delayed execution is due up to t_hi.
    const bool none_moves = moving_triggers.empty(), none_held = held_triggers.empty();
    const auto next_event_in = [&](double t_lo, double t_hi) -> double {
        if (none_moves && (none_held || t_hi <= held_clear_until) && t_hi < earliest_pending())
            return std::numeric_limits<double>::infinity();
        return probe_events_in_window(t_lo, t_hi);
    };
    // Whether an output row at ts, less than sample_event_tol below a change
    // the probe placed, comes before the change: every trigger that reads the
    // clock still reads its recorded truth at ts itself, the discrete state
    // held where the probe found it. The bisection places a change only to its
    // own precision, so a row that close to it was always deferred to record
    // the state after the event. That is right where the trigger already holds
    // at the row (`time >= 2.5` at a row at 2.5, which fires there) and wrong
    // where it does not yet: `time > 2.5` is false at 2.5, and ODE and
    // libRoadRunner record that row before the event.
    auto row_before_time_change = [&](double ts) -> bool {
        clock_to(ts);
        for (int ei : time_triggers)
            if ((eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5) != trigger_was_true[ei])
                return false;
        return true;
    };

    // Wall-clock check is hoisted out of the per-reaction hot loop with a
    // stride so the cost amortizes to a few ns/step. The stride is small
    // enough that responsiveness stays sub-100µs for typical propensity
    // densities.
    constexpr long TIMEOUT_CHECK_STRIDE = 1024;
    long steps_since_timeout_check = 0;

    // Reused event-firing batch buffer (T5): the per-firing / per-event-window
    // rising-edge sweeps below cleared-and-refilled this instead of heap-
    // allocating a fresh std::vector<int> each time. Byte-identical — same
    // contents, reused storage. Each use site aliases it as `firing`.
    std::vector<int> firing_scratch;

    // Fire, as one §4.11.6 batch, every event whose trigger is true now but
    // was not when trigger_was_true last recorded it, and leave trigger_was_true
    // holding the settled truth of every trigger. Every caller after t_start
    // goes through here. The two time-event callers used to take the batch
    // only from the events their probe had located, then record every
    // trigger's current truth; an event that rose some other way in the window
    // (a trigger on a rate-rule target, which the probe reads frozen) was
    // marked as already true and never fired, the issue #761 mechanism on
    // another path.
    //
    // It syncs the state first. A trigger reads the species, observables and
    // functions the model holds, and nothing else had put the post-firing
    // state there: after a firing the sweep read the state of the last sync,
    // and a state trigger (`S >= 5`) was caught only by the next window's
    // probe, which synced at the window's end. That probe now looks only at
    // triggers that read the clock (issue #719).
    auto fire_rising_edges = [&](double t_now) -> bool {
        sync_state(t_now);
        firing_scratch.clear();
        for (int ei = 0; ei < n_events; ++ei) {
            const bool now_true = eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5;
            if (now_true && !trigger_was_true[ei]) {
                firing_scratch.push_back(ei); // the drain marks it true
            } else {
                if (trigger_was_true[ei] != now_true)
                    held_clear_until = -std::numeric_limits<double>::infinity();
                trigger_was_true[ei] = now_true;
            }
            if (!now_true && !events[ei].persistent && !pending.empty())
                drop_pending_of(ei);
        }
        return process_firing_batch(t_now, firing_scratch);
    };

    // fire_rising_edges after a firing that refresh_after_firing(_, false)
    // followed (issue #2349). Where what the triggers read is decided, that
    // refresh left it at the post-firing state, so the triggers are read with
    // no sync of every slot; a batch that is due (a rising edge, or a delayed
    // execution due now) is then taken from a full sync, as fire_rising_edges
    // takes it. The same triggers read the same values, so the same batch
    // fires; a firing that raises nothing costs what its triggers read.
    // clock_quiet: the window probe before the firing found no trigger move,
    // so one that reads only the clock holds the truth it recorded (issue
    // #2349: three timed events were a fifth of p21's firing), and is not read:
    // only the triggers that read the state are, and where there are none, and
    // no delayed execution is due, there is nothing to do.
    const bool lean_sweep = dep_graph.lean_triggers && !full_checks;
    std::vector<int> all_triggers, state_triggers;
    for (int ei = 0; lean_sweep && ei < n_events; ++ei) {
        all_triggers.push_back(ei);
        if (dep_graph.trigger_reads_state[static_cast<std::size_t>(ei)])
            state_triggers.push_back(ei);
    }
    const bool none_reads_state = state_triggers.empty();
    auto sweep_after_firing = [&](double t_now, bool clock_quiet) -> bool {
        if (!lean_sweep)
            return fire_rising_edges(t_now);
        if (clock_quiet && none_reads_state && !(earliest_pending() <= t_now))
            return false;
        firing_scratch.clear();
        for (int ei : clock_quiet ? state_triggers : all_triggers) {
            const bool now_true = eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5;
            if (now_true && !trigger_was_true[ei]) {
                firing_scratch.push_back(ei); // the drain marks it true
            } else {
                if (trigger_was_true[ei] != now_true)
                    held_clear_until = -std::numeric_limits<double>::infinity();
                trigger_was_true[ei] = now_true;
            }
            if (!now_true && !events[ei].persistent && !pending.empty())
                drop_pending_of(ei);
        }
        if (firing_scratch.empty() && !(earliest_pending() <= t_now))
            return false;
        sync_state(t_now);
        return process_firing_batch(t_now, firing_scratch);
    };

    // Fire reaction `selected` once: its count, its species (PSA: a leap of m_r
    // molecules), the reverse-fire diagnostic. Shared by both loops.
    auto apply_firing = [&](int selected) {
        if (rec_stats)
            rs_count[selected] += 1.0;

        // 7. Execute reaction: update species populations
        //    PSA: scale stoichiometric coefficients by 1/λ_r
        //    Per-species volume_factor: SBML loader stores values as
        //    `amount/V_c`, so each ±1 amount fire is `±1/V_c` in storage
        //    units, taken on the count by fire_reaction. Default
        //    volume_factor=1.0 → identical to ±1 fires.
        double stoich_scale = 1.0;
        if (use_psa) {
            // The leap size m_r itself: 1/(1/m) is not m for 11,867 of the
            // integers below 1e5 (1/(1/98) = 98.00000000000001), which left a
            // count off a whole number after a leap.
            stoich_scale = psa_m_at[selected];
        }

        // GH #110 — sign-split firing, no non-negativity floor.
        //   dir > 0 (rate >= 0): reactants consumed, products produced (normal).
        //   dir < 0 (rate  < 0): reactants produced, products consumed — the
        //     reaction runs in reverse with propensity |rate|, exactly as the
        //     CVODE path integrates a negative rate (derivs[reactant] -= rate
        //     grows the reactant). Both directions apply the full ±step to BOTH
        //     sides, so mass is conserved and the SSA mean tracks the ODE.
        // Species counts are NOT clamped at zero: a count goes negative exactly
        // as the literal rate law dictates (matching CVODE, which has no
        // CVodeSetConstraints). Non-negativity is the modeler's job. Each
        // downward zero-crossing is recorded for the run diagnostic.
        const int dir = rxn_dir[selected];
        if (dir < 0) {
            ++reverse_fire_count;
            if (first_reverse_rxn < 0)
                first_reverse_rxn = selected;
        }
        fire_reaction(selected, dir * stoich_scale);
    };
    // After a firing at the current t: refresh the propensities it affects.
    // `full`: leave every observable and function at the post-firing state, for
    // a caller that reads them as such (the continuous loop's next panel).
    // What a firing's refresh reads first, where a propensity or a trigger
    // reads a function: only the observables and functions the firing can
    // have moved (issue #2349), or every one where that is undecided.
    auto refresh_reads = [&](int selected, bool full) BNGSIM_SSA_OUT_OF_LINE {
        if (full ? (dep_graph.has_functional_rates || dep_graph.reads_functions)
                 : (dep_graph.reads_functions && dep_graph.refresh_all)) {
            model.update_observables(conc.data());
            model.evaluate_functions(origin + t);
        } else if (!full && !dep_graph.after_fire.empty()) {
            // The species the firing changed, as sync_state writes them, for
            // an expression that reads a species itself rather than through
            // an observable; then what was read of them (issue #2349).
            for (int si : dep_graph.reaction_to_affected_species[selected])
                sp_vec_ref[si].concentration = conc[si];
            model.evaluate_read_plan(origin + t, conc.data(),
                                     dep_graph.after_fire[static_cast<std::size_t>(selected)]);
        }
    };
    // Whether refresh_reads has anything to do, on each of its two paths.
    const bool read_refresh_full = dep_graph.has_functional_rates || dep_graph.reads_functions;
    const bool read_refresh_lean =
        (dep_graph.reads_functions && dep_graph.refresh_all) || !dep_graph.after_fire.empty();
    auto refresh_after_firing = [&](int selected, bool full) {
        // 9. Update propensities for AFFECTED reactions only: O(k log N)
        //    - First what they read (refresh_reads), where that can move
        //    - Use the dependency graph's precomputed affected-reaction set (GH #190)
        //    - Recompute their propensities and update the selection structure
        if (full ? read_refresh_full : read_refresh_lean)
            refresh_reads(selected, full);

        // GH #149: refill the JIT'd propensity buffer from the post-fire conc[]
        // before the affected reactions read it (no-op when the fast path is off).
        refresh_jit_propensities();

        const auto affected = dep_graph.affected_reactions(selected);
        if (use_psa && (use_rate_table || !direct_rates.empty())) {
            set_scaled(affected);
        } else if (!direct_rates.empty()) {
            set_from_library(affected);
        } else if (use_rate_table) {
            set_from_table(affected);
        } else {
            for (int r : affected)
                set_propensity(r);
        }
        if (psa_totals)
            settle_leaps(selected);
        reread_held_rates(affected);
    };

    // A rate that reads the clock only through piecewise-constant functions
    // jumps only at a breakpoint. It is re-read once the loop's time has reached
    // a breakpoint, by whatever path got it there (the stop at the breakpoint, a
    // firing or an event landing on it, an idle stretch), at the top of each
    // loop: pc_seen counts the breakpoints at or before the last re-read.
    std::size_t pc_seen = 0;
    // Only for a run with held rates: pc_seen moves in pc_refresh_at alone.
    auto pc_next = [&]() {
        return pc_seen < bps.size() ? bps[pc_seen] : std::numeric_limits<double>::infinity();
    };
    auto pc_due = [&](double t_now) { return pc_refresh && pc_next() <= t_now; };
    // Read inside the interval the rate is constant on, (t_now, next breakpoint),
    // not at t_now: at a breakpoint a condition is still on its old side (`time()
    // > 5` is false at 5), and the rate it switches holds from just after.
    auto pc_refresh_at = [&](double t_now) {
        while (pc_seen < bps.size() && bps[pc_seen] <= t_now)
            ++pc_seen;
        const double t_hi = std::min(pc_next(), times.t_end);
        const double t_in = t_hi > t_now ? 0.5 * (t_now + t_hi) : t_now;
        pc_clock = t_in;
        sync_state(t_in);
        refresh_jit_propensities();
        for (int r : pc_rxns)
            set_propensity(r);
        model.evaluate_functions(origin + t_now);
    };
    // A guard at every output row that such a rate has not moved since it was
    // set: a classification that let a moving rate through would otherwise
    // freeze it silently, so the run is refused, loudly. Called with the state
    // and the functions at t_row. Not within a few ulps of a breakpoint, t_start
    // or t_end, where a condition may read its boundary value (`time() >= 5` at
    // 5) or the crossing Python placed may sit an ulp from the one the model
    // evaluates; and to a relative 1e-10, the compiled and interpreted rate
    // laws rounding differently. The ulps are those of the time the model reads,
    // origin + t_row: from a far t_start a row half of one past a breakpoint
    // reads the breakpoint itself (issue #1059).
    auto pc_guard = [&](double t_row) {
        if (!pc_refresh)
            return;
        const double tol = 64.0 * std::numeric_limits<double>::epsilon() *
                           std::max(1.0, std::fabs(origin + t_row));
        if (std::fabs(t_row - times.t_start) <= tol || std::fabs(times.t_end - t_row) <= tol)
            return;
        const auto it = std::lower_bound(bps.begin(), bps.end(), t_row - tol);
        if (it != bps.end() && *it <= t_row + tol)
            return;
        for (int r : pc_rxns) {
            const double v = std::fabs(model.compute_propensity(r, conc.data()));
            const double p = propensities[r];
            if (std::fabs(v - p) <= 1e-10 * std::max(v, p))
                continue;
            char buf[96];
            std::snprintf(buf, sizeof buf, " at t = %.17g (%.17g, set as %.17g)", origin + t_row, v,
                          p);
            throw std::runtime_error(
                std::string(use_psa ? "PSA" : "SSA") + ": the rate of reaction " +
                reaction_label(model, reactions[r]) + " moved between breakpoints" + buf +
                ", though its time dependence was classified piecewise constant. This is "
                "a bngsim bug; please report it.");
        }
    };

    // Issue #2352: the cap on the run's firings (max_sim_steps), as
    // run_network's -M. Each loop asks it once a firing is complete: the
    // species moved, the propensities refreshed and the events the firing
    // raised at its time run, so the state the run ends at is one a run
    // continuing from it can take up. Nothing is drawn or reordered for it,
    // and no row is taken differently before it, so with the same seed the
    // rows before the firing are those of the run without the cap. The run
    // then ends there: one more row, at the firing's time t with the state
    // after it, is the result's last (n_out comes down to it, so every loop
    // below ends as it does at the last row), and the model is left at it.
    bool cap_met = false;
    // Whether that row was written. A caller of the core whose grid ends
    // before t_end can have the continuous loop fire past the last row, where
    // the result has no row left to write: it then keeps the grid's rows.
    bool cap_row = false;
    // A row at a firing in the fast and the discrete loop, as they record a
    // row: at the loop's time t, with the state as it stands, written where
    // the next grid row goes.
    auto record_at_firing = [&]() {
        model.update_observables(conc.data());
        for (int j = 0; j < n_obs; ++j)
            obs_buf[j] = model.observables()[j].total;
        result.record(next_output, t, conc.data(), obs_buf.data());
        if (rec_stats)
            rs_record(next_output, t);
        if (n_func > 0) {
            model.evaluate_functions(origin + t);
            auto fvals = model.function_values();
            result.record_expressions(next_output, fvals.data());
            pc_guard(t);
        }
        if (live_tags)
            relive_row(next_output, t, conc.data());
    };
    // The cap's row in those loops.
    auto end_at_cap = [&]() BNGSIM_SSA_COLD_LAMBDA {
        cap_met = true;
        if (next_output >= n_out)
            return;
        record_at_firing();
        ++next_output;
        n_out = next_output;
        cap_row = true;
    };

    // Issue #2352: a row every step_interval firings (output_step_interval),
    // as run_network's -I: at the firing that brings the run's count to a
    // multiple of it, counted from the run's start, a row at that firing's
    // time with the state after it. Each loop asks where it asks the cap, once
    // the firing is complete, and the firing a cap or a stop_if ends the run
    // at has that end's row alone. The row is written as a grid row is, where
    // the next grid row goes (row next_output, which no grid row has taken
    // yet), then moved out to step_rows, which leaves that row as it was; the
    // rows go among the grid's once the run is over (Result::merge_rows), each
    // before the grid row it was written in the place of. So no grid row is
    // taken differently, and nothing is drawn or reordered: with the same seed
    // the rows at the grid's times are those of the run without it. A firing
    // past the grid's last row (see cap_row) writes none.
    //
    // next_mark is the count of firings at which a loop has something to do,
    // the cap or the next of these rows, whichever is first: one comparison a
    // firing, as for the cap alone, and the same one where no interval is
    // set.
    Result step_rows;
    std::vector<int> step_before;
    std::int64_t next_step_row = step_interval;
    std::int64_t next_mark = std::min(step_cap, next_step_row);
    auto keep_step_row = [&]() {
        result.move_row_out(next_output, origin + t, step_rows);
        step_before.push_back(next_output);
    };
    // The count the next of these rows is due at, once one is.
    auto after_step_row = [&]() {
        next_step_row = step_interval > std::numeric_limits<std::int64_t>::max() - next_step_row
                            ? std::numeric_limits<std::int64_t>::max()
                            : next_step_row + step_interval;
        return std::min(step_cap, next_step_row);
    };
    // The row in the fast and the discrete loop; the count the loop next
    // stops at.
    auto step_row = [&]() BNGSIM_SSA_COLD_LAMBDA {
        if (next_output < n_out) {
            record_at_firing();
            keep_step_row();
        }
        return after_step_row();
    };

    // ─── GH #190: RR-style recompute-all + flat-scan fast loop ────────────────
    //
    // Engaged (ssa_fast_loop, decided above) when a value-specialized propensity
    // vector is available and the model is recompute-all eligible. The whole
    // vector is refilled with ONE native call, which makes the dependency-graph
    // incremental machinery (the affected-set lookup + per-affected
    // set_propensity + sum-tree update that the main loop below runs every step)
    // pure overhead. RoadRunner's direct method instead recomputes every
    // propensity each step and flat-scans a single contiguous cumulative pass
    // that both sums (a0) and selects. This branch mirrors that: one refill, one
    // flat pass for a0 + sign, one flat scan for selection — no dependency graph,
    // no sum tree, and no per-step model.set_current_time (time() is unread for
    // pure mass-action, so the main loop's out-of-line call is exactly the
    // bookkeeping this branch sheds; the final write-back still publishes t). It
    // is bit-identical to the incremental flat+JIT realization: the same
    // |a_jit[r]| values, the same index-order sum, the same index-order scan, and
    // the same RNG draw order (one r1 for τ, one r2 for selection).
    if (ssa_fast_loop) {
        int fast_last = -1; // the reaction fired last; -1: refresh all
        while (next_output < n_out) {
            if (budget.active() && ++steps_since_timeout_check >= TIMEOUT_CHECK_STRIDE) {
                budget.check();
                steps_since_timeout_check = 0;
            }

            // One native call refills the entire propensity vector from conc[]
            // (param_vals is constant across this events-free fast loop). With
            // per-reaction propensities, only the ones the last firing affects
            // (issue #2349); a value that is not a number is taken again by
            // the interpreter, which refuses it below if it is one too.
            if (fast_partial) {
                const auto refill = [&](int r) {
                    if (!rxn_served[r]) {
                        a_jit[r] = model.compute_propensity(r, conc.data());
                        return;
                    }
                    double v = prop_rxn_fn(r, conc.data(), param_vals.data());
                    if (!std::isfinite(v))
                        v = interpreted_propensity(r);
                    a_jit[r] = v;
                };
                if (fast_last < 0) {
                    for (int r = 0; r < nr; ++r)
                        refill(r);
                } else {
                    for (int r : dep_graph.affected_reactions(fast_last))
                        refill(r);
                }
            } else {
                prop_jit_fn(conc.data(), param_vals.data(), a_jit.data());
            }
            if (rec_stats) { // GH #616 — the refilled vector is in force from t on
                for (int r = 0; r < nr; ++r)
                    rs_bank(r, t, (a_jit[r] < 0.0) ? -a_jit[r] : a_jit[r]);
            }

            // Single contiguous pass: total propensity a0 over |a_jit| plus each
            // reaction's firing direction (GH #110 sign-split — store |rate| for
            // selection, fire in reverse when the literal rate law is negative).
            double a0 = 0.0;
            for (int r = 0; r < nr; ++r) {
                double sp = a_jit[r];
                if (sp < 0.0) {
                    rxn_dir[r] = -1;
                    a0 -= sp;
                } else {
                    rxn_dir[r] = 1;
                    a0 += sp;
                }
            }
            if (!std::isfinite(a0)) { // issue #809: NaN fails every comparison below
                for (int r = 0; r < nr; ++r)
                    if (!std::isfinite(a_jit[r]))
                        refuse_nonfinite_propensity(r, a_jit[r], t);
                refuse_nonfinite_propensity(-1, a0, t);
            }

            // Stuck — fast-forward all remaining samples at the frozen state.
            if (a0 <= 0.0) {
                model.update_observables(conc.data());
                for (int j = 0; j < n_obs; ++j)
                    obs_buf[j] = model.observables()[j].total;
                while (next_output < n_out) {
                    result.record(next_output, t_out[next_output], conc.data(), obs_buf.data());
                    if (rec_stats)
                        rs_record(next_output, t_out[next_output]);
                    // Issue #569 — the frozen state still has function values, and
                    // every other recording site in this loop pairs record() with
                    // them. Leaving these rows untouched is not "unrecorded":
                    // set_expression_names zero-fills expressions_, so they read
                    // back as a perfectly plausible 0.0 with no sentinel.
                    if (n_func > 0) {
                        model.evaluate_functions(origin + t_out[next_output]);
                        auto fvals = model.function_values();
                        result.record_expressions(next_output, fvals.data());
                    }
                    if (live_tags)
                        relive_row(next_output, t_out[next_output], conc.data());
                    ++next_output;
                    ask_stop();
                }
                break;
            }

            // Time to next reaction: tau = -ln(r1) / a0.
            double r1 = next_u01();
            while (r1 == 0.0)
                r1 = next_u01();
            double tau = -std::log(r1) / a0;
            const double tau_carried = tau - t_carry;
            double t_proposed = t + tau_carried;
            // An infinite wait (a subnormal a0) carries nothing: inf - inf is a
            // NaN, past which no sample would ever be read.
            const double carry_next =
                std::isfinite(t_proposed) ? (t_proposed - t) - tau_carried : 0.0;

            // Record output points strictly before the fire time. Evaluated per
            // sample, matching the main loop byte-for-byte. `time_dependent_rates`
            // gates this branch off, and since #654 that gate is the syntactic
            // `functions_use_time()` — so the functions reaching here really are
            // time-invariant and a single pre-loop evaluation would do. Per
            // sample anyway: it is the same answer at a cost this branch does not
            // notice (it runs once per output row, not once per fire), and it is
            // the one form that stays correct if the gate ever widens again.
            // At the firing's exact time, t_proposed - carry_next: a firing that
            // rounds onto a sample time is not after it (issue #1059).
            while (next_output < n_out && t_proposed - t_out[next_output] >= carry_next) {
                model.update_observables(conc.data());
                for (int j = 0; j < n_obs; ++j)
                    obs_buf[j] = model.observables()[j].total;
                result.record(next_output, t_out[next_output], conc.data(), obs_buf.data());
                if (rec_stats)
                    rs_record(next_output, t_out[next_output]);
                if (n_func > 0) {
                    model.evaluate_functions(origin + t_out[next_output]);
                    auto fvals = model.function_values();
                    result.record_expressions(next_output, fvals.data());
                }
                if (live_tags)
                    relive_row(next_output, t_out[next_output], conc.data());
                ++next_output;
                ask_stop();
            }
            if (next_output >= n_out)
                break;

            // Select the reaction: flat cumulative scan in index order (the same
            // selection semantics as the tree descent, contiguous + L1-hot).
            // Strict, as sel_find is: a weight-0 reaction is never taken.
            double target = next_u01() * a0;
            double cum = 0.0;
            int selected = -1;
            int last_positive = nr - 1;
            for (int r = 0; r < nr; ++r) {
                double sp = a_jit[r];
                sp = (sp < 0.0) ? -sp : sp;
                cum += sp;
                if (sp > 0.0)
                    last_positive = r;
                if (cum > target) {
                    selected = r;
                    break;
                }
            }
            if (selected < 0)
                selected = last_positive;

            if (rec_stats)
                rs_count[selected] += 1.0;

            // Execute (GH #110 sign-split firing, no non-negativity floor;
            // stoich_scale is 1 because PSA is gated out of this path).
            const int dir = rxn_dir[selected];
            if (dir < 0) {
                ++reverse_fire_count;
                if (first_reverse_rxn < 0)
                    first_reverse_rxn = selected;
            }
            fire_reaction(selected, static_cast<double>(dir));
            fast_last = selected;

            // Advance time only (see header note: no per-step set_current_time).
            t = t_proposed;
            t_carry = carry_next;
            ++total_steps;
            if (stop_if_expr >= 0 && stop_if_holds(t)) // issue #2352
                stop_if_met = true;
            if (stop_if_met || total_steps >= next_mark) { // issue #2352
                if (stop_if_met || total_steps >= step_cap) {
                    end_at_cap();
                    break;
                }
                next_mark = step_row();
            }
        }
    }

    // ─── The continuous loop: time-dependent rates and rate rules ─────────────
    //
    // Issues #719, #751, #753. Between two firings the discrete state is fixed,
    // but a model with time-dependent rates or rate rules still moves: every
    // dynamic propensity (see is_dyn) follows t and the rate-rule targets y,
    // and y follows its ODE. The next firing is then at the time τ where the
    // integrated hazard
    //     H(τ) = A_s·(τ − t) + ∫_t^τ a_d(s, y(s)) ds
    // reaches an Exp(1) draw E, A_s being the constant sum the tree holds and
    // a_d the sum of the dynamic propensities; which reaction fires is chosen
    // from the propensities at τ. That is exact for the time-inhomogeneous
    // process (the time-change theorem), where the old loop held every rate
    // fixed over windows of horizon/1000 and moved y by forward Euler: results
    // depended on the run's length (2-6x off, #719), an idle jump to an event
    // froze the rates and took one Euler step over the whole gap (x' = -x went
    // to -8, #751), and a stiff rate rule blew up (#753).
    //
    // The loop steps (y, ∫a_d) together over panels with error control:
    //   - y by an L-stable Rosenbrock method (Shampine & Reichelt's ode23s,
    //     order 2 with a third-order error estimate and dense output), with a
    //     finite-difference Jacobian. Being implicit it takes stiff rate rules
    //     in its stride; being one-step it restarts after a firing at no cost.
    //   - ∫a_d by Simpson's rule over the panel, error-controlled against the
    //     midpoint rule, with a_d evaluated on the dense y. Inside the panel the
    //     quadratic through a_d's three values gives H as a cubic, on which τ
    //     is found; an event trigger (which may read y) is checked at the
    //     panel's end and located on the dense y.
    // A panel never crosses a breakpoint (a time at which a rate jumps, from
    // set_breakpoints) or t_end. After a firing or an event the discrete state
    // has moved, and the next panel starts from there.
    //
    // Tolerances: rate-rule targets rtol 1e-6, atol 1e-9; the hazard integral
    // 1e-7 + 1e-6·|∫| per panel, so a firing time is off by far less than the
    // spread of the draw that places it.
    //
    // A piecewise-constant rate was set at t_start, where a condition reads its
    // boundary value (`time() > 0` at 0); it holds the first interval's value.
    if (pc_refresh)
        pc_refresh_at(t);
    if (time_dependent_rates) {
        const int m = static_cast<int>(rate_rule_odes.size());
        const int nd = static_cast<int>(dyn.size());
        constexpr double RTOL_Y = 1e-6, ATOL_Y = 1e-9;
        constexpr double RTOL_H = 1e-6, ATOL_H = 1e-7;
        const double dR = 1.0 / (2.0 + std::sqrt(2.0)); // ode23s
        const double e32 = 6.0 + std::sqrt(2.0);
        const bool need_dyn_nodes = rec_stats || use_psa;

        // A firing that changes no species a dynamic propensity reads leaves the
        // panel's a_d polynomial valid past it: the loop carries on in the same
        // panel from the firing, with a fresh draw, instead of evaluating a_d at
        // five new nodes. A rate that reads only time (a forcing, a dosing
        // schedule) keeps its panel through every firing. Only without rate
        // rules, whose trajectory a firing redirects. Decided once, per reaction,
        // from what each dynamic propensity reads; anything that cannot be
        // decided (a table function, a species a rule sets) keeps no panel.
        std::vector<char> fire_keeps_panel(nr, 0);
        if (m == 0) {
            std::vector<char> read(ns, 0);
            bool all = false;
            std::vector<int> sup;
            for (int r : dyn) {
                if (!model.reaction_rate_species_support(r, sup)) {
                    all = true;
                    break;
                }
                for (int si : sup) {
                    if (species_list[si].continuous)
                        all = true;
                    read[si] = 1;
                }
                if (use_psa) // the leap m_r reads the products' populations too
                    for (int pi : reactions[r].product_indices)
                        if (pi >= 1 && pi <= ns)
                            read[pi - 1] = 1;
                if (all)
                    break;
            }
            if (!all)
                for (int r = 0; r < nr; ++r) {
                    char keeps = 1;
                    for (int si : dep_graph.reaction_to_affected_species[r])
                        if (read[si])
                            keeps = 0;
                    fire_keeps_panel[r] = keeps;
                }
        }
        // The reactions a firing of which restarts the panel (issue #1059, at
        // the panel's start below).
        std::vector<int> restart_rxns;
        for (int r = 0; r < nr; ++r)
            if (!fire_keeps_panel[r] && !reactions[r].is_rate_rule_ode && !reactions[r].ode_only)
                restart_rxns.push_back(r);
        // ...and whether that firing's refresh can skip the observables and
        // functions: only when no static propensity it moves reads a function
        // (a Functional rate that reads no time is static, and reads them).
        std::vector<char> lean_ok(nr, 1);
        {
            const std::vector<char> reads_fn = model.rates_reading_functions();
            std::vector<char> static_reads_fn(nr, 0);
            for (int r = 0; r < nr; ++r)
                static_reads_fn[r] =
                    !is_dyn[r] && (reactions[r].rate_law_type == RateLawType::Functional ||
                                   reads_fn[static_cast<std::size_t>(r)]);
            for (int r = 0; r < nr; ++r)
                for (int a : dep_graph.affected_reactions(r))
                    if (static_reads_fn[a])
                        lean_ok[r] = 0;
        }

        std::vector<double> y(m), y1(m), ytmp(m), F0(m), F1(m), F2(m), Tt(m);
        std::vector<double> k1(m), k2(m), k3(m), J(static_cast<std::size_t>(m) * m);
        std::vector<double> W(static_cast<std::size_t>(m) * m);
        std::vector<int> piv(m);
        // The panel's five nodes: Gauss–Lobatto, θ = 0, ½ ∓ √(3/7)/2, ½, 1. Equally
        // spaced nodes aliased a rate periodic in their spacing: at its cap of
        // ev_dt a panel's quarter points are whole periods of a rate of period
        // ev_dt/4, which read as constant (E[N] came out twice the truth, z = 106).
        // The Lobatto gaps are incommensurate, so no period lines up with them.
        const double NODE[5] = {0.0, 0.5 - 0.5 * std::sqrt(3.0 / 7.0), 0.5,
                                0.5 + 0.5 * std::sqrt(3.0 / 7.0), 1.0};
        // Dynamic propensities at those nodes.
        std::vector<std::vector<double>> dnv(5, std::vector<double>(need_dyn_nodes ? nd : 0));
        std::vector<double> dnow(nd);
        for (int i = 0; i < m; ++i)
            y[i] = conc[rate_rule_odes[i].target0];

        // What a look inside a panel reads: at a node the dynamic propensities
        // and the rate rules, between nodes the triggers. A run takes at least
        // 1000 panels however short it is, and a look that refreshed every
        // observable and function cost BIOMD0000000235 (734 functions, 8 looks a
        // panel) 72 ms a run. Each look refreshes what it reads alone; a row, a
        // firing and an event refresh everything, as before. Not where a read
        // cannot be decided (a rateOf, a table function), nor under
        // BNGSIM_SSA_FULL_REFRESH.
        NetworkModel::ReadPlan node_reads;
        bool lean_nodes = !impl_->dep_graph_full_refresh;
        if (lean_nodes) {
            const std::vector<NetworkModel::RateReads> &reads = model.reaction_rate_reads();
            std::set<int> observables, groups;
            const auto add = [&](int r) {
                const NetworkModel::RateReads &rr = reads[static_cast<std::size_t>(r)];
                lean_nodes = lean_nodes && rr.decided;
                observables.insert(rr.plan.observables.begin(), rr.plan.observables.end());
                groups.insert(rr.plan.groups.begin(), rr.plan.groups.end());
            };
            for (int r : dyn)
                add(r);
            for (const auto &rr : rate_rule_odes)
                add(rr.rxn);
            node_reads.observables.assign(observables.begin(), observables.end());
            node_reads.groups.assign(groups.begin(), groups.end());
        }
        // ...and the same at a node where the observables are current.
        NetworkModel::ReadPlan node_functions;
        node_functions.groups = node_reads.groups;
        // The species list holds conc[] but for the rate-rule targets (cleared
        // by a firing), and the last refresh was of part of the model.
        bool species_current = false, partly_read = false;
        auto refresh_read = [&](double s, const NetworkModel::ReadPlan &reads) {
            if (!species_current) {
                for (int si = 0; si < ns; ++si)
                    sp_vec_ref[si].concentration = conc[si];
                species_current = true;
            } else {
                for (const auto &rr : rate_rule_odes)
                    sp_vec_ref[rr.target0].concentration = conc[rr.target0];
            }
            model.evaluate_read_plan(origin + s, conc.data(), reads);
            partly_read = true;
        };
        // The model at s for the triggers alone.
        auto sync_triggers = [&](double s) {
            if (dep_graph.lean_triggers)
                refresh_read(s, dep_graph.trigger_reads);
            else
                sync_state(s);
        };

        // The model's observables hold the current discrete state, those the
        // nodes read at least (cleared by anything that moves it outside a sync).
        bool obs_current = false;
        // Put a rate-rule state into conc[] (and the count array beside it).
        auto load_y = [&](const double *yv) {
            for (int i = 0; i < m; ++i) {
                const int x = rate_rule_odes[i].target0;
                conc[x] = yv[i];
                counts[x] = conc[x] * rate_rule_odes[i].vf;
            }
        };
        // The continuous right-hand side at (s, yv): the rate-rule derivatives
        // into fout (when non-null) and the dynamic propensities (each |a| into
        // raw when non-null); returns their effective sum (PSA: each over m_r).
        auto eval_cont = [&](double s, const double *yv, double *fout, double *raw, bool want_dyn,
                             bool synced = false) -> double {
            if (!synced) {
                if (m > 0 || !obs_current) {
                    load_y(yv);
                    if (lean_nodes)
                        refresh_read(s, node_reads);
                    else
                        sync_state(s);
                    obs_current = true;
                } else if (lean_nodes) {
                    refresh_read(s, node_functions);
                } else {
                    // No rate rule: across a panel only time moves, so the
                    // observables already hold this state; only the functions
                    // of time need evaluating.
                    model.evaluate_functions(origin + s);
                }
            }
            if (fout) {
                for (int i = 0; i < m; ++i) {
                    const auto &rr = rate_rule_odes[i];
                    const double f = model.compute_propensity(rr.rxn, conc.data());
                    if (!std::isfinite(f))
                        throw std::runtime_error(
                            std::string(use_psa ? "PSA" : "SSA") + ": the rate rule for " +
                            model.species()[rr.target0].name + " evaluates to " +
                            (std::isnan(f) ? "nan" : (f > 0 ? "inf" : "-inf")) +
                            " at t=" + std::to_string(origin + s));
                    fout[i] = rr.per_species ? f / rr.vf : f;
                }
            }
            double sum = 0.0;
            if (!want_dyn)
                return sum;
            for (int k = 0; k < nd; ++k) {
                const int r = dyn[k];
                const double v = model.compute_propensity(r, conc.data());
                if (!std::isfinite(v))
                    refuse_nonfinite_propensity(r, v, s);
                const double a = v < 0.0 ? -v : v;
                if (raw)
                    raw[k] = a;
                sum += use_psa ? a * scaling_factors[r] : a;
            }
            return sum;
        };

        // Dense LU of the small W = I − h·d·J (partial pivoting); false if singular.
        auto lu = [&]() -> bool {
            for (int c = 0; c < m; ++c) {
                int p = c;
                double best = std::fabs(W[static_cast<std::size_t>(c) * m + c]);
                for (int r2 = c + 1; r2 < m; ++r2) {
                    const double v = std::fabs(W[static_cast<std::size_t>(r2) * m + c]);
                    if (v > best) {
                        best = v;
                        p = r2;
                    }
                }
                if (!(best > 0.0))
                    return false;
                piv[c] = p;
                if (p != c)
                    for (int j = 0; j < m; ++j)
                        std::swap(W[static_cast<std::size_t>(c) * m + j],
                                  W[static_cast<std::size_t>(p) * m + j]);
                const double d = W[static_cast<std::size_t>(c) * m + c];
                for (int r2 = c + 1; r2 < m; ++r2) {
                    double &l = W[static_cast<std::size_t>(r2) * m + c];
                    l /= d;
                    for (int j = c + 1; j < m; ++j)
                        W[static_cast<std::size_t>(r2) * m + j] -=
                            l * W[static_cast<std::size_t>(c) * m + j];
                }
            }
            return true;
        };
        auto solve = [&](std::vector<double> &b) {
            for (int c = 0; c < m; ++c)
                if (piv[c] != c)
                    std::swap(b[c], b[piv[c]]);
            for (int r2 = 1; r2 < m; ++r2)
                for (int j = 0; j < r2; ++j)
                    b[r2] -= W[static_cast<std::size_t>(r2) * m + j] * b[j];
            for (int r2 = m - 1; r2 >= 0; --r2) {
                for (int j = r2 + 1; j < m; ++j)
                    b[r2] -= W[static_cast<std::size_t>(r2) * m + j] * b[j];
                b[r2] /= W[static_cast<std::size_t>(r2) * m + r2];
            }
        };

        // Panel state: [t, t + hh], a_d at its start, middle and end (A0, A1,
        // A2), the Rosenbrock stages k1, k2 for the dense y.
        double Av[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, hh = 0.0;
        double &A0 = Av[0];
        // No panel longer than ev_dt: a stretch where the rate reads 0 at every
        // node has no error to measure, and a step left to grow 5× a panel would
        // walk over a bump or pulse between two nodes.
        const double hmax = ev_dt;
        double h = hmax;
        bool fresh = true;   // F0/A0 must be evaluated at (t, y)
        bool synced = false; // ...and the model already holds the state at t
        bool jac_ok = false; // J and ∂f/∂t are for the current panel start
        std::size_t next_bp = 0;

        auto dense_y = [&](double th, double *out) {
            const double c1 = th * (1.0 - th) / (1.0 - 2.0 * dR);
            const double c2 = th * (th - 2.0 * dR) / (1.0 - 2.0 * dR);
            for (int i = 0; i < m; ++i)
                out[i] = y[i] + hh * (c1 * k1[i] + c2 * k2[i]);
        };
        // The quartic through five values at the panel's nodes in the monomial
        // basis: c = V⁻¹ v, V[i][k] = θ_i^k, inverted once here.
        double Vinv[5][5];
        {
            double V[5][10];
            for (int i = 0; i < 5; ++i)
                for (int k = 0; k < 10; ++k)
                    V[i][k] = k < 5 ? std::pow(NODE[i], k) : (k - 5 == i ? 1.0 : 0.0);
            for (int c = 0; c < 5; ++c) {
                int p = c;
                for (int r2 = c + 1; r2 < 5; ++r2)
                    if (std::fabs(V[r2][c]) > std::fabs(V[p][c]))
                        p = r2;
                for (int k = 0; k < 10; ++k)
                    std::swap(V[c][k], V[p][k]);
                const double d = V[c][c];
                for (int k = 0; k < 10; ++k)
                    V[c][k] /= d;
                for (int r2 = 0; r2 < 5; ++r2)
                    if (r2 != c) {
                        const double f = V[r2][c];
                        for (int k = 0; k < 10; ++k)
                            V[r2][k] -= f * V[c][k];
                    }
            }
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j)
                    Vinv[i][j] = V[i][5 + j];
        }
        auto coeffs = [&](const double v[5], double c[5]) {
            for (int k = 0; k < 5; ++k) {
                c[k] = 0.0;
                for (int j = 0; j < 5; ++j)
                    c[k] += Vinv[k][j] * v[j];
            }
        };
        // ∫_0^θ of the quartic with coefficients c, in time units.
        auto poly_int = [&](const double c[5], double th) {
            double acc = 0.0;
            for (int k = 4; k >= 0; --k)
                acc = acc * th + c[k] / (k + 1);
            return hh * th * acc;
        };
        double Ac[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; // the panel's a_d quartic
        auto L_at = [&](double th) { return poly_int(Ac, th); };
        auto quad_int = [&](int k, double th) { // one dynamic reaction's integral
            const double v[5] = {dnv[0][k], dnv[1][k], dnv[2][k], dnv[3][k], dnv[4][k]};
            double c[5];
            coeffs(v, c);
            return poly_int(c, th);
        };

        // Dynamic reactions' integrated propensities (stats, PSA): banked up to
        // bank_th of the current panel.
        double bank_th = 0.0;
        auto bank_dyn = [&](double th) {
            if (!need_dyn_nodes || th <= bank_th)
                return;
            for (int k = 0; k < nd; ++k) {
                const int r = dyn[k];
                const double I = quad_int(k, th) - quad_int(k, bank_th);
                if (rec_stats)
                    rs_integral[r] += I;
                if (use_psa) {
                    psa_exact_int += I;
                    psa_scaled_int += I * scaling_factors[r];
                    psa_qexc_int[r] += (psa_m_at[r] - 1.0) * I;
                }
            }
            bank_th = th;
        };

        // Record output row next_output at time tk = t + th·hh (inside the panel).
        auto record_at = [&](double tk, double th) {
            if (m > 0) {
                dense_y(th, ytmp.data());
                load_y(ytmp.data());
            }
            sync_state(tk);
            partly_read = false;
            pc_guard(tk);
            for (int j = 0; j < n_obs; ++j)
                obs_buf[j] = model.observables()[j].total;
            result.record(next_output, tk, conc.data(), obs_buf.data());
            if (rec_stats) {
                for (int r = 0; r < nr; ++r)
                    rs_scratch[r] = rs_integral[r] + rs_a[r] * (tk - rs_last_t[r]);
                if (need_dyn_nodes)
                    for (int k = 0; k < nd; ++k)
                        rs_scratch[dyn[k]] += quad_int(k, th) - quad_int(k, bank_th);
                result.record_reaction_stats(next_output, rs_count.data(), rs_scratch.data());
            }
            if (n_func > 0) {
                auto fvals = model.function_values();
                result.record_expressions(next_output, fvals.data());
            }
            if (live_tags)
                relive_row(next_output, tk, conc.data());
            ++next_output;
            ask_stop();
        };
        // Issue #2352: the row at a firing that output_step_interval asks
        // for, at t with the state as it stands: no dense step and no partial
        // integral (the integrals were banked up to the firing), as for the
        // row a cap ends the run at, and then the panel as it was, which the
        // loop may go on in.
        auto step_row_here = [&]() BNGSIM_SSA_COLD_LAMBDA {
            if (next_output < n_out) {
                const double hh_panel = hh, bank_panel = bank_th;
                hh = 0.0;
                bank_th = 0.0;
                record_at(t, 0.0);
                hh = hh_panel;
                bank_th = bank_panel;
                --next_output;
                keep_step_row();
            }
            return after_step_row();
        };

        // The triggers the panel's probe watches: with rate rules any trigger
        // may read a target that moves; without, only one that reads the clock
        // can change between firings.
        std::vector<int> all_triggers;
        if (m > 0)
            for (int ei = 0; ei < n_events; ++ei)
                all_triggers.push_back(ei);
        const std::vector<int> &watched = m > 0 ? all_triggers : time_triggers;
        // Whether row tk = tp + th·hh, less than sample_event_tol below an event
        // the probe placed at th_ev, comes before it: every watched trigger
        // still reads its recorded truth at tk (row_before_time_change, for
        // this loop). The clock is read at tk, and the rate-rule state a
        // bisection tolerance ahead, as the ODE run reads a row's state half a
        // root tolerance ahead (#1133). The integral lands a few ulps either
        // side of a crossing on the row, so `q' = 0.1; at (q >= 2.5)` with a
        // row at 25 read q = 2.4999999999999933 or 2.5000000000000373 as the
        // grid's end moved, and the row held the state before the event at
        // t_end = 25, 27, 30, 50 and after it at 26, 40 (issue #1658). No
        // further than the event itself. A trigger on the clock alone reads as
        // before (`time > 25` holds the row at 25 before its event); one that
        // compares the state with the clock reads them a tolerance apart, as
        // the ODE run does, so `q' = 1; at (q > time)` with q == time, never
        // met exactly, fires at the first row, under ODE as here.
        auto row_before_event = [&](double th, double tk, double th_ev) -> bool {
            if (m > 0) {
                dense_y(std::min(th_ev, th + bisect_tol(tk) / hh), ytmp.data());
                load_y(ytmp.data());
            }
            sync_state(tk);
            for (int ei : watched)
                if ((eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5) != trigger_was_true[ei])
                    return false;
            return true;
        };

        auto draw_exp = [&]() {
            double r1 = next_u01();
            while (r1 == 0.0)
                r1 = next_u01();
            return -std::log(r1);
        };
        double E = draw_exp();
        double Hz = 0.0; // hazard accumulated since the last firing
        // The panel is [tp, s1p], hh long; the loop is at t = tp + th0·hh inside
        // it (th0 = 0 but after a firing that kept the panel). h_next_p is the
        // step the panel's error test proposed for the next one.
        double tp = t, th0 = 0.0, s1p = t, h_next_p = h;
        bool carry = false;
        // A firing that did not keep its panel: the next panel starts at its
        // time, rounded onto the run's clock (issue #1059, below).
        bool restarted_at_firing = false;
        // How far the run's clock stands past that firing's exact time (below
        // it when negative): the hazard of that stretch is owed to the next
        // waiting time, which counts from the exact time (issue #1436).
        double restart_lag = 0.0;
        constexpr int MAX_FLOOR_STEPS = 100;
        int floor_steps = 0; // panels accepted at hmin in a row
        constexpr long MAX_TINY_PANELS = 1000000;
        long tiny_panels = 0;

        while (t < times.t_end && !stop_met && !stop_if_met) {
            if (budget.active() && ++steps_since_timeout_check >= TIMEOUT_CHECK_STRIDE) {
                budget.check();
                steps_since_timeout_check = 0;
            }
            if (pc_due(t)) {
                // A new panel from here, on the re-read rates.
                pc_refresh_at(t);
                carry = false;
                fresh = true;
                synced = false;
            }
            while (next_bp < bps.size() && bps[next_bp] <= t)
                ++next_bp;
            double t_stop =
                (next_bp < bps.size() && bps[next_bp] < times.t_end) ? bps[next_bp] : times.t_end;
            // A delayed execution ends the panel at its time (issue #526).
            const double t_pend =
                pending.empty() ? std::numeric_limits<double>::infinity() : earliest_pending();
            const bool stop_at_pending = t_pend > t && t_pend <= t_stop;
            if (stop_at_pending)
                t_stop = t_pend;

            const double hmin =
                64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(t));
            if (!carry) {
                if (fresh) {
                    A0 = eval_cont(t, y.data(), F0.data(), need_dyn_nodes ? dnv[0].data() : nullptr,
                                   true, synced);
                    fresh = false;
                    synced = false;
                    jac_ok = false;
                }
                if (m > 0 && !jac_ok) {
                    // Finite-difference Jacobian ∂f/∂y and ∂f/∂t at the panel start.
                    const double sq = std::sqrt(std::numeric_limits<double>::epsilon());
                    for (int j = 0; j < m; ++j) {
                        ytmp = y;
                        const double dj = sq * std::max(std::fabs(y[j]), 1e-3);
                        ytmp[j] += dj;
                        eval_cont(t, ytmp.data(), F1.data(), nullptr, false);
                        for (int i = 0; i < m; ++i)
                            J[static_cast<std::size_t>(i) * m + j] = (F1[i] - F0[i]) / dj;
                    }
                    double dt = sq * std::max(std::fabs(t), std::max(h, 1e-8));
                    // The model reads origin + t. From a far t_start a step below
                    // its rounding reads no change in the clock, or a whole ulp of
                    // it, and ∂f/∂t came out 0 or a spike (issue #1059). Step at
                    // least two of those ulps, or the panel where it is shorter
                    // (whose stages see no more of the clock than that), and
                    // divide by the step the clock read: none is no change in f.
                    if (origin != 0.0)
                        dt = std::max(dt, std::min(h, 2.0 * std::numeric_limits<double>::epsilon() *
                                                          std::fabs(origin + t)));
                    eval_cont(t + dt, y.data(), Tt.data(), nullptr, false);
                    const double dt_read = origin != 0.0 ? (origin + (t + dt)) - (origin + t) : dt;
                    for (int i = 0; i < m; ++i)
                        Tt[i] = dt_read > 0.0 ? (Tt[i] - F0[i]) / dt_read : 0.0;
                    jac_ok = true;
                }

                // One error-controlled panel.
                double h_next = h;
                h = std::min(h, hmax);
                while (true) {
                    const bool to_stop = h >= t_stop - t;
                    hh = to_stop ? t_stop - t : h;
                    const double s1 = to_stop ? t_stop : t + hh;
                    double err = 0.0;
                    if (m > 0) {
                        for (int i = 0; i < m; ++i)
                            for (int j = 0; j < m; ++j)
                                W[static_cast<std::size_t>(i) * m + j] =
                                    (i == j ? 1.0 : 0.0) -
                                    hh * dR * J[static_cast<std::size_t>(i) * m + j];
                        if (!lu()) {
                            err = 1e10; // singular: shrink
                        } else {
                            for (int i = 0; i < m; ++i)
                                k1[i] = F0[i] + hh * dR * Tt[i];
                            solve(k1);
                            for (int i = 0; i < m; ++i)
                                ytmp[i] = y[i] + 0.5 * hh * k1[i];
                            eval_cont(t + 0.5 * hh, ytmp.data(), F1.data(), nullptr, false);
                            for (int i = 0; i < m; ++i)
                                k2[i] = F1[i] - k1[i];
                            solve(k2);
                            for (int i = 0; i < m; ++i) {
                                k2[i] += k1[i];
                                y1[i] = y[i] + hh * k2[i];
                            }
                            Av[4] = eval_cont(s1, y1.data(), F2.data(),
                                              need_dyn_nodes ? dnv[4].data() : nullptr, true);
                            for (int i = 0; i < m; ++i)
                                k3[i] = F2[i] - e32 * (k2[i] - F1[i]) - 2.0 * (k1[i] - F0[i]) +
                                        hh * dR * Tt[i];
                            solve(k3);
                            for (int i = 0; i < m; ++i) {
                                const double e = hh / 6.0 * (k1[i] - 2.0 * k2[i] + k3[i]);
                                const double sc =
                                    ATOL_Y + RTOL_Y * std::max(std::fabs(y[i]), std::fabs(y1[i]));
                                err = std::max(err, std::fabs(e) / sc);
                            }
                            for (int q = 1; q <= 3; ++q) {
                                dense_y(NODE[q], ytmp.data());
                                Av[q] = eval_cont(t + NODE[q] * hh, ytmp.data(), nullptr,
                                                  need_dyn_nodes ? dnv[q].data() : nullptr, true);
                            }
                        }
                    } else {
                        for (int q = 1; q <= 3; ++q)
                            Av[q] = eval_cont(t + NODE[q] * hh, nullptr, nullptr,
                                              need_dyn_nodes ? dnv[q].data() : nullptr, true);
                        Av[4] = eval_cont(s1, nullptr, nullptr,
                                          need_dyn_nodes ? dnv[4].data() : nullptr, true);
                    }
                    if (err < 1e10) {
                        // The 5-point Lobatto rule (the quartic's own integral, exact to
                        // degree 7) against Simpson on its nodes 0, ½, 1: the difference
                        // is Simpson's error, and a sixteenth of it the error of
                        // Simpson on the halves, the level the quartic's partial
                        // integrals, which place the firings, are held to.
                        const double s_lob =
                            hh * ((Av[0] + Av[4]) / 20.0 + (Av[1] + Av[3]) * 49.0 / 180.0 +
                                  Av[2] * 16.0 / 45.0);
                        const double s_simp = hh / 6.0 * (Av[0] + 4.0 * Av[2] + Av[4]);
                        err = std::max(err, std::fabs(s_lob - s_simp) / 16.0 /
                                                (ATOL_H + RTOL_H * std::fabs(s_lob)));
                    }
                    if (!(err <= 1e10))
                        err = 1e10; // non-finite (an overflowing stage): shrink
                    // Local orders: 3 for the Rosenbrock y error, 5 for the quadrature's.
                    const double fac =
                        err > 0.0
                            ? std::clamp(0.9 * (m > 0 ? 1.0 / std::cbrt(err) : std::pow(err, -0.2)),
                                         0.2, 5.0)
                            : 5.0;
                    // A step at the floor that still fails is a jump in a rate or a
                    // rate rule's right-hand side (`x' = piecewise(-1, x > 0, 0)` at
                    // x = 0): no step resolves it, and one of hmin, a few ulps of t,
                    // crosses it with an error of that order. Accepted, a bounded
                    // number of times in a row; past that the right-hand side is
                    // singular, not discontinuous, and the run is refused.
                    // A step that leaves y exactly where it was while the rate rules
                    // say it moves has a stage on the far side of a jump in their
                    // right-hand side: `x' = piecewise(-1, x > 0, 0)` with x = 1e-9
                    // and the midpoint at x < 0, where the slope is 0. Its error
                    // estimate can still pass, at a step that then never moves x, so
                    // the run crawled forward a few ns a panel for ever. Shrink it
                    // until a stage stays on this side. At the floor no step can (x
                    // = 2e-14 at t = 3, where the floor is 4e-14): take that one by
                    // Euler, which crosses with an error of the floor times |f|.
                    if (m > 0 && err <= 1.0) {
                        // "Should have moved": the first stage alone, which carries
                        // the step's own damping of a stiff rule, moves y by several
                        // ulps. Near any steady state, stiff or not, hh·k1 is under
                        // an ulp of y and y not moving is right; at a jump the first
                        // stage is the slope on this side and the second cancels it.
                        // Per component: a clamp beside a rule that keeps moving
                        // (`z' = 1`) is stuck all the same.
                        bool stuck = false;
                        for (int i = 0; i < m; ++i) {
                            const double a = std::fabs(y[i]);
                            const double ulp =
                                std::nextafter(a, std::numeric_limits<double>::infinity()) - a;
                            stuck = stuck || (y1[i] == y[i] && std::fabs(hh * k1[i]) > 4.0 * ulp);
                        }
                        if (stuck && hh > hmin) {
                            h = std::max(0.25 * hh, hmin);
                            continue;
                        }
                        if (stuck) {
                            for (int i = 0; i < m; ++i) {
                                k1[i] = k2[i] = F0[i]; // dense y: the straight line
                                y1[i] = y[i] + hh * F0[i];
                            }
                            Av[4] = eval_cont(s1, y1.data(), F2.data(),
                                              need_dyn_nodes ? dnv[4].data() : nullptr, true);
                            for (int q = 1; q <= 3; ++q) {
                                dense_y(NODE[q], ytmp.data());
                                Av[q] = eval_cont(t + NODE[q] * hh, ytmp.data(), nullptr,
                                                  need_dyn_nodes ? dnv[q].data() : nullptr, true);
                            }
                        }
                    }
                    const bool at_floor = hh <= hmin && err < 1e10;
                    if (err <= 1.0 || (at_floor && floor_steps < MAX_FLOOR_STEPS)) {
                        floor_steps = err <= 1.0 ? 0 : floor_steps + 1;
                        h_next = std::min(hmax, to_stop ? std::max(h, hh * fac) : hh * fac);
                        break;
                    }
                    if (hh <= hmin) {
                        char buf[96];
                        std::snprintf(buf, sizeof buf, "t = %.17g: %d steps of %.3g in a row",
                                      origin + t, MAX_FLOOR_STEPS, hmin);
                        throw std::runtime_error(
                            std::string(use_psa ? "PSA" : "SSA") +
                            ": the continuous part of the model (time-dependent rates or rate "
                            "rules) cannot be integrated past " +
                            buf +
                            " failed the error test. A rate or a rate rule is singular there.");
                    }
                    h = std::max(hh * fac, hmin);
                }
                // A run that makes no headway: panels at the floor (two hmin, a
                // hundred-odd ulps of t), a million in a row. A rate
                // or rate rule that is singular there does that; refuse it rather
                // than spin until a timeout, or for ever without one. (A fast
                // forcing over a long horizon takes short panels, not these.)
                if (hh <= 2.0 * hmin && hh < t_stop - t) {
                    if (++tiny_panels > MAX_TINY_PANELS) {
                        char buf[160];
                        std::snprintf(buf, sizeof buf,
                                      "%ld panels in a row shorter than %.3g at t = %.17g",
                                      MAX_TINY_PANELS, 2.0 * hmin, origin + t);
                        throw std::runtime_error(
                            std::string(use_psa ? "PSA" : "SSA") +
                            ": the continuous part of the model makes no headway: " + buf +
                            ". A rate or a rate rule is singular there.");
                    }
                } else {
                    tiny_panels = 0;
                }
                s1p = (hh == t_stop - t) ? t_stop : t + hh;
                h_next_p = h_next;
                tp = t;
                th0 = 0.0;
                bank_th = 0.0;
                coeffs(Av, Ac);
            }
            carry = false;
            const double s1 = s1p;

            // Where in the panel does something discrete happen first?
            const double A_s = sel_total();
            if (!std::isfinite(A_s))
                refuse_nonfinite_propensity(-1, A_s, t);
            // Issue #1059: a panel a firing restarted starts at the firing's time
            // rounded onto the run's clock, whose doubles near t are `spacing`
            // apart, and the next waiting time is counted from there. Restarts
            // at a steady rate a are short by a fraction sinh(p/2)/(p/2) - 1 ~
            // p^2/24 of the time between them, p = a*spacing, and the run fires
            // that much too fast, with no error: a decay in one run from 0 that
            // turned busy at 1e12 (p = 6) kept 22831 of an exact 36788 (over 40
            // seeds), at a steady rate 3.45 times the rate. A firing that keeps
            // its panel goes on inside it exactly, so a is the rate of the
            // reactions that restart it: fast firings that keep it, between rare
            // restarts, leave each restart's rounding unbiased. The discrete
            // loops carry what rounds away (#1075); this one is refused past p =
            // 0.1, a bias of 4e-4. A leg with the busy stretch near its end
            // nearer 0 counts its clock from there. (An event's restart rounds
            // too, and loses part of a spacing each: issue #1436.)
            if (restarted_at_firing) {
                restarted_at_firing = false;
                // The next waiting time counts from the firing's exact time,
                // tp + th_cut·hh; the panel starts at it rounded onto the run's
                // clock. Counted from there, far from 0, each restart dropped
                // or added that rounding, and dropped it where it mattered: a
                // firing whose rounded time reaches the double where a trigger
                // on the clock turns over drains that event and restarts, so
                // the restarts that drain an event round up. 500 events a unit
                // at t = 1e12 came back 2.27% slow (z = -17.6), with no error
                // (issue #1436).
                Hz += (A_s + A0) * restart_lag;
                restart_lag = 0.0;
                constexpr double kMaxFiringsPerSpacing = 0.1;
                const double at = std::fabs(t);
                const double spacing =
                    std::nextafter(at, std::numeric_limits<double>::infinity()) - at;
                // The total rate first: it bounds the restarting one, and passes
                // wherever the doubles are fine.
                if ((A_s + A0) * spacing > kMaxFiringsPerSpacing) {
                    double a_next = 0.0;
                    for (int r : restart_rxns) {
                        const double a = is_dyn[r]
                                             ? std::fabs(model.compute_propensity(r, conc.data()))
                                             : propensities[r];
                        a_next += use_psa ? scaling_factors[r] * a : a;
                    }
                    if (a_next * spacing > kMaxFiringsPerSpacing) {
                        char buf[200];
                        std::snprintf(buf, sizeof buf,
                                      " at t = %.17g: a rate of %.3g restarting its panels is "
                                      "%.3g firings per spacing of the doubles there (%.3g)",
                                      origin + t, a_next, a_next * spacing, spacing);
                        throw std::runtime_error(
                            std::string(use_psa ? "PSA" : "SSA") +
                            ": the run fires faster than its clock can place the firings" + buf +
                            ". Each waiting time rounds onto them, and the run would fire too "
                            "fast with no error. Run it in legs (run_until): a "
                            "leg counts its clock from its end nearer 0, so one that starts "
                            "just before this stretch (at negative times, ends just after it) "
                            "places these firings exactly.");
                    }
                }
            }
            double th_fire = 2.0;
            const double L0 = L_at(th0);
            const double span = A_s * hh * (1.0 - th0) + (L_at(1.0) - L0);
            if (Hz + span >= E) {
                // The hazard reaches E inside the panel: solve the quintic by
                // Newton, kept inside a shrinking bracket (bisecting when a step
                // leaves it).
                auto G = [&](double th) {
                    return Hz + A_s * hh * (th - th0) + (L_at(th) - L0) - E;
                };
                auto q_at = [&](double th) {
                    double acc = 0.0;
                    for (int k = 4; k >= 0; --k)
                        acc = acc * th + Ac[k];
                    return acc;
                };
                double lo = th0, hi = 1.0;
                double th = th0 + (1.0 - th0) * (E - Hz) / span;
                if (!(th > lo && th < hi))
                    th = 0.5 * (lo + hi);
                th_fire = hi;
                for (int it = 0; it < 100; ++it) {
                    const double g = G(th);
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
                    const double dg = hh * (A_s + q_at(th));
                    // The next Newton step is below θ's resolution here. The test
                    // on |g| above cannot see this: G's terms run to thousands
                    // (A_s·hh), so its rounding floor sits far above 1e-15, and a
                    // step that rounds onto the bracket's end would otherwise
                    // fall through to bisecting a bracket the root already sits
                    // at one end of.
                    if (dg > 0.0 && std::fabs(g) <= 1e-14 * dg) {
                        th_fire = th;
                        break;
                    }
                    double nt = dg > 0.0 ? th - g / dg : 0.5 * (lo + hi);
                    if (!(nt > lo && nt < hi))
                        nt = 0.5 * (lo + hi);
                    th = nt;
                }
            }
            double th_ev = 2.0;
            double th_ev_state = -1.0; // the state's θ at th_ev, when not th_ev itself
            if (n_events > 0) {
                // Each trigger at the remaining quarter points of the panel, on the
                // dense y: the first interval in which any trigger leaves its
                // recorded truth is bisected (a rise fires, a fall re-arms).
                // Looking only at the panel's end missed a trigger true inside
                // it, and a panel can end on both edges of a time window.
                auto trigger_at = [&](double th, int ei) {
                    if (m > 0) {
                        dense_y(th, ytmp.data());
                        load_y(ytmp.data());
                    }
                    sync_triggers(th >= 1.0 ? s1 : tp + th * hh);
                    return eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5;
                };
                probe_prev.assign(trigger_was_true.begin(), trigger_was_true.end());
                probe_cur.assign(static_cast<std::size_t>(n_events), 0);
                double th_prev = th0;
                for (int q = 1; q <= 4 && th_ev > 1.0; ++q) {
                    const double thq = q == 4 ? 1.0 : th0 + (1.0 - th0) * 0.25 * q;
                    if (m > 0) {
                        dense_y(thq, ytmp.data());
                        load_y(ytmp.data());
                    }
                    sync_triggers(q == 4 ? s1 : tp + thq * hh);
                    for (int ei : watched)
                        probe_cur[ei] = eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5;
                    for (int ei : watched) {
                        if (probe_cur[ei] == probe_prev[ei])
                            continue;
                        const bool at_lo = probe_prev[ei] != 0;
                        double lo = th_prev, hi = thq;
                        for (int it = 0; it < 200; ++it) {
                            const double mid = 0.5 * (lo + hi);
                            const double tmid = tp + mid * hh;
                            if (mid <= lo || mid >= hi || hh * (hi - lo) <= bisect_tol(tmid))
                                break;
                            if (trigger_at(mid, ei) != at_lo)
                                hi = mid;
                            else
                                lo = mid;
                        }
                        th_ev = std::min(th_ev, hi);
                    }
                    th_prev = thq;
                }
                // The last row in the panel, where the state read a bisection
                // tolerance ahead of it (row_before_event) is past the panel's
                // end, which the look at the end above does not reach: a
                // trigger that rises there is a change at the row, taken with
                // the state ahead, as the ODE run fires it at a row (#1133).
                // Read at the row only, q' = 0.1 left q(25) = 2.4999999999999933
                // when the panel ended on the row or just past it, and the row
                // held the state before `at (q >= 2.5)` (issue #1658).
                if (m > 0) {
                    int last = -1;
                    for (int k = next_output; k < n_out && t_out[k] <= s1; ++k)
                        last = k;
                    const double tk = last >= 0 ? t_out[last] : 0.0;
                    const double thk = last >= 0 ? (tk - tp) / hh : 2.0;
                    if (last >= 0 && thk >= th0 && thk < th_ev && tk + bisect_tol(tk) > s1) {
                        const double th_a = thk + bisect_tol(tk) / hh;
                        dense_y(th_a, ytmp.data());
                        load_y(ytmp.data());
                        sync_state(tk);
                        for (int ei : watched)
                            if ((eval_ref.evaluate(events[ei].trigger_expr_idx) > 0.5) !=
                                (trigger_was_true[ei] != 0)) {
                                th_ev = thk;
                                th_ev_state = th_a;
                                break;
                            }
                    }
                }
            }
            const bool event_first = th_ev <= 1.0 && th_ev <= th_fire;
            const bool fire_first = !event_first && th_fire <= 1.0;
            const double th_cut = event_first ? th_ev : (fire_first ? th_fire : 1.0);
            const double s_cut = th_cut >= 1.0 ? s1 : tp + th_cut * hh;

            // Rows strictly before the change (a row within bisection precision
            // of an event records the post-event state, as the old loop did,
            // unless no trigger has changed at the row yet).
            while (next_output < n_out) {
                const double tk = t_out[next_output];
                const bool before =
                    event_first
                        ? tk < s_cut - sample_event_tol(s_cut) ||
                              (tk < s_cut && row_before_event((tk - tp) / hh, tk, th_cut))
                        : (fire_first ? tk < s_cut
                                      // A row at a delayed execution's
                                      // time reads its effect.
                                      : (stop_at_pending && s1 == t_stop ? tk < s1 : tk <= s1));
                if (!before)
                    break;
                record_at(tk, (tk - tp) / hh);
            }
            if (stop_met) {
                // The run ends at the row the stop held at, inside the panel:
                // its state, which record_at loaded, is the one the model is
                // left at (issue #2018). The diagnostics' integrals run to it.
                bank_dyn((t_out[n_out - 1] - tp) / hh);
                if (m > 0)
                    y = ytmp;
                break;
            }
            // The hazard to where the loop goes on from. A firing goes on from
            // th_cut, in the panel's θ, where the solve above put the hazard at
            // E: the static part is counted in θ too, as the solve counts it;
            // by the clock (A_s·(s_cut - t)) it could be a spacing's worth off E
            // far from 0, and the excess carried below would be that. A move to
            // a new panel goes on from the clock's double, s_cut or s1, so the
            // hazard runs to that double, not to th_cut, which the double is
            // only th_cut rounded, up to half a spacing of the doubles away. A
            // bisected event sits where the clock its trigger reads turns over,
            // about half a spacing below the double s_cut rounds to, and each
            // event's restart lost that stretch of the dynamic hazard (issue
            // #1436). Near 0 all of these agree to rounding.
            const double s_end = event_first ? s_cut : s1;
            const double th_s = fire_first ? th_cut : std::max(th0, (s_end - tp) / hh);
            bank_dyn(th_s);
            Hz += (fire_first ? A_s * hh * (th_cut - th0) : A_s * (s_end - t)) + (L_at(th_s) - L0);

            if (!event_first && !fire_first) {
                // Nothing discrete in the panel: move to its end.
                t = s1;
                y = y1;
                A0 = Av[4];
                F0 = F2;
                if (need_dyn_nodes)
                    dnv[0] = dnv[4];
                if (m > 0)
                    load_y(y.data());
                jac_ok = false;
                h = h_next_p;
                psa_now = t;
                model.set_current_time(origin + t);
                if (s1 == t_stop && t_stop < times.t_end)
                    fresh = true; // a breakpoint: a rate may jump here
                if (stop_at_pending && s1 == t_stop) {
                    // The delayed execution's time: its batch.
                    fresh = true;
                    sync_state(t);
                    obs_current = true;
                    if (fire_rising_edges(t)) {
                        recompute_all_propensities();
                        for (int i = 0; i < m; ++i) // an event may assign a rate-rule target
                            y[i] = conc[rate_rule_odes[i].target0];
                    }
                }
                continue;
            }

            // Move to the change.
            if (m > 0) {
                dense_y(event_first && th_ev_state >= 0.0 ? th_ev_state : th_cut, ytmp.data());
                y = ytmp;
                load_y(y.data());
            }
            t = s_cut;
            psa_now = t;
            model.set_current_time(origin + t);
            sync_state(t);
            h = std::max(h_next_p, 64.0 * hmin);
            fresh = true;

            if (event_first) {
                obs_current = true; // sync_state above
                if (fire_rising_edges(t)) {
                    recompute_all_propensities();
                    for (int i = 0; i < m; ++i) // an event may assign a rate-rule target
                        y[i] = conc[rate_rule_odes[i].target0];
                }
                continue;
            }

            // A firing at t: which reaction, from the propensities at t. The
            // hazard past E goes on to the next waiting time, which counts from
            // where the hazard reached E: after an event whose restart counted
            // it to the double the event's time rounds to (th_s, above), it
            // could be past E already, and the next panel fired at its start,
            // where zeroing it dropped that stretch (issue #1436). Elsewhere it
            // is E to the precision the firing is solved to.
            Hz = std::max(0.0, Hz - E);
            E = draw_exp();
            double a_dyn = 0.0;
            for (int k = 0; k < nd; ++k) {
                const int r = dyn[k];
                const double v = model.compute_propensity(r, conc.data());
                if (!std::isfinite(v))
                    refuse_nonfinite_propensity(r, v, t);
                rxn_dir[r] = v < 0.0 ? -1 : 1;
                dnow[k] = (v < 0.0 ? -v : v) * (use_psa ? scaling_factors[r] : 1.0);
                a_dyn += dnow[k];
            }
            const double A_now = sel_total();
            const double a_all = A_now + a_dyn;
            if (!(a_all > 0.0))
                continue; // the rates vanished at the crossing: nothing can fire
            const double u = next_u01() * a_all;
            int selected = -1;
            if (u < A_now) {
                selected = sel_find(u);
            } else {
                double cum = A_now;
                for (int k = 0; k < nd; ++k) {
                    if (dnow[k] <= 0.0)
                        continue;
                    selected = dyn[k];
                    cum += dnow[k];
                    if (cum > u)
                        break;
                }
            }
            if (selected < 0)
                continue;
            apply_firing(selected);
            ++total_steps;
            obs_current = false;
            species_current = false;
            // Issue #2352: the firing the cap ends the run at takes the full
            // refresh and the event drain below, whatever its panel.
            // The firing a stop_if ends it at does too, once the condition has
            // been asked where the run without one would have asked nothing.
            const bool capped = total_steps >= step_cap;
            bool ending = capped;
            // Whether this firing has a row of its own (output_step_interval),
            // written below once the firing is complete, unless the run ends
            // at it.
            const bool row_due = total_steps >= next_mark && !capped;
            if (!capped && n_events == 0 && th_cut < 1.0 && fire_keeps_panel[selected]) {
                // Nothing a dynamic propensity reads moved, and no trigger is
                // watching: stay in this panel. The static propensities the
                // firing moved are all that need refreshing; when none of them
                // reads a function, the observables and functions wait for the
                // next sync.
                if (lean_ok[selected]) {
                    refresh_jit_propensities();
                    for (int r : dep_graph.affected_reactions(selected))
                        set_propensity(r);
                } else {
                    refresh_after_firing(selected, false);
                }
                if (stop_if_expr < 0 || !stop_if_holds(t)) {
                    if (row_due)
                        next_mark = step_row_here();
                    carry = true;
                    fresh = false;
                    th0 = th_cut;
                    synced = false;
                    continue;
                }
                stop_if_met = true;
                ending = true;
            }
            refresh_after_firing(selected, true);
            // The full refresh updated them.
            obs_current = dep_graph.has_functional_rates || dep_graph.reads_functions;
            const bool drained = n_events > 0 && fire_rising_edges(t);
            if (drained) {
                recompute_all_propensities();
                for (int i = 0; i < m; ++i)
                    y[i] = conc[rate_rule_odes[i].target0];
            }
            if (stop_if_expr >= 0 && !stop_if_met && stop_if_holds(t)) {
                stop_if_met = true;
                ending = true;
            }
            if (ending) {
                // The run ends at this firing (issue #2352): its row, at t
                // with the state as it stands, no dense step and no partial
                // integral (the integrals were banked up to the firing).
                cap_met = true;
                if (next_output < n_out) {
                    hh = 0.0;
                    bank_th = 0.0;
                    record_at(t, 0.0);
                    n_out = next_output;
                    cap_row = true;
                }
                break;
            }
            if (row_due)
                next_mark = step_row_here();
            // A delayed execution the drain has just queued inside this panel
            // ends it: the panel's end was fixed before the execution existed,
            // and kept, the loop stepped past it and the execution ran at the
            // next drain, up to a panel late (issue #526). Queuing changes no
            // state, so `drained` does not say so.
            if (!drained && th_cut < 1.0 && fire_keeps_panel[selected] &&
                !(earliest_pending() < s1p)) {
                // Nothing a_d reads moved: stay in this panel.
                carry = true;
                fresh = false;
                th0 = th_cut;
                synced = false;
                continue;
            }
            // Every dynamic propensity is Functional or reads a rate-rule target,
            // and a rate rule is itself a Functional reaction, so the refresh
            // above (and any event drain) left the observables and functions at
            // this state: the next panel's start needs no second evaluation.
            synced = dep_graph.has_functional_rates || dep_graph.reads_functions;
            restarted_at_firing = true;
            restart_lag = (s_cut - tp) - th_cut * hh;
        }
        // Rows at t_end not yet written (a row at exactly t_end whose panel
        // ended in an event).
        hh = 0.0; // the state is at t: no dense step, no partial integral
        bank_th = 0.0;
        while (next_output < n_out)
            record_at(t_out[next_output], 0.0);
        if (m > 0)
            load_y(y.data());
        // A grid that ends before t_end leaves the last look a panel's: the
        // model is left with every observable and function at the run's end.
        if (partly_read && !stop_met && !cap_met && !stop_if_met)
            sync_state(t);
    } else
        // The discrete loop: no rate reads time and there is no rate rule, so every
        // propensity is constant between firings and the draw is exact as it stands.
        while (next_output < n_out) {
            if (budget.active() && ++steps_since_timeout_check >= TIMEOUT_CHECK_STRIDE) {
                budget.check();
                steps_since_timeout_check = 0;
            }
            // Due once the exact time, t - t_carry, has reached the breakpoint: a
            // firing that rounds onto it from before it leaves the old rate in
            // force (issue #1059).
            if (pc_due(t) && t - pc_next() >= t_carry)
                pc_refresh_at(t);

            // 1. Total propensity: the sum tree's root, O(1), or an O(N) flat sum.
            double a0 = sel_total();
            if (!std::isfinite(a0)) // issue #809; each propensity was finite when it was set
                refuse_nonfinite_propensity(-1, a0, t);

            // 2. If total propensity is zero, the reaction system is stuck —
            //    but a time-only event trigger could still fire. Probe within
            //    (t, t_end]; if a crossing exists, advance to it and fire.
            //    Otherwise, fast-forward all remaining samples at the current
            //    state.
            if (a0 <= 0.0) {
                // A piecewise-constant rate may turn on at the next breakpoint:
                // look no further than that.
                const double t_lim = pc_refresh ? std::min(times.t_end, pc_next()) : times.t_end;
                if (n_events > 0) {
                    // Only the time: the batch is taken from every trigger below.
                    const double t_event_idle = probe_events_in_window(t, t_lim);
                    if (std::isfinite(t_event_idle) && t_event_idle <= t_lim) {
                        // Record any samples strictly before t_event_idle, a
                        // row within the tolerance below it as step 5 below
                        // decides.
                        while (
                            next_output < n_out && t_event_idle > t_out[next_output] &&
                            (t_out[next_output] < t_event_idle - sample_event_tol(t_event_idle) ||
                             row_before_time_change(t_out[next_output]))) {
                            const double *cc = conc.data();
                            model.update_observables(cc);
                            for (int j = 0; j < n_obs; ++j) {
                                obs_buf[j] = model.observables()[j].total;
                            }
                            result.record(next_output, t_out[next_output], cc, obs_buf.data());
                            if (rec_stats)
                                rs_record(next_output, t_out[next_output]);
                            if (n_func > 0) {
                                model.evaluate_functions(origin + t_out[next_output]);
                                auto fvals = model.function_values();
                                result.record_expressions(next_output, fvals.data());
                                pc_guard(t_out[next_output]);
                            }
                            if (live_tags)
                                relive_row(next_output, t_out[next_output], conc.data());
                            ++next_output;
                            ask_stop();
                        }
                        if (next_output >= n_out)
                            break;
                        t = t_event_idle;
                        t_carry = 0.0;
                        psa_advance(t, a0); // GH #15 — keep the PSA dwell clock on t
                        sync_state(t);
                        const bool fired = fire_rising_edges(t);
                        if (fired) {
                            recompute_all_propensities();
                        }
                        model.set_current_time(origin + t);
                        continue;
                    }
                }
                if (t_lim < times.t_end) {
                    // Nothing fires before the breakpoint: rows up to it hold this
                    // state, and the rates are re-read there (at the loop's top).
                    while (next_output < n_out && t_out[next_output] <= t_lim) {
                        model.update_observables(conc.data());
                        for (int j = 0; j < n_obs; ++j)
                            obs_buf[j] = model.observables()[j].total;
                        result.record(next_output, t_out[next_output], conc.data(), obs_buf.data());
                        if (rec_stats)
                            rs_record(next_output, t_out[next_output]);
                        model.evaluate_functions(origin + t_out[next_output]);
                        auto fvals = model.function_values();
                        result.record_expressions(next_output, fvals.data());
                        pc_guard(t_out[next_output]);
                        if (live_tags)
                            relive_row(next_output, t_out[next_output], conc.data());
                        ++next_output;
                        ask_stop();
                    }
                    if (next_output >= n_out)
                        break;
                    t = t_lim;
                    t_carry = 0.0;
                    psa_advance(t, a0);
                    model.set_current_time(origin + t);
                    continue;
                }
                // Truly stuck — fast-forward.
                model.update_observables(conc.data());
                for (int j = 0; j < n_obs; ++j) {
                    obs_buf[j] = model.observables()[j].total;
                }
                while (next_output < n_out) {
                    result.record(next_output, t_out[next_output], conc.data(), obs_buf.data());
                    if (rec_stats)
                        rs_record(next_output, t_out[next_output]);
                    // Issue #569 — same pairing as every other recording site above.
                    // Evaluated per sample rather than once before the loop, because
                    // arriving here does NOT mean the functions are constant: the
                    // fast-forward is entered on a0 == 0 with no live reaction left,
                    // which says nothing about a function that reads time() — an
                    // output-only function, or one whose reaction is exhausted. Its
                    // recorded column must keep tracking t across the frozen tail; a
                    // single pre-loop evaluation would flatline it at one value.
                    if (n_func > 0) {
                        model.evaluate_functions(origin + t_out[next_output]);
                        auto fvals = model.function_values();
                        result.record_expressions(next_output, fvals.data());
                        pc_guard(t_out[next_output]);
                    }
                    if (live_tags)
                        relive_row(next_output, t_out[next_output], conc.data());
                    ++next_output;
                    ask_stop();
                }
                break;
            }

            // 3. Sample time to next reaction: tau = -ln(r1) / a0
            double r1 = next_u01();
            while (r1 == 0.0)
                r1 = next_u01(); // avoid log(0)
            double tau = -std::log(r1) / a0;
            const double tau_carried = tau - t_carry;
            double t_proposed = t + tau_carried;
            const double carry_next =
                std::isfinite(t_proposed) ? (t_proposed - t) - tau_carried : 0.0;
            // A breakpoint first: a piecewise-constant rate jumps there, so stop,
            // re-read the rates and redraw (exact by memorylessness). Weighed at
            // the firing's exact time, t_proposed - carry_next, as a sample is.
            const bool pc_cap = pc_refresh && t_proposed - pc_next() > carry_next;
            if (pc_cap)
                t_proposed = pc_next();
            // What t_proposed is short of the exact time it stands for: the carry
            // of a firing, none for a breakpoint.
            const double proposed_carry = pc_cap ? 0.0 : carry_next;

            // 4. Detect event-trigger crossings within (t, t_proposed].
            //    State is piecewise-constant during τ, so a time-dependent trigger
            //    is a 1-D function of t and is well-resolved by bisection.
            //    State-dependent triggers (no time component) cannot flip during
            //    τ — those are handled post-fire below.
            // Only the time: the batch is taken from every trigger below.
            const double t_event = next_event_in(t, t_proposed);

            // At the breakpoint itself an event still fires: the stop there is
            // not a firing, and the event's rows then read its effect, as
            // without the stop. A firing that rounds onto the event's time from
            // past it comes after the event (issue #1059).
            const bool event_wins =
                std::isfinite(t_event) &&
                (t_proposed - t_event > proposed_carry || (pc_cap && t_event <= t_proposed));
            double t_advance = event_wins ? t_event : t_proposed;
            const double advance_carry = event_wins ? 0.0 : proposed_carry;

            // 5. Record output points strictly before t_advance. When an event
            //    lands at (or within bisection precision of) a sample time,
            //    defer that sample so it records post-event state on the next
            //    iteration — matches ODE rootfind semantics. The tolerance is
            //    several orders wider than bisect_tol so a legitimate sample
            //    strictly before t_event is still recorded pre-event. A sample
            //    within it at which no trigger has changed yet is before the
            //    event all the same (row_before_time_change).
            while (next_output < n_out && t_advance - t_out[next_output] >= advance_carry) {
                const double ts = t_out[next_output];
                if (event_wins && ts >= t_event - sample_event_tol(t_event) &&
                    !(ts < t_event && row_before_time_change(ts)))
                    break;
                const double *cc = conc.data();
                model.update_observables(cc);
                for (int j = 0; j < n_obs; ++j) {
                    obs_buf[j] = model.observables()[j].total;
                }
                result.record(next_output, t_out[next_output], cc, obs_buf.data());
                if (rec_stats)
                    rs_record(next_output, t_out[next_output]);
                if (n_func > 0) {
                    model.evaluate_functions(origin + t_out[next_output]);
                    auto fvals = model.function_values();
                    result.record_expressions(next_output, fvals.data());
                    pc_guard(t_out[next_output]);
                }
                if (live_tags)
                    relive_row(next_output, t_out[next_output], conc.data());
                ++next_output;
                ask_stop();
            }

            if (next_output >= n_out)
                break;

            if (pc_cap && !event_wins) {
                // The breakpoint came first: nothing fired. The rates are re-read
                // at the loop's top.
                t = t_proposed;
                t_carry = 0.0;
                psa_advance(t, a0);
                model.set_current_time(origin + t);
                continue;
            }

            if (event_wins) {
                // Advance time to t_event, fire the batch, redraw τ. The
                // candidate reaction is NOT fired — its tentative τ assumed the
                // pre-event state and is discarded on the redraw.
                t = t_event;
                t_carry = 0.0;
                psa_advance(t, a0); // GH #15 — keep the PSA dwell clock on t
                sync_state(t);
                const bool fired = fire_rising_edges(t);
                if (fired) {
                    recompute_all_propensities();
                }
                model.set_current_time(origin + t);
                continue;
            }

            // 6. Select reaction: O(log N) sum-tree descent, or O(N) flat scan.
            double r2 = next_u01() * a0;
            int selected = sel_find(r2);
            if (selected < 0)
                selected = 0;
            if (selected >= nr)
                selected = nr - 1;

            apply_firing(selected);

            // 8. Advance time unconditionally so time() stays current
            t = t_proposed;
            t_carry = carry_next;
            psa_advance(t, a0); // GH #15 — keep the PSA dwell clock on t
            model.set_current_time(origin + t);
            ++total_steps;

            refresh_after_firing(selected, false);

            // 10. State-dependent triggers can flip false→true after this fire.
            //     (Time-only triggers were already detected by bisection above.)
            //     Sweep all events; fire rising edges through process_firing_batch.
            //     The clock was quiet if the probe found nothing and no stop
            //     callback, asked at a row since, has moved a threshold.
            const bool clock_quiet = !std::isfinite(t_event) && !triggers_moved;
            triggers_moved = false;
            if (n_events > 0 && sweep_after_firing(t, clock_quiet))
                recompute_all_propensities();
            if (stop_if_expr >= 0 && stop_if_holds(t)) // issue #2352
                stop_if_met = true;
            if (stop_if_met || total_steps >= next_mark) { // issue #2352
                if (stop_if_met || total_steps >= step_cap) {
                    end_at_cap();
                    break;
                }
                next_mark = step_row();
            }
        }

    // A stop ends the result at its row (issue #2018).
    // So does the cap on the firings, at the row of its last (issue #2352).
    // And a stop_if that held before the first firing, at the first row.
    if ((stop_met || cap_row || stop_if_met) && n_out < result.n_times())
        result.truncate(n_out);

    // ─── Write final state back to model ─────────────────────────────────────
    //
    // The discrete loop ends at the last firing it took, somewhere before t_end;
    // nothing fires in (t, t_end], so every count is already its t_end value. The
    // continuous loop runs to t_end itself, rate-rule targets and the events
    // they trigger included (issues #718, #751).
    //
    // A stop ends the run at its row, whose state the counts hold: no firing
    // was taken past it (issue #2018).
    //
    // A cap on the firings ends the run at its last firing, whose time t holds
    // and whose state the counts hold (issue #2352).
    if (stop_met)
        t = t_out[n_out - 1];
    else if (!cap_met && !stop_if_met && t < times.t_end)
        t = times.t_end;
    // The time the last row reports, which the next run continues from: a
    // row's time on the run's clock is the time it reports less the origin,
    // which is exact (both are on the reported time's spacing), so adding the
    // origin back gives the reported time.
    const double t_last_abs = t == times.t_end ? times_in.t_end : origin + t;
    {
        auto &species = const_cast<std::vector<Species> &>(model.species());
        for (int i = 0; i < ns; ++i) {
            species[i].concentration = conc[i];
        }
        // What it holds is this run's storage: counts, read as such by the
        // next SSA run, which continues from them (issue #1463).
        model.set_ssa_counts_stored(true);
        // A state a run produced, as an ODE run's write-back marks its own
        // (GH #210, issue #1528): x(θ) with no dx/dθ known, so a forward-
        // sensitivity run from it is refused rather than seeded with the
        // fresh start's dx(0)/dθ = 0, and one in the initial conditions
        // (sensitivity_ic) is refused rather than seeded with e_k, the state
        // being no longer the baseline (issue #1749). A stochastic sample has
        // no pathwise dx/dθ to carry, so any seed an earlier run left goes.
        model.set_ic_state_dirty(true);
        model.set_advanced_since_baseline(true);
        model.clear_pending_sens_seed();
        // t_end itself: the next run continues from the time the last row
        // reports (issue #693).
        model.set_current_time(t_last_abs);
        // ...and the event state that goes with it (issue #693), with the
        // executions still waiting (issue #526).
        NetworkModel::EventCarry carry;
        carry.valid = true;
        carry.t = t_last_abs;
        carry.trigger.assign(trigger_was_true.begin(), trigger_was_true.end());
        for (auto &pe : pending)
            carry.pending.push_back(NetworkModel::CarriedEventExecution{
                pe.event_idx, origin + pe.apply_time, std::move(pe.frozen_values)});
        const bool continued = model.event_carry_for(times_in.t_start, n_events) != nullptr;
        model.publish_event_carry(std::move(carry), continued);
    }

    // Solver stats
    result.solver_stats().n_steps = total_steps;
    result.solver_stats().n_rhs_evals = total_steps;

    // GH #110 — boundary diagnostics. Resolve the first-offender indices to
    // human-readable labels here, out of the hot loop. The Python layer turns
    // nonzero counts into one filterable warning each.
    {
        auto &diag = result.ssa_diagnostics();
        diag.propensity_backend = prop_backend; // GH #190 — accurate backend reporting
        // Issue #2352. A firing that both reaches the cap and makes the
        // condition hold is the condition's: it says more of the state.
        if (stop_if_met)
            diag.ended_by = "stop_if";
        else if (cap_met)
            diag.ended_by = "max_sim_steps";
        diag.n_negative_crossings = neg_cross_count;
        if (first_neg_species >= 0) {
            const auto &names = model.species_names();
            if (first_neg_species < static_cast<int>(names.size()))
                diag.first_negative_species = names[first_neg_species];
        }
        diag.n_reverse_fires = reverse_fire_count;
        if (first_reverse_rxn >= 0)
            diag.first_reverse_reaction = reaction_label(model, reactions[first_reverse_rxn]);
        diag.n_rounded_populations = n_rounded; // issue #718
        if (first_rounded >= 0)                 // the one name, not a copy of every species' name
            diag.first_rounded_species = model.species()[first_rounded].name;
    }

    // GH #15 — PSA partial-scaling diagnostics. Close every reaction's dwell over
    // the final [psa_last_t[r], t] tail, then publish the run integrals. Left
    // untouched (defaults) on exact SSA so non-PSA results are unchanged.
    if (use_psa) {
        if (psa_totals)
            psa_advance(t, sel_total());
        psa_now = t;
        for (int r = 0; r < nr; ++r)
            psa_flush(r);
        if (psa_totals)
            psa_exact_int = psa_scaled_int + psa_saved_int;

        auto &diag = result.ssa_diagnostics();
        diag.psa_active = true;
        diag.psa_time = t - times.t_start;
        diag.psa_exact_event_integral = psa_exact_int;
        diag.psa_scaled_event_integral = psa_scaled_int;
        diag.psa_peak_population = psa_peak_pop;
        diag.psa_activation_crossed = (psa_peak_pop >= 2.0 * poplevel);
        diag.psa_reaction_index.resize(nr);
        diag.psa_mbar_integral.resize(nr);
        diag.psa_qexc_integral.resize(nr);
        for (int r = 0; r < nr; ++r) {
            diag.psa_reaction_index[r] = reactions[r].index;
            diag.psa_mbar_integral[r] = psa_mbar_int[r];
            diag.psa_qexc_integral[r] = psa_qexc_int[r];
        }
    }

    // The rows were recorded on the run's clock; they report the times asked
    // for, origin + elapsed exactly (issue #1059, elapsed_clock_origin).
    // The row a cap added is at its firing's time, not a time asked for
    // (issue #2352).
    if (origin != 0.0) {
        const std::vector<double> t_abs = times_in.output_times();
        const int n_asked = result.n_times() - (cap_row ? 1 : 0);
        for (int k = 0; k < static_cast<int>(t_abs.size()) && k < n_asked; ++k)
            result.set_time(k, t_abs[k]);
        if (cap_row)
            result.set_time(n_asked, origin + t);
    }
    // The rows written at firings go among the grid's, each before the grid
    // row it was written in the place of (issue #2352). They hold the times
    // they report already.
    result.ssa_diagnostics().n_output_step_rows = step_rows.n_times();
    result.merge_rows(std::move(step_rows), step_before);
    return result;
}

} // namespace bngsim
