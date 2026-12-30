// bngsim/src/nfsim_simulator.cpp — NFsim stochastic simulator wrapper
//
// Wraps the vendored NFsim library for in-process rule-based simulation.
// Provides both stateless run() and a stateful session API for multi-action
// workflows (e.g., equilibrate → setConcentration → simulate).

#include "bngsim/nfsim_simulator.hpp"
#include "bngsim/c_locale_numbers.hpp"
#include "bngsim/expression.hpp"
#include "bngsim/platform_compat.hpp" // POSIX getpid() shim for Windows (GH #150)
#include "bngsim/refusals.hpp"
#include "bngsim/result.hpp"
#include "bngsim/types.hpp"
#include "bngsim/wallclock.hpp"
#include "param_override_xml.hpp" // shared <Parameter> table + override baking
#include "seed_count_rounding.hpp"
#include "tfun_paths.hpp"

// NFsim headers (from vendored libnfsim)
#include "NFcore/NFcore.hh"
#include "NFcore/systemSnapshot.hh"
#include "NFfunction/NFfunction.hh"
#include "NFinput/NFinput.hh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <typeinfo>
#include <unordered_map>
#include <vector>

namespace bngsim {

// ─── Thread-safe RAII cout/cerr suppressor ───────────────────────────────────
//
// NFsim prints copiously to cout and cerr during initialization and simulation.
// This RAII guard redirects both streams to a null buffer and restores them
// on destruction, even if an exception is thrown.
//
// Thread-safety: A static mutex serializes all NFsim operations that use
// StreamSuppressor. This prevents concurrent NFsim instances from corrupting
// each other's stream redirection. The mutex is acquired on construction and
// released on destruction, so the entire suppressed scope is serialized.
// ODE/SSA paths (which don't use StreamSuppressor) remain fully parallel.
//
// Note: NFsim's cout/cerr usage is too pervasive (100+ print sites in vendored
// code) to replace with a logging callback. Serialization is the pragmatic fix.
//
static std::mutex s_nfsim_stream_mutex;

class StreamSuppressor {
  public:
    StreamSuppressor()
        : lock_(s_nfsim_stream_mutex), old_cout_(std::cout.rdbuf()), old_cerr_(std::cerr.rdbuf()) {
        std::cout.rdbuf(null_stream_.rdbuf());
        std::cerr.rdbuf(null_stream_.rdbuf());
    }
    ~StreamSuppressor() {
        std::cout.rdbuf(old_cout_);
        std::cerr.rdbuf(old_cerr_);
        // lock_ released here by unique_lock destructor
    }

    std::string captured_output() const { return null_stream_.str(); }

    // Non-copyable
    StreamSuppressor(const StreamSuppressor &) = delete;
    StreamSuppressor &operator=(const StreamSuppressor &) = delete;

  private:
    std::unique_lock<std::mutex> lock_;
    std::streambuf *old_cout_;
    std::streambuf *old_cerr_;
    std::ostringstream null_stream_;
};

static std::string trim_ascii(std::string s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    if (start == s.size())
        return "";
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

static std::string summarize_nfsim_log(const std::string &raw) {
    std::string trimmed = trim_ascii(raw);
    if (trimmed.empty())
        return "";

    constexpr size_t kMaxChars = 1200;
    if (trimmed.size() > kMaxChars) {
        trimmed = trimmed.substr(trimmed.size() - kMaxChars);
        trimmed = "[...]" + trimmed;
    }
    return trimmed;
}

// NFsim stops on what it cannot run by printing what it found and throwing a
// bare "quitting" (bngsim turns its exit(1) calls into throws), and the print
// went to the StreamSuppressor. Setup relays it (issue #63). A rate law found
// negative in a run, at a session edit, a restore or a set_param said
// "quitting" and nothing else (issue #2236), so `work` there relays the
// captured log the same way, after NFsim's own message. Only a plain
// std::runtime_error, which is what NFsim throws, is rethrown with it: a
// subclass (bngsim::TimeoutError and the other typed refusals) goes on as it
// is, since the Python layer tells them apart by type.
template <typename Work>
static void relay_nfsim_log_on_error(const StreamSuppressor &suppress, Work &&work) {
    try {
        work();
    } catch (const std::runtime_error &e) {
        if (typeid(e) != typeid(std::runtime_error))
            throw;
        const std::string details = summarize_nfsim_log(suppress.captured_output());
        if (details.empty())
            throw;
        throw std::runtime_error(std::string(e.what()) + " | NFsim log: " + details);
    }
}

// ─── Exact single-molecule BNGL species patterns ─────────────────────────────

enum class BondConstraint { Unbound, Bound, Any, Explicit };

struct ParsedComponentPattern {
    std::string name;
    std::optional<std::string> state;
    BondConstraint bond = BondConstraint::Unbound;
    int bond_id = -1;
};

struct ParsedMoleculePattern {
    std::string name;
    std::vector<ParsedComponentPattern> components;
};

struct ParsedSpeciesPattern {
    std::vector<ParsedMoleculePattern> molecules;
};

static std::vector<std::string> split_top_level(const std::string &s, char delimiter) {
    std::vector<std::string> out;
    std::string current;
    int depth = 0;
    for (char ch : s) {
        if (ch == '(') {
            ++depth;
        } else if (ch == ')') {
            --depth;
            if (depth < 0) {
                throw std::runtime_error("invalid BNGL pattern: unmatched ')'");
            }
        }

        if (ch == delimiter && depth == 0) {
            out.push_back(trim_ascii(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    if (depth != 0) {
        throw std::runtime_error("invalid BNGL pattern: unmatched '('");
    }
    out.push_back(trim_ascii(current));
    return out;
}

static std::string normalize_molecule_name(std::string name) {
    name = trim_ascii(name);
    if (!name.empty() && name[0] == '@') {
        size_t scope = name.find("::");
        if (scope != std::string::npos) {
            name = name.substr(scope + 2);
        } else {
            scope = name.rfind(':');
            if (scope != std::string::npos) {
                name = name.substr(scope + 1);
            }
        }
    }
    return name;
}

static ParsedComponentPattern parse_component_pattern(const std::string &raw_component) {
    std::string text = trim_ascii(raw_component);
    if (text.empty()) {
        throw std::runtime_error("invalid BNGL pattern: empty component");
    }

    ParsedComponentPattern component;
    size_t pos = 0;
    while (pos < text.size() && text[pos] != '~' && text[pos] != '!') {
        if (std::isspace(static_cast<unsigned char>(text[pos]))) {
            throw std::runtime_error("invalid BNGL pattern: whitespace inside component");
        }
        ++pos;
    }
    component.name = text.substr(0, pos);
    if (component.name.empty()) {
        throw std::runtime_error("invalid BNGL pattern: component without name");
    }

    while (pos < text.size()) {
        char marker = text[pos++];
        size_t start = pos;
        while (pos < text.size() && text[pos] != '~' && text[pos] != '!') {
            ++pos;
        }
        std::string value = text.substr(start, pos - start);
        if (value.empty()) {
            throw std::runtime_error("invalid BNGL pattern: empty component modifier");
        }

        if (marker == '~') {
            if (component.state.has_value()) {
                throw std::runtime_error("invalid BNGL pattern: duplicate state modifier");
            }
            component.state = value;
        } else if (marker == '!') {
            if (value == "+") {
                component.bond = BondConstraint::Bound;
            } else if (value == "?") {
                component.bond = BondConstraint::Any;
            } else {
                int bond_id = 0;
                for (char ch : value) {
                    if (!std::isdigit(static_cast<unsigned char>(ch))) {
                        throw std::runtime_error("invalid BNGL pattern: unsupported bond token '!" +
                                                 value + "'");
                    }
                    bond_id = bond_id * 10 + (ch - '0');
                }
                component.bond = BondConstraint::Explicit;
                component.bond_id = bond_id;
            }
        }
    }

    return component;
}

static ParsedMoleculePattern parse_molecule_pattern(const std::string &raw_molecule) {
    std::string text = trim_ascii(raw_molecule);
    if (text.empty()) {
        throw std::runtime_error("invalid BNGL pattern: empty molecule");
    }

    ParsedMoleculePattern molecule;
    size_t open = text.find('(');
    if (open == std::string::npos) {
        molecule.name = normalize_molecule_name(text);
        return molecule;
    }

    if (text.back() != ')') {
        throw std::runtime_error("invalid BNGL pattern: molecule component list must end with ')'");
    }
    if (text.find('(', open + 1) != std::string::npos) {
        throw std::runtime_error("invalid BNGL pattern: nested molecule component list");
    }

    molecule.name = normalize_molecule_name(text.substr(0, open));
    std::string inner = text.substr(open + 1, text.size() - open - 2);
    inner = trim_ascii(inner);
    if (!inner.empty()) {
        for (const std::string &part : split_top_level(inner, ',')) {
            molecule.components.push_back(parse_component_pattern(part));
        }
    }
    return molecule;
}

static ParsedSpeciesPattern parse_species_pattern(const std::string &pattern) {
    ParsedSpeciesPattern parsed;
    std::string text = trim_ascii(pattern);
    if (text.empty()) {
        throw std::runtime_error("invalid BNGL pattern: empty pattern");
    }
    for (const std::string &part : split_top_level(text, '.')) {
        parsed.molecules.push_back(parse_molecule_pattern(part));
    }
    return parsed;
}

static int find_component_index(::NFcore::MoleculeType *mt, const std::string &name) {
    for (int i = 0; i < mt->getNumOfComponents(); ++i) {
        if (mt->getComponentName(i) == name) {
            return i;
        }
    }
    return -1;
}

static int find_state_value(::NFcore::MoleculeType *mt, int component_index,
                            const std::string &state_name) {
    auto possible_states = mt->getPossibleCompStates();
    if (component_index < 0 || component_index >= static_cast<int>(possible_states.size())) {
        return -1;
    }
    const auto &states = possible_states[component_index];
    for (int i = 0; i < static_cast<int>(states.size()); ++i) {
        if (states[i] == state_name) {
            return i;
        }
    }
    return -1;
}

struct ResolvedComponentConstraint {
    bool has_state = false;
    int state = ::NFcore::Molecule::NOSTATE;
    BondConstraint bond = BondConstraint::Unbound;
};

// One equivalency-class group within a resolved pattern.
//
// NFsim's XML loader renames duplicate <ComponentType id="r"> entries on a
// MoleculeType to internal names "r1", "r2", ... and remembers them as a
// symmetric class. A user-facing pattern like "L(r~u,r~u)" carries the
// bare name "r" twice; binding each parsed entry to a specific physical
// site index would over-constrain matching (NFsim treats both physical
// orderings of a class as the same species). Instead we resolve a class
// to: (a) its physical indices and (b) a *sorted multiset* of constraints
// that must be realized somewhere across those indices.
struct ResolvedClassGroup {
    std::vector<int> indices; // ascending
    std::vector<ResolvedComponentConstraint> sorted_constraints;
    bool stateful = false;
};

struct ResolvedSingleMoleculePattern {
    ::NFcore::MoleculeType *mt = nullptr;
    std::vector<std::pair<int, ResolvedComponentConstraint>> nonclass; // (index, constraint)
    std::vector<ResolvedClassGroup> classes;
};

static int constraint_state_key(const ResolvedComponentConstraint &c) {
    return c.has_state ? c.state : -1;
}

static bool constraint_less(const ResolvedComponentConstraint &a,
                            const ResolvedComponentConstraint &b) {
    int ka = constraint_state_key(a);
    int kb = constraint_state_key(b);
    if (ka != kb)
        return ka < kb;
    return static_cast<int>(a.bond) < static_cast<int>(b.bond);
}

static ResolvedSingleMoleculePattern
resolve_exact_single_molecule_pattern(::NFcore::System *system, const std::string &pattern) {
    ParsedSpeciesPattern parsed = parse_species_pattern(pattern);
    if (parsed.molecules.size() != 1) {
        throw std::runtime_error(
            "NfsimSimulator species APIs currently support exact single-molecule patterns only: '" +
            pattern + "'");
    }

    const ParsedMoleculePattern &mol = parsed.molecules.front();
    if (mol.name.empty()) {
        throw std::runtime_error("invalid BNGL pattern: molecule without name");
    }

    ::NFcore::MoleculeType *mt = system->getMoleculeTypeByName(mol.name);
    if (!mt) {
        throw std::runtime_error("NfsimSimulator species API: unknown MoleculeType '" + mol.name +
                                 "'");
    }

    const int n_components = mt->getNumOfComponents();
    std::map<int, std::vector<int>> class_to_indices; // class id -> sorted indices
    for (int c = 0; c < n_components; ++c) {
        int cid = mt->getEquivalenceClassNumber(c);
        if (cid >= 0) {
            class_to_indices[cid].push_back(c);
        }
    }
    for (auto &kv : class_to_indices) {
        std::sort(kv.second.begin(), kv.second.end());
    }

    std::vector<bool> claimed(n_components, false);
    std::map<int, std::vector<ResolvedComponentConstraint>> class_constraints;
    std::vector<std::pair<int, ResolvedComponentConstraint>> nonclass_constraints;

    for (const ParsedComponentPattern &pc : mol.components) {
        if (pc.bond == BondConstraint::Explicit || pc.bond == BondConstraint::Bound ||
            pc.bond == BondConstraint::Any) {
            throw std::runtime_error(
                "NfsimSimulator species APIs currently support unbound single-molecule species "
                "patterns only: '" +
                pattern + "'");
        }

        ResolvedComponentConstraint con;
        con.bond = pc.bond;

        // Try direct lookup first. This handles non-class names (unique components)
        // and also lets users disambiguate symmetric sites explicitly via NFsim's
        // internal "r1"/"r2" suffixed names if they want to.
        int direct_index = find_component_index(mt, pc.name);
        if (direct_index >= 0) {
            if (claimed[direct_index]) {
                throw std::runtime_error("invalid BNGL pattern: duplicate component '" + pc.name +
                                         "'");
            }
            if (pc.state.has_value()) {
                int state_value = find_state_value(mt, direct_index, *pc.state);
                if (state_value < 0) {
                    throw std::runtime_error("NfsimSimulator species API: unknown state '" +
                                             *pc.state + "' for component '" + pc.name +
                                             "' on MoleculeType '" + mol.name + "'");
                }
                con.has_state = true;
                con.state = state_value;
            }
            claimed[direct_index] = true;
            int cid = mt->getEquivalenceClassNumber(direct_index);
            if (cid >= 0) {
                class_constraints[cid].push_back(con);
            } else {
                nonclass_constraints.emplace_back(direct_index, con);
            }
            continue;
        }

        // Direct lookup failed. Maybe `pc.name` is the bare class-original
        // name (e.g., "r") whose physical sites were renamed to "r1","r2"
        // by NFsim's loader. Take the next free slot from the class.
        if (mt->isEquivalentComponent(pc.name)) {
            int cid = mt->getEquivalencyClassNumber(pc.name);
            auto it = class_to_indices.find(cid);
            if (it == class_to_indices.end() || it->second.empty()) {
                throw std::runtime_error("NfsimSimulator species API: unknown component '" +
                                         pc.name + "' on MoleculeType '" + mol.name + "'");
            }
            int slot_idx = -1;
            for (int idx : it->second) {
                if (!claimed[idx]) {
                    slot_idx = idx;
                    break;
                }
            }
            if (slot_idx < 0) {
                throw std::runtime_error("invalid BNGL pattern: duplicate component '" + pc.name +
                                         "'");
            }
            if (pc.state.has_value()) {
                int state_value = find_state_value(mt, slot_idx, *pc.state);
                if (state_value < 0) {
                    throw std::runtime_error("NfsimSimulator species API: unknown state '" +
                                             *pc.state + "' for component '" + pc.name +
                                             "' on MoleculeType '" + mol.name + "'");
                }
                con.has_state = true;
                con.state = state_value;
            }
            claimed[slot_idx] = true;
            class_constraints[cid].push_back(con);
            continue;
        }

        throw std::runtime_error("NfsimSimulator species API: unknown component '" + pc.name +
                                 "' on MoleculeType '" + mol.name + "'");
    }

    for (int c = 0; c < n_components; ++c) {
        if (!claimed[c]) {
            throw std::runtime_error(
                "NfsimSimulator species APIs require exact single-molecule species patterns with "
                "every component listed: '" +
                pattern + "'");
        }
    }

    auto possible_states = mt->getPossibleCompStates();
    for (auto &kv : nonclass_constraints) {
        int idx = kv.first;
        if (!possible_states[idx].empty() && !kv.second.has_state) {
            throw std::runtime_error(
                "NfsimSimulator species APIs require explicit states for stateful components "
                "in exact mutation patterns: '" +
                pattern + "'");
        }
    }
    for (auto &kv : class_constraints) {
        const auto &indices = class_to_indices[kv.first];
        if (indices.empty())
            continue;
        bool stateful = !possible_states[indices.front()].empty();
        if (stateful) {
            for (const auto &con : kv.second) {
                if (!con.has_state) {
                    throw std::runtime_error(
                        "NfsimSimulator species APIs require explicit states for stateful "
                        "components in exact mutation patterns: '" +
                        pattern + "'");
                }
            }
        }
    }

    ResolvedSingleMoleculePattern resolved;
    resolved.mt = mt;
    resolved.nonclass = std::move(nonclass_constraints);
    for (auto &kv : class_constraints) {
        ResolvedClassGroup group;
        group.indices = class_to_indices[kv.first];
        group.sorted_constraints = std::move(kv.second);
        std::sort(group.sorted_constraints.begin(), group.sorted_constraints.end(),
                  constraint_less);
        group.stateful =
            !group.sorted_constraints.empty() && group.sorted_constraints.front().has_state;
        resolved.classes.push_back(std::move(group));
    }
    return resolved;
}

static bool molecule_matches(const ::NFcore::Molecule *mol,
                             const ResolvedSingleMoleculePattern &pattern) {
    if (!mol || !mol->isAlive() || mol->getMoleculeType() != pattern.mt) {
        return false;
    }

    for (const auto &kv : pattern.nonclass) {
        int idx = kv.first;
        const ResolvedComponentConstraint &con = kv.second;
        if (con.has_state && mol->getComponentState(idx) != con.state) {
            return false;
        }
        if (con.bond == BondConstraint::Unbound && !mol->isBindingSiteOpen(idx)) {
            return false;
        }
    }

    for (const ResolvedClassGroup &group : pattern.classes) {
        // Bond check is per-index; only Unbound is supported and we apply it
        // uniformly across class members (same reasoning as non-class path).
        for (int idx : group.indices) {
            if (!group.sorted_constraints.empty() &&
                group.sorted_constraints.front().bond == BondConstraint::Unbound &&
                !mol->isBindingSiteOpen(idx)) {
                return false;
            }
        }
        if (!group.stateful) {
            continue;
        }
        std::vector<int> actual;
        actual.reserve(group.indices.size());
        for (int idx : group.indices) {
            actual.push_back(mol->getComponentState(idx));
        }
        std::sort(actual.begin(), actual.end());
        if (actual.size() != group.sorted_constraints.size()) {
            return false;
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != group.sorted_constraints[i].state) {
                return false;
            }
        }
    }
    return true;
}

static std::vector<::NFcore::Molecule *>
matching_molecules(const ResolvedSingleMoleculePattern &pattern) {
    std::vector<::NFcore::Molecule *> matches;
    const int n_molecules = pattern.mt->getMoleculeCount();
    for (int i = 0; i < n_molecules; ++i) {
        ::NFcore::Molecule *mol = pattern.mt->getMolecule(i);
        if (molecule_matches(mol, pattern)) {
            matches.push_back(mol);
        }
    }
    return matches;
}

// ─── BNG XML <Parameter> table for ExprTk-driven override propagation ────────
//
// NFsim's loader records only the precomputed `value=` for each `<Parameter>`,
// dropping the `expr=` attribute, so setParameter() is a flat write that leaves
// dependents (`LT = LT_conc_M*NA*V_sim`, `_rateLawN`, ...) pinned at their
// XML-time values when a base parameter moves. The param-override machinery in
// param_override_xml.hpp closes the gap: it parses every `<Parameter>` once,
// keeps the BNG-emitted expression strings, and re-evaluates the whole table
// under overrides. The re-evaluated values are pushed into NFsim's paramMap and
// updateSystemWithNewParameters() cascades them through global / composite /
// local functions and reaction base rates. Shared with the RuleMonkey backend.
using bngsim::paramxml::evaluate_param_table_with_overrides;
using bngsim::paramxml::write_param_overridden_xml;
using bngsim::paramxml::XmlParamTable;

// ─── BNG XML <ListOfFunctions> → expression (function) output columns ────────
//
// NFsim evaluates BNG functions internally, but the embedded System exposes no
// public enumerator for its function tables, so a bngsim Result built from a
// session reports observables only — model outputs defined in a `begin
// functions` block (e.g. `pre1_dose() = alpha*Clusters()/f`) go missing.
//
// We close the gap on the bngsim side, with no vendored-NFsim change: read the
// function names from the XML's <ListOfFunctions> block and resolve each
// against the System. NFsim splits the block in two (parseFuncXML.cpp): a
// function that references only observables/parameters is a GlobalFunction; one
// that references another function is a CompositeFunction. Both are reachable —
// getGlobalFunctionByName() + FuncFactory::Eval for the former,
// getCompositeFunctionByName() + evaluateOn() for the latter. (Standalone
// NFsim's -ogf output writer only walks global functions, so composite outputs
// such as pre1_dose are absent from its .gdat; resolving both here is a strict
// superset.) Local (molecule-scoped) functions have no scalar value and are
// skipped.

// Extract the function ids declared in the XML's <ListOfFunctions> block.
// Each <Function id="..." ...> start tag, wherever the file's line breaks fall.
static std::vector<std::string> extract_function_names(const std::string &xml_path) {
    std::vector<std::string> names;
    const auto text = bngsim::xmltags::read_file(xml_path);
    if (!text) {
        return names;
    }
    bngsim::xmltags::for_each_in_list(*text, "ListOfFunctions", "Function",
                                      [&](const bngsim::xmltags::StartTag &tag) {
                                          if (auto id = tag.value(*text, "id")) {
                                              names.push_back(*id);
                                          }
                                      });
    return names;
}

// One resolved output function — either a global or a composite. Exactly one
// pointer is non-null; the other stays null.
struct NfsimOutputFunction {
    ::NFcore::GlobalFunction *global = nullptr;
    ::NFcore::CompositeFunction *composite = nullptr;
};

// A resolved set of functions to report as Result expression columns.
struct NfsimFunctionSet {
    std::vector<std::string> names;
    std::vector<NfsimOutputFunction> funcs;
};

// Evaluate one resolved output function against the System's current state.
// Globals go through the same FuncFactory::Eval path NFsim's own output writer
// uses; composites through CompositeFunction::evaluateOn, which itself
// re-evaluates the global functions it references. File-backed (tfun) globals
// are refreshed first.
static double eval_output_function(const NfsimOutputFunction &f) {
    if (f.global != nullptr) {
        if (f.global->fileFunc) {
            f.global->fileUpdate();
        }
        return ::NFcore::FuncFactory::Eval(f.global->p);
    }
    // Composite. A scope-free evaluateOn() is valid only when the composite
    // has neither a local-function dependency (molecule-scoped) nor a
    // reactant-count dependency (reactant_N() in the rate law). Both make the
    // function meaningless without a reaction context and cause evaluateOn() to
    // throw on a NULL scope/reactant-count; resolve_output_functions() probes
    // for that and only keeps composites that evaluate cleanly here.
    return f.composite->evaluateOn(nullptr, nullptr, nullptr, 0);
}

// Resolve XML-declared function names against the System. A name resolves to a
// global, or to a composite (kept only if a scope-free evaluation succeeds —
// composites with local-function dependencies have no scalar value), or is
// skipped (local function or absent).
static NfsimFunctionSet resolve_output_functions(::NFcore::System *system,
                                                 const std::vector<std::string> &xml_names) {
    NfsimFunctionSet fs;
    for (const auto &name : xml_names) {
        NfsimOutputFunction f;
        if (::NFcore::GlobalFunction *gf = system->getGlobalFunctionByName(name)) {
            f.global = gf;
        } else if (::NFcore::CompositeFunction *cf = system->getCompositeFunctionByName(name)) {
            // Probe once: a composite that depends on local (molecule-scoped)
            // functions or on reactant counts (reactant_N()) throws on a
            // scope-free evaluateOn(); skip those — they have no scalar value
            // outside a reaction context. NFsim writes a "Time to quit"
            // cout/cerr line before throwing in the local-function branch, so
            // suppress streams during the probe to keep initialize() output
            // clean for every well-formed NF model.
            try {
                StreamSuppressor suppress;
                cf->evaluateOn(nullptr, nullptr, nullptr, 0);
            } catch (...) {
                continue;
            }
            f.composite = cf;
        } else {
            continue;
        }
        fs.names.push_back(name);
        fs.funcs.push_back(f);
    }
    return fs;
}

// Evaluate every resolved function into `out` (sized to `funcs`).
static void eval_function_set(const std::vector<NfsimOutputFunction> &funcs,
                              std::vector<double> &out) {
    for (std::size_t k = 0; k < funcs.size(); ++k) {
        out[k] = eval_output_function(funcs[k]);
    }
}

// RAII wrapper that removes the temp XML on scope exit. Best-effort: any
// filesystem error during cleanup is swallowed so it can't mask a more
// important error from the surrounding parse path.
class TempXmlGuard {
  public:
    explicit TempXmlGuard(std::filesystem::path path) : path_(std::move(path)) {}
    ~TempXmlGuard() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }
    TempXmlGuard(const TempXmlGuard &) = delete;
    TempXmlGuard &operator=(const TempXmlGuard &) = delete;
    const std::filesystem::path &path() const { return path_; }

  private:
    std::filesystem::path path_;
};

// ─── NfsimSimulator::Impl ────────────────────────────────────────────────────

// Why a session refuses to advance (see Impl::session_stopped_at): the call
// that stopped it, the time of its sample in that call's labels, and what
// happened.
struct NfsimSessionStop {
    const char *call;
    double t;
    const char *why;
    // A step left a firing partway done or a total not finite (false), or
    // NFsim refused an edit, a restore or a set_param partway (true).
    bool refused_edit = false;
};

// A call that changes the live System (an edit, a restore, a post-init
// set_param) and that NFsim refuses partway leaves the session stopped (see
// Impl::session_stopped_at), with NFsim's log on the error.
template <typename Work>
static void nfsim_session_change(std::optional<NfsimSessionStop> *stop, const char *call,
                                 double t_now, const StreamSuppressor &suppress, Work &&work) {
    try {
        relay_nfsim_log_on_error(suppress, work);
    } catch (...) {
        *stop = NfsimSessionStop{call, t_now, "was refused inside NFsim", true};
        throw;
    }
}

struct NfsimSimulator::Impl {
    std::string xml_path;
    int molecule_limit = 2147483647; // INT_MAX — no artificial limit
    bool connectivity_flag = false;
    bool nfsim_v1143_compat = false;
    // bngsim defaults -bscb ON (correctness for BLBR-style models). NFsim CLI
    // defaults it off; bngsim deliberately differs.
    bool block_same_complex_binding = true;
    int traversal_limit = -1;               // negative: the limit NFsim's command line sets
    bool traversal_limit_unchecked = false; // set_traversal_limit_unchecked()
    // That limit for this model, worked out by the first create_system():
    // std::nullopt is none. whole_complex_traversal says it is none because a
    // pattern can match molecules any distance apart in a complex, not because
    // the model has no pattern to take a limit from.
    bool automatic_traversal_limit_known = false;
    std::optional<int> automatic_traversal_limit;
    bool whole_complex_traversal = false;

    // Throw TraversalLimitRefused if the limit set is one the model refuses: below
    // NFsim's own, or any where NFsim looks at whole complexes. After a firing,
    // NFsim looks for the matches it may have changed only within limit - 1 bonds
    // of the molecules it changed (breadthFirstSearch counts those as depth 1).
    void refuse_traversal_limit() const {
        if (traversal_limit < 0 || traversal_limit_unchecked || !automatic_traversal_limit_known) {
            return;
        }
        const std::string limit = "traversal_limit=" + std::to_string(traversal_limit);
        if (whole_complex_traversal) {
            throw TraversalLimitRefused(
                limit + " would cut short NFsim's look at whole complexes, which this model "
                        "needs: a rule or a Molecules observable has a pattern that joins "
                        "molecules with '.' and no bond (such as A().B()), which can match "
                        "molecules any distance apart in a complex. Under a limit, NFsim leaves "
                        "the matches past it out of date after a firing, and the counts come out "
                        "wrong with no error. Leave traversal_limit out: NFsim then sets no "
                        "limit, as its command line does without -utl.",
                traversal_limit, std::nullopt);
        }
        if (automatic_traversal_limit && traversal_limit < *automatic_traversal_limit) {
            const std::string automatic = std::to_string(*automatic_traversal_limit);
            throw TraversalLimitRefused(
                limit + " is below the limit NFsim sets for this model, " + automatic +
                    ": one more than the molecules in its largest pattern. After a firing, "
                    "NFsim looks for the matches it may have changed only within the "
                    "limit less one bonds of the molecules it changed, so a smaller limit "
                    "leaves some out of date, and the counts come out wrong with no error. "
                    "Leave traversal_limit out, as NFsim's command line does without -utl, "
                    "or pass " +
                    automatic + " or more.",
                traversal_limit, automatic_traversal_limit);
        }
    }

    // Load the model to learn NFsim's own traversal limit, when no run or
    // session has. Neither the System it loads nor the seed counts it rounds are
    // kept: rounded_seed_amounts() reports the last run() or initialize(), and is
    // empty before the first. A refusal of the limit set is left to the caller,
    // since the limits are known by the time create_system() makes it.
    void load_for_traversal_limit() {
        if (automatic_traversal_limit_known) {
            return;
        }
        auto rounded = rounded_seeds;
        try {
            std::unique_ptr<::NFcore::System> system(create_system());
        } catch (const TraversalLimitRefused &) {
        } catch (...) {
            rounded_seeds = std::move(rounded);
            throw;
        }
        rounded_seeds = std::move(rounded);
    }

    // Parameter overrides: applied via setParameter() before each run
    std::unordered_map<std::string, double> param_overrides;

    // Seed amounts by <Species id=>, written into the XML NFsim parses in
    // place of each one's concentration= (issue #1373).
    std::unordered_map<std::string, double> species_amounts;

    // The seed species the last load rounded (issue #1954).
    std::vector<bngsim::seedround::RoundedSeed> rounded_seeds;

    // BNG XML parameter table — lazily loaded the first time we need to
    // propagate an override to dependents. Populated from the same XML the
    // NFsim System is built from, but kept separate so it remains accessible
    // before initialize() and survives session destroy/restart cycles.
    XmlParamTable param_table;

    // Session state: owned System that persists between calls
    ::NFcore::System *session_system = nullptr;
    int session_n_obs = 0;
    std::vector<std::string> session_obs_names;
    // Global functions reported as Result expression columns. Resolved at
    // initialize() against session_system; the pointers it owns stay valid
    // until the session System is destroyed or recreated.
    std::vector<std::string> session_fn_names;
    std::vector<NfsimOutputFunction> session_fn_funcs;
    double session_logical_time = 0.0;
    // Set when a step of simulate() or step_to() left NFsim in a state that is
    // not the state at the time its clock shows (issue #1818): its total
    // propensity was found non-finite after the step (at NaN it fires nothing
    // from that point), or the step threw, which leaves a firing partway done
    // (bngsim turns NFsim's fatal exits into exceptions, the molecule limit
    // among them). A later segment would start from that state as if the span
    // between had run. Until initialize(), the session refuses to advance. A
    // restore does not lift it: restore_concentrations() puts molecules back
    // and leaves NFsim's clock where the stop left it, ahead of the session's
    // own time, so a segment after it would repeat the restored state over
    // that gap.
    //
    // Set too when NFsim refuses a session edit, a restore or a set_param
    // partway (issue #2236 review): a rate law negative at the state it leaves
    // is stored in its reaction before NFsim throws, and is not given to the
    // selector, whose total keeps the old propensity; the other rates the call
    // held are not computed. A segment after it fired at those rates with no
    // error, the refused rate's old one among them, and a later edit that put
    // the molecules back left the total too high by it (B decayed at 11 per
    // molecule, where the model says 5).
    std::optional<NfsimSessionStop> session_stopped_at;
    // Named concentration snapshots, keyed by label ("" = default/unlabeled
    // slot). Each label owns its own SystemSnapshot, so multiple named states
    // coexist — true multi-slot parity with the network-based Model (issue #11).
    // This bypasses NFcore::System's single internal savedSnapshot. Cleared
    // whenever the session System is (re)created or destroyed, since the
    // captured molecules belong to that System.
    std::unordered_map<std::string, std::unique_ptr<::NFcore::SystemSnapshot>> session_snapshots;

    Impl(const std::string &path) : xml_path(path) {}

    ~Impl() {
        if (session_system) {
            delete session_system;
            session_system = nullptr;
        }
        session_logical_time = 0.0;
    }

    void require_session_not_stopped(const char *where) const {
        if (!session_stopped_at)
            return;
        std::ostringstream os;
        os << where << ": this session stopped when " << session_stopped_at->call << " "
           << session_stopped_at->why << ", at t = " << std::setprecision(17)
           << session_stopped_at->t;
        if (session_stopped_at->refused_edit)
            os << ". NFsim had changed some of its molecules or rates when it refused, so its "
                  "propensities from there are not those of the molecules it holds, and a "
                  "further segment would fire at rates that are not the model's. initialize() "
                  "starts the session again.";
        else
            os << " in that call's times. NFsim's state from there is not the state at the time "
                  "it reached, and a further segment would start from it as though the time "
                  "between had run. initialize() starts the session again.";
        throw std::runtime_error(os.str());
    }

    // Parse XML and set up a fresh system (shared by run() and initialize())
    ::NFcore::System *create_system() {
        // What is kept of the XML between loads is of the file as it is now.
        forget_a_rewritten_xml();
        // The parameters' values, worked out before NFsim's lock is taken
        // (resolved_overrides): with the overrides in force, or with none the
        // full values the XML has eight digits of (values_for_load).
        std::optional<std::unordered_map<std::string, double>> resolved = values_for_load();
        StreamSuppressor suppress;
        // initializeFromXML raises suggestedTraversalLimit to one more than the
        // molecules in each pattern it reads. NFsim's command line seeds it with
        // NO_LIMIT (-3); either seed left as it is means the model has no pattern.
        int suggestedTraversalLimit = -1;
        std::filesystem::path xml_file = std::filesystem::absolute(xml_path);

        // If overrides are pending, bake them into a temp XML before NFsim
        // parses. NFsim's loader resolves `<Species concentration="X">` and
        // `<RateConstant value="_rateLawN"/>` against the parameter map at
        // parse time, so once we have written propagated values into
        // `<Parameter value="...">`, downstream agents and rate constants
        // pick up the overridden namespace automatically. Without this,
        // setParameter calls before initialize() left seed-species agent
        // counts pinned to the XML-time value (issue #29).
        std::optional<TempXmlGuard> temp_guard;
        std::optional<TempXmlGuard> seed_round_guard;
        std::filesystem::path xml_to_load = xml_file;
        std::unordered_map<std::string, double> resolved_param_values;
        if (resolved) {
            resolved_param_values = std::move(*resolved);
            if (param_overrides.empty()) {
                xml_to_load = full_values_copy(xml_file, resolved_param_values);
            } else {
                temp_guard.emplace(
                    write_param_overridden_xml(xml_file.string(), resolved_param_values));
                xml_to_load = temp_guard->path();
            }
        }

        // Round fractional seed-species concentrations to integer counts at the
        // bngsim handoff so the vendored NFsim loader's truncating (int) cast
        // becomes a no-op (GH #51). resolved_param_values supplies override-aware
        // values for parameter-id concentrations; an empty overlay falls back to
        // the XML's own value= attrs. No-op (and no temp file) when every seed
        // concentration is already integer.
        // The same pass writes the caller's seed amounts (issue #1373). Its
        // fail-safe would load the XML's amounts instead, which is the silent
        // wrong start this exists to end: every id must come back written.
        std::vector<std::string> applied;
        rounded_seeds.clear();
        if (auto rounded = bngsim::seedround::write_seed_rounded_xml(
                xml_to_load.string(), resolved_param_values, species_amounts, &applied,
                &rounded_seeds)) {
            seed_round_guard.emplace(*rounded);
            xml_to_load = seed_round_guard->path();
        }
        if (applied.size() != species_amounts.size()) {
            std::string missing;
            for (const auto &[id, amount] : species_amounts) {
                if (std::find(applied.begin(), applied.end(), id) == applied.end()) {
                    missing += (missing.empty() ? "" : ", ") + id;
                }
            }
            throw std::runtime_error("NfsimSimulator: could not seed species " + missing +
                                     " with the amounts set for them in " + xml_path);
        }

        // A TFUN's relative `file=` resolves against the XML the user gave, and
        // NFsim opens it by the path as written: the copy it reads has each one
        // absolute (#1314). Changing into the XML's directory instead was
        // process-wide (every other thread saw it) and an exception out of the
        // load skipped the change back, leaving the host in that directory.
        std::optional<TempXmlGuard> tfun_guard;
        if (auto absolute = bngsim::tfunpath::write_tfun_absolute_xml(xml_to_load.string(),
                                                                      xml_file.parent_path())) {
            tfun_guard.emplace(*absolute);
            xml_to_load = tfun_guard->path();
        }

        // BNG2.pl's `**`, `!`, `~` and `~=`, which ExprTk does not have, in the
        // functions and the energy patterns.
        std::optional<TempXmlGuard> operators_guard;
        if (auto respelled =
                bngsim::bng2::write_respelled_xml(xml_to_load.string(), bng2::XmlReader::kNfsim)) {
            operators_guard.emplace(*respelled);
            xml_to_load = operators_guard->path();
        }

        // Pass through the same-complex-binding-block flag (NFsim ``-bscb``).
        // When ``false``, NFsim still auto-enables complex tracking if the
        // model declares any Species-typed observable.
        //
        // In "C" (#1235): NFsim reads an inline TFUN's values with strtod, so
        // under a decimal-comma LC_NUMERIC a table with a 0.5 in it was refused.
        ::NFcore::System *system = nullptr;
        // Most loader stages catch their own throws and return NULL; one that
        // does not (initCompartments' convertToDouble, a bad_alloc) is reported
        // the same way, naming the file and relaying NFsim's log (#1314).
        const auto failed = [&](const std::string &why) {
            std::string msg = "NfsimSimulator: Failed to load XML file: " + xml_path;
            if (!why.empty()) {
                msg += " | " + why;
            }
            std::string details = summarize_nfsim_log(suppress.captured_output());
            // NFsim names the file it read, which is bngsim's copy where the
            // parameters' values or the seed amounts were written into one: a
            // path the caller never gave, and another one at every load.
            const std::string copy = xml_to_load.string();
            const std::string given = xml_file.string();
            if (copy != given) {
                for (std::size_t at = details.find(copy); at != std::string::npos;
                     at = details.find(copy, at + given.size())) {
                    details.replace(at, copy.size(), given);
                }
            }
            if (!details.empty()) {
                msg += " | NFsim log: " + details;
            }
            return std::runtime_error(msg);
        };
        try {
            const ScopedCNumericLocale c_numbers;
            // Every parameter may change after the load: NFsim leaves out a rule
            // whose rate is zero at the load unless its rate parameter is named
            // here, and then a set_param() that switches the rate on reaches no
            // rule (GH #44; RuleWorld/nfsim#140). push_overrides_to_system
            // rewrites dependents such as _rateLawN as well as the parameters a
            // user sets, so every name in the XML is passed. A rule kept at rate
            // 0 lists no matches until its rate leaves 0, so it costs a firing
            // nothing (GH #2357).
            const std::set<std::string> changeable_parameters =
                bngsim::paramxml::xml_parameter_names(xml_to_load.string());
            system = NFinput::initializeFromXML(
                xml_to_load.string(),
                /*blockSameComplexBinding=*/block_same_complex_binding, molecule_limit,
                /*verbose=*/false, suggestedTraversalLimit,
                /*evaluateComplexScopedLocalFunctions=*/true,
                /*connectivityFlag=*/connectivity_flag, changeable_parameters);
        } catch (const std::exception &e) {
            throw failed(e.what());
        } catch (...) {
            throw failed("unknown exception");
        }

        if (!system) {
            throw failed("");
        }
        // The limit NFsim's command line sets when -utl is not given: one more
        // than the molecules in the largest pattern, or none where a rule or a
        // Molecules observable has a pattern that joins molecules with '.' and
        // no bond (A().B()), which can match molecules any distance apart in a
        // complex, or a rule moves a whole complex (MoveConnected). Past a
        // limit, the matches a firing changes are left out of date. This took
        // the pattern size alone, so a model with such a pattern ran with a
        // limit far too small and came out wrong with no error: A(s~P) about 9
        // where the network gives 60 with A and B six bonds apart, and
        // rm_tlbr_rings binding several times the ligand an exact SSA does.
        // A suggestion still at its seed of -1 means the model has no pattern.
        // NFsim drops a rule whose rate is 0 at the load, unless its rate is a
        // parameter the caller may change; every parameter is changeable here
        // (see changeable_parameters), since set_param can switch the rule on.
        // So a '.' pattern or MoveConnected in a rule whose rate parameter is
        // 0 sets no limit here, where the command line drops the rule and may
        // set one; the limit such a rule needs must not be set without it.
        // The size of every rule's pattern counts on both, whatever its rate:
        // readPattern raises the suggestion before a rule is dropped.
        // The System is owned from here, so a refused limit does not leak it.
        std::unique_ptr<::NFcore::System> owner(system);
        whole_complex_traversal = system->needsWholeComplexTraversal();
        if (!whole_complex_traversal && suggestedTraversalLimit > 0) {
            automatic_traversal_limit = suggestedTraversalLimit;
        } else {
            automatic_traversal_limit.reset();
        }
        automatic_traversal_limit_known = true;
        refuse_traversal_limit();
        // An explicit limit, set_traversal_limit(N >= 0), is NFsim's -utl N.
        // NO_LIMIT is copied first: value_or() binds a reference to it, and
        // NFsim declares it in its class without defining it anywhere.
        const int no_limit = ::NFcore::ReactionClass::NO_LIMIT;
        const int utl =
            traversal_limit >= 0 ? traversal_limit : automatic_traversal_limit.value_or(no_limit);
        system->setUniversalTraversalLimit(utl);
        system->setNFsimV1143Compatibility(nfsim_v1143_compat);
        // NFsim's System constructors used to leave its three debugging flags
        // uninitialized, so whatever the heap held made a run with
        // connectivity on log every firing to files never opened, and UBSan
        // stopped on the bool read. Upstream NFsim now gives them in-class
        // defaults of false (NFcore.hh), which the vendored base has. These
        // setters only restate those defaults, so a base without them cannot
        // bring the garbage reads back.
        system->setTrackConnected(false);
        system->setPrintConnected(false);
        system->setRxnNumberTrack(false);
        return owner.release();
    }

    // Prepare system for simulation (shared setup)
    void prepare_system(::NFcore::System *system, uint64_t seed) {
        std::optional<std::unordered_map<std::string, double>> resolved;
        if (!param_overrides.empty()) {
            resolved = resolved_overrides();
        }
        StreamSuppressor suppress;
        try {
            // Every draw of a run, the picks of the molecules a reaction acts
            // on included, comes from the System's own generator (NFsim carry
            // 27). NFutil's process-wide generator is no longer reseeded here:
            // shared by every session, a reseed moved the picks of every other
            // live session, and seeded with the same value it ran in step with
            // this stream, so a pick reused the number that chose the reaction
            // (issue #1438).
            system->seedRNG(static_cast<unsigned long>(seed));
            system->registerOutputFileLocation(bngsim::null_device);
            system->outputAllObservableNames();
            system->prepareForSimulation();

            // Apply parameter overrides after prepareForSimulation. Pre-init
            // overrides are propagated through the BNG XML expression graph so
            // dependents (e.g., LT, _rateLawN, use_excess) re-evaluate against
            // the new namespace.
            if (!param_overrides.empty()) {
                push_overrides_to_system(system, resolved);
            }
        } catch (const std::exception &e) {
            // NFsim signals post-parse setup failures (e.g. unsupported
            // functional-rate constructs) by printing a diagnostic to
            // cout/cerr and then throwing a bare "Quitting". StreamSuppressor
            // has captured that diagnostic; surface it the same way
            // create_system() relays NFsim's log on XML-load failure, instead
            // of letting the actionless "Quitting" propagate alone (issue #63).
            std::string msg = std::string("NFsim setup failed: ") + e.what();
            std::string details = summarize_nfsim_log(suppress.captured_output());
            if (!details.empty()) {
                msg += " | NFsim log: " + details;
            }
            throw std::runtime_error(msg);
        }
    }

    // Push the current param_overrides to a live NFsim System, propagating
    // re-evaluated dependent parameters and refreshing every reaction rate.
    // Every XML parameter's value with param_overrides in force, or nullopt
    // where the XML declares no parameters. Called before NFsim's stream lock
    // is taken, never under it: the parameters' expressions compile through
    // the expression printer, which takes Python's lock (expression.hpp), and
    // a thread holding Python's lock can be waiting for NFsim's in a binding
    // that keeps Python's lock, so taking them in the other order deadlocks.
    //
    // The values depend only on the XML, which is read once, and on the
    // overrides, so they are kept for the overrides they were worked out for:
    // a run asks twice (create_system, prepare_system), and runs with the same
    // overrides ask again, each a compile of the whole table.
    std::optional<std::unordered_map<std::string, double>> resolved_overrides() {
        param_table.load(xml_path);
        if (param_table.params.empty()) {
            return std::nullopt;
        }
        if (!resolved_values || !same_bits(resolved_for, param_overrides)) {
            resolved_values = evaluate_param_table_with_overrides(param_table, param_overrides);
            resolved_for = param_overrides;
        }
        return resolved_values;
    }
    std::optional<std::unordered_map<std::string, double>> resolved_values;
    std::unordered_map<std::string, double> resolved_for;

    // The values NFsim is loaded with: resolved_overrides() where a parameter
    // is overridden, and with none the same table worked out from each
    // `expr=`, or nullopt where that is the XML as it stands.
    //
    // BNG2.pl writes `value=` to eight digits, so `third 1/3` is 0.33333333
    // there, and NFsim, loaded with the file as written, ran on that number:
    // `if(third*3==1,k,0)` was 0 and its rule never fired, where the generated
    // network, which holds 1/3, fires it. A run with any parameter overridden
    // already loaded the full values of all the others.
    //
    // A parameter whose expression does not give its `value=` back keeps the
    // `value=` (evaluate_param_table_with_overrides): that is BNG2.pl's reading
    // of it, not a rounding. Where that number is short, such as the 5 of
    // `if(x,5,7)` with `x 0.0`, it is all of BNG2.pl's number. Where it fills
    // the eight digits it may be a rounding too, of a value bngsim cannot work
    // out, and beside the others' full values it would be the one number off:
    // with `a 1/3` and `b if(x,1/3,7)`, `a == b` holds in the file and not in
    // the mix. Such a model is loaded with the file as written, as it was.
    //
    // So is one whose table bngsim cannot work out at all (a name ExprTk keeps
    // for itself, a function it does not have): no reason to refuse a model
    // nobody changed.
    std::optional<std::unordered_map<std::string, double>> values_for_load() {
        if (!param_overrides.empty()) {
            return resolved_overrides();
        }
        if (!full_values_asked) {
            full_values_asked = true;
            full_values.reset();
            try {
                param_table.load(xml_path);
                std::vector<std::string> kept;
                auto all = evaluate_param_table_with_overrides(param_table, {}, &kept);
                const bool a_rounding_kept =
                    std::any_of(kept.begin(), kept.end(), [&](const std::string &name) {
                        const auto &p = param_table.params[param_table.index.at(name)];
                        return p.has_value && !fits_seven_digits(p.xml_value);
                    });
                if (!a_rounding_kept && differs_from_the_xml(all)) {
                    full_values = std::move(all);
                }
            } catch (const std::exception &) {
                full_values.reset();
            }
        }
        return full_values;
    }
    bool full_values_asked = false;
    std::optional<std::unordered_map<std::string, double>> full_values;

    // Whether `v` is written in full by seven digits: a number BNG2.pl's eight
    // did not round.
    static bool fits_seven_digits(double v) {
        if (!std::isfinite(v)) {
            return true;
        }
        char text[64];
        bngsim::c_snprintf(text, sizeof(text), "%.7g", v);
        double back = 0.0;
        return bngsim::paramxml::parse_xml_number(text, back) && back == v;
    }

    // Drops what is kept of the XML (its parameter table, the values worked
    // out from it, the copy with them written in) where the file is not the
    // one they were made from: each load read the file afresh, and a caller
    // who wrote it again between two runs got the second run on the new one.
    // By its bytes, not its time: a file can be written again within one tick
    // of the clock, or have its time set back.
    void forget_a_rewritten_xml() {
        const auto text = bngsim::xmltags::read_file(xml_path);
        const std::size_t size = text ? text->size() : 0;
        const std::size_t hash = text ? std::hash<std::string>{}(*text) : 0;
        if (xml_read && size == xml_size && hash == xml_hash) {
            return;
        }
        if (xml_read) {
            param_table = XmlParamTable{};
            resolved_values.reset();
            resolved_for.clear();
            full_values_asked = false;
            full_values.reset();
            full_values_xml.reset();
        }
        xml_read = true;
        xml_size = size;
        xml_hash = hash;
    }
    bool xml_read = false;
    std::size_t xml_size = 0;
    std::size_t xml_hash = 0;

    // The copy of the XML with the full values written in, for the loads with
    // no override. They are the same at every load, so the copy is written once
    // and kept for this simulator's life: written and removed at each run it
    // cost a short run a third of its time. Written again where it is gone (a
    // temporary directory is swept, a forked child removed it), and dropped
    // where the XML it was made from has changed (forget_a_rewritten_xml).
    std::filesystem::path full_values_copy(const std::filesystem::path &xml_file,
                                           const std::unordered_map<std::string, double> &values) {
        std::error_code ec;
        if (!full_values_xml || !std::filesystem::exists(full_values_xml->path(), ec)) {
            full_values_xml.emplace(write_param_overridden_xml(xml_file.string(), values));
        }
        return full_values_xml->path();
    }
    std::optional<TempXmlGuard> full_values_xml;

    // Whether `values` has a number for a parameter other than its `value=`.
    bool differs_from_the_xml(const std::unordered_map<std::string, double> &values) const {
        for (const auto &p : param_table.params) {
            const auto it = values.find(p.name);
            if (it == values.end() || !p.has_value) {
                continue;
            }
            const double v = it->second;
            if (v != p.xml_value && !(std::isnan(v) && std::isnan(p.xml_value))) {
                return true;
            }
        }
        return false;
    }

    // The same overrides, value for value to the bit: -0.0 is not 0.0 (1/V
    // is -inf at the one), and a NaN is the NaN it was.
    static bool same_bits(const std::unordered_map<std::string, double> &a,
                          const std::unordered_map<std::string, double> &b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (const auto &[name, value] : a) {
            auto it = b.find(name);
            if (it == b.end() || std::memcmp(&value, &it->second, sizeof(double)) != 0) {
                return false;
            }
        }
        return true;
    }

    // Refuses an overridden parameter that NFsim read from the XML and bngsim's
    // own reading of the file does not hold: its expression is unknown here,
    // and so is what reads it, so a flat write would leave every dependent at
    // its old value. (NFsim takes the <ListOfParameters> that is the model's
    // own child; bngsim takes the first in the file, which may be another.)
    // A name neither holds is NFsim's to ignore, as before.
    void refuse_unread_parameters(const ::NFcore::System *system) const {
        for (const auto &override_ : param_overrides) {
            const std::string &name = override_.first;
            if (param_table.index.find(name) == param_table.index.end() &&
                system->getParameterMap().count(name) != 0) {
                throw std::runtime_error(
                    "NfsimSimulator: cannot set parameter '" + name + "': NFsim reads it from " +
                    xml_path +
                    ", and bngsim does not find a <Parameter> of that id in the file's "
                    "<ListOfParameters> as it reads the file, so it cannot tell which "
                    "parameters depend on this one and they would keep their old values. "
                    "Write the file as BNG2.pl writes it (writeXML).");
            }
        }
    }

    // `resolved` is resolved_overrides(), worked out before the caller took
    // NFsim's stream lock.
    void push_overrides_to_system(
        ::NFcore::System *system,
        const std::optional<std::unordered_map<std::string, double>> &resolved) {
        refuse_unread_parameters(system);
        if (!resolved) {
            // The XML declares no parameter; a name NFsim does not hold is
            // ignored by it.
            for (const auto &[name, value] : param_overrides) {
                system->setParameter(name, value);
            }
            system->updateSystemWithNewParameters();
            return;
        }

        const auto &values = *resolved;
        for (const auto &[name, value] : values) {
            system->setParameter(name, value);
        }
        // An override whose name is in neither: NFsim ignores it.
        for (const auto &[name, value] : param_overrides) {
            if (param_table.index.find(name) == param_table.index.end()) {
                system->setParameter(name, value);
            }
        }
        system->updateSystemWithNewParameters();
    }

    // Cache observable names from system
    void cache_obs_names(::NFcore::System *system) {
        session_n_obs = system->getNumOfObsForOutput();
        session_obs_names.resize(session_n_obs);
        for (int i = 0; i < session_n_obs; ++i) {
            session_obs_names[i] = system->getObsForOutput(i)->getName();
        }
    }

    // Resolve the XML-declared global functions against `system` and cache
    // them for this session's simulate() calls.
    void cache_function_set(::NFcore::System *system) {
        auto fs = resolve_output_functions(system, extract_function_names(xml_path));
        session_fn_names = std::move(fs.names);
        session_fn_funcs = std::move(fs.funcs);
    }

    void require_session() const {
        if (!session_system) {
            throw std::runtime_error("NfsimSimulator: No active session. Call initialize() first.");
        }
    }

    // The edits behind add_species(), remove_species() and set_species_count().
    // `call` names the public call, which a refusal stops the session at.
    void add_species_as(const char *call, const std::string &pattern, int count);
    void remove_species_as(const char *call, const std::string &pattern, int count);
};

// ─── Constructor / Destructor ────────────────────────────────────────────────

NfsimSimulator::NfsimSimulator(const std::string &xml_path)
    : impl_(std::make_unique<Impl>(xml_path)) {}

NfsimSimulator::~NfsimSimulator() = default;

// ─── Configuration ───────────────────────────────────────────────────────────

void NfsimSimulator::set_param(const std::string &name, double value) {
    auto &overrides = impl_->param_overrides;
    const auto set = overrides.find(name);
    const auto before = set == overrides.end() ? std::nullopt : std::optional<double>(set->second);
    overrides[name] = value;
    // When a session is already active, push the override (and propagated
    // dependents) into the live NFsim System immediately. Without this the
    // post-init write was silently dropped — see issue #20.
    if (impl_->session_system) {
        std::optional<std::unordered_map<std::string, double>> resolved;
        try {
            resolved = impl_->resolved_overrides();
            impl_->refuse_unread_parameters(impl_->session_system);
        } catch (...) {
            // The system still has the values from before, so the override goes.
            if (before) {
                overrides[name] = *before;
            } else {
                overrides.erase(name);
            }
            throw;
        }
        StreamSuppressor suppress;
        nfsim_session_change(
            &impl_->session_stopped_at, "set_param()", impl_->session_logical_time, suppress,
            [&] { impl_->push_overrides_to_system(impl_->session_system, resolved); });
        // Reaction propensities just changed — drop NFsim's stepTo cache so
        // the next simulate() call re-samples next-firing times.
        impl_->session_system->invalidateStepToCache();
    }
}

void NfsimSimulator::set_species_amounts(const std::unordered_map<std::string, double> &amounts) {
    impl_->species_amounts = amounts;
}

std::vector<RoundedSeedAmount> NfsimSimulator::rounded_seed_amounts() const {
    std::vector<RoundedSeedAmount> out;
    out.reserve(impl_->rounded_seeds.size());
    for (const auto &seed : impl_->rounded_seeds) {
        out.push_back({seed.name.empty() ? seed.id : seed.name, seed.amount,
                       static_cast<double>(seed.count), seed.from_caller});
    }
    return out;
}

void NfsimSimulator::clear_param_overrides() {
    impl_->param_overrides.clear();
    // Mirror set_param: a live session gets its parameters reset to their
    // XML-time values via re-eval-with-empty-overrides.
    if (impl_->session_system) {
        const auto resolved = impl_->resolved_overrides();
        StreamSuppressor suppress;
        nfsim_session_change(
            &impl_->session_stopped_at, "clear_param_overrides()", impl_->session_logical_time,
            suppress, [&] { impl_->push_overrides_to_system(impl_->session_system, resolved); });
        impl_->session_system->invalidateStepToCache();
    }
}

double
NfsimSimulator::evaluate_expression(const std::string &expr,
                                    const std::unordered_map<std::string, double> &extra) const {
    impl_->param_table.load(impl_->xml_path);

    // Layer extra overrides on top of the simulator's persistent overrides.
    // Caller-provided values win on collision because they reflect the
    // immediate intent of this evaluate() call.
    std::unordered_map<std::string, double> overrides = impl_->param_overrides;
    for (const auto &[name, value] : extra) {
        overrides[name] = value;
    }

    auto values = evaluate_param_table_with_overrides(impl_->param_table, overrides);

    ExprTkEvaluator evaluator;
    std::vector<double> slots;
    slots.reserve(values.size());
    // Stable iteration order so pointers stay valid for the life of the call.
    for (const auto &p : impl_->param_table.params) {
        slots.push_back(values.at(p.name));
    }
    for (size_t i = 0; i < impl_->param_table.params.size(); ++i) {
        evaluator.define_variable(impl_->param_table.params[i].name, &slots[i]);
    }
    int id;
    try {
        id = evaluator.compile(
            bng2::respell(expr, bng2::NotAs::kEqualsZero, bng2::NegativeBase::kTyped));
    } catch (const std::exception &e) {
        throw std::runtime_error("NfsimSimulator::evaluate_expression: failed to compile '" + expr +
                                 "': " + e.what());
    }
    return evaluator.evaluate(id);
}

void NfsimSimulator::set_molecule_limit(int limit) { impl_->molecule_limit = limit; }

void NfsimSimulator::set_connectivity(bool enabled) { impl_->connectivity_flag = enabled; }

void NfsimSimulator::set_nfsim_v1143_compat(bool enabled) {
    impl_->nfsim_v1143_compat = enabled;
    if (impl_->session_system) {
        impl_->session_system->setNFsimV1143Compatibility(enabled);
    }
}

void NfsimSimulator::set_block_same_complex_binding(bool enabled) {
    impl_->block_same_complex_binding = enabled;
}

void NfsimSimulator::set_traversal_limit(int limit) {
    impl_->traversal_limit = limit;
    impl_->traversal_limit_unchecked = false;
}

void NfsimSimulator::set_traversal_limit_unchecked(int limit) {
    impl_->traversal_limit = limit;
    impl_->traversal_limit_unchecked = true;
}

std::optional<int> NfsimSimulator::automatic_traversal_limit() {
    impl_->load_for_traversal_limit();
    return impl_->automatic_traversal_limit;
}

void NfsimSimulator::check_traversal_limit() {
    impl_->load_for_traversal_limit();
    impl_->refuse_traversal_limit();
}

const std::string &NfsimSimulator::xml_path() const { return impl_->xml_path; }

// An output schedule with no points has no initial row to record, and both
// entry points below record one unconditionally (GH #570). Refuse it where the
// caller can see it, naming the count they passed.
static void require_positive_n_points(const char *where, int n_points) {
    if (n_points < 1) {
        throw std::runtime_error(std::string(where) + ": n_points must be positive (got " +
                                 std::to_string(n_points) + ")");
    }
}

// A session segment or step whose ends are not finite (issue #1504): stepTo(inf)
// never returns, past the budget, which is checked only between hops, and a NaN
// end labelled every row t = nan. The session API takes its times as bare
// doubles rather than a TimeSpec, so it is checked here, in the words and with
// the exception RuleMonkeySimulator's require_finite_span uses, which keeps the
// two sessions interchangeable.
static void require_finite_span(const char *where, double t_from, double t_to) {
    if (!std::isfinite(t_from) || !std::isfinite(t_to)) {
        std::ostringstream os;
        os << std::setprecision(17) << where << ": t_start and t_end must be finite, got " << t_from
           << " and " << t_to;
        throw std::runtime_error(os.str());
    }
}

// A total propensity that is not finite (issues #1818, #1788). NFsim keeps its
// total as a running sum, a_tot - old + new, so one non-finite propensity makes
// it NaN for the rest of the run: the vendored NFsim sums the total afresh once
// it falls far below its peak and every 4096 updates (#1666), but keeps a NaN
// for this check. Then `a_tot > 0` is false, stepTo() takes the system to have
// nothing left to fire, and every later row repeats the state it stopped in,
// with no error. The NaN is the model's own: a rate law of sqrt(-1) (#1788,
// which ssa and ode refuse), or one that divides by an observable in a state
// where it is 0. (NFsim used to make one itself, reading a rate law while a
// firing had its molecules out of the observables; the vendored NFsim carries
// RuleWorld/nfsim#117 for that, #1818.) The reactions whose propensity is
// non-finite are listed; a propensity can be finite again while the running
// total is not, so there may be none.
//
// System::get_A_tot() is protected in NFsim, and the vendored tree is changed
// only through its carry queue (scripts/NFSIM_VENDORING.md). A using-declaration
// in a derived class names it publicly, and a pointer to member formed through
// that name is a pointer to System's own member: no object of the derived class
// exists or is needed. A public accessor upstream would replace this.
namespace {
struct NfsimTotalPropensity : ::NFcore::System {
    using ::NFcore::System::get_A_tot;
    using ::NFcore::System::recompute_A_tot;
};
} // namespace

static double nfsim_total_propensity(::NFcore::System *system) {
    return (system->*(&NfsimTotalPropensity::get_A_tot))();
}

// Before a step: a non-finite total may be only a stale running sum. A session
// edit can leave one: with the lone X removed, a rate that divides by its count
// is NaN; with X added back the rate is finite again and the sum, NaN - NaN +
// new, is not. Nothing has run from this state, so NFsim is asked to sum the
// propensities afresh rather than the session being refused for a state that
// is sound. If a propensity is itself non-finite the fresh sum is too, and the
// check that follows refuses it.
static void recompute_a_stale_total(::NFcore::System *system) {
    if (std::isfinite(nfsim_total_propensity(system)))
        return;
    StreamSuppressor suppress; // summing evaluates each rate law, which prints
    (system->*(&NfsimTotalPropensity::recompute_A_tot))();
    system->invalidateStepToCache();
}

// The refusal's text, or an empty string while the total is finite. `t_row` is
// the time of the caller's sample at which the total was found non-finite, in
// the caller's labels (t_start onward), which NFsim's own clock is not.
static std::string nonfinite_propensity_message(::NFcore::System *system, const char *where,
                                                double t_row) {
    const double a_tot = nfsim_total_propensity(system);
    if (std::isfinite(a_tot))
        return std::string();
    // Spelled out, as the SSA's refusal spells it (issue #809): glibc prints a
    // NaN whose sign bit is set as "-nan" and macOS prints "nan".
    const char *spelled = std::isnan(a_tot) ? "nan" : (a_tot > 0 ? "inf" : "-inf");
    std::ostringstream os;
    os << where << ": NFsim's total propensity is " << spelled
       << " by the sample at t = " << std::setprecision(17) << t_row << ". ";
    if (!(a_tot > 0))
        os << "NFsim fires nothing once it is, so the rest of the run would repeat the state it "
              "stopped in. ";
    std::string named;
    int n_named = 0;
    const std::vector<::NFcore::ReactionClass *> reactions = system->getAllReactions();
    for (::NFcore::ReactionClass *rxn : reactions) {
        if (rxn == nullptr || std::isfinite(rxn->get_a()))
            continue;
        if (++n_named <= 5)
            named += (named.empty() ? "'" : ", '") + rxn->getName() + "'";
    }
    if (n_named > 0) {
        os << "Non-finite propensity in " << n_named << " reaction(s): " << named
           << (n_named > 5 ? ", ..." : "")
           << ". A rate law evaluates to a non-finite value in this state.";
    } else if (std::isinf(a_tot) && a_tot > 0) {
        os << "Every reaction's propensity is finite, so their sum overflowed: the rates are "
              "too large for a double.";
    } else {
        os << "Every reaction's propensity is finite now, so the non-finite value was passing: "
              "NFsim keeps the total as a running sum, which stays non-finite after the "
              "propensity that made it so is finite again. A rate law was non-finite for a "
              "moment during the step.";
    }
    return os.str();
}

// Runs one piece of NFsim's work for a session. If it throws, NFsim is left
// partway through it (a firing half done, or a sum half taken), so the session
// is stopped before the exception goes on.
template <typename Work>
static void nfsim_session_work(std::optional<NfsimSessionStop> *stop, const char *call,
                               double t_row, Work &&work) {
    try {
        work();
    } catch (...) {
        *stop = NfsimSessionStop{call, t_row, "raised an error inside NFsim"};
        throw;
    }
}

// Raises when NFsim's total propensity is not finite. `stop`, when given, is
// set first: the caller has stepped, so NFsim's state may no longer be the
// state at the time it reached (see Impl::session_stopped_at). At a run's or a
// segment's first sample nothing has run yet, and no stop is set.
static void throw_if_nonfinite_propensity(::NFcore::System *system, const char *where,
                                          const char *call, double t_row,
                                          std::optional<NfsimSessionStop> *stop) {
    std::string nonfinite = nonfinite_propensity_message(system, where, t_row);
    if (nonfinite.empty())
        return;
    if (stop != nullptr)
        *stop = NfsimSessionStop{call, t_row, "found NFsim's total propensity non-finite"};
    throw std::runtime_error(nonfinite);
}

// NFsim seeds the System's NfsimRNG, which every draw of a run comes from, as
// reference MT19937's init_genrand does: from the seed's low 32 bits. A seed
// past 2**32 - 1 ran the trajectory of its low word, bit for bit, while
// Result.seed and session.seed reported the value passed, so two runs that read
// as independent were one (issue #1515). Such a seed is refused, as
// numpy's legacy MT19937 refuses it; NFsim's own command line reads `-seed` as
// an int. Checked before the XML is read, and before initialize() drops a
// live session.
static void require_nfsim_seed(uint64_t seed) {
    constexpr uint64_t kMaxSeed = 0xFFFFFFFFull;
    if (seed > kMaxSeed) {
        throw std::invalid_argument("NFsim seeds its generator from 32 bits, so seed " +
                                    std::to_string(seed) + " would run as seed " +
                                    std::to_string(seed & kMaxSeed) +
                                    ": an NFsim seed must be from 0 to 4294967295 (2**32 - 1)");
    }
}

// ─── run() — stateless simulation (re-parses XML each call) ──────────────────

Result NfsimSimulator::run(const TimeSpec &times, uint64_t seed, double timeout_seconds) {
    require_nfsim_seed(seed);
    // GH #570 — every row below is written into a Result sized by this count,
    // and the initial row is recorded unconditionally: t_out[0] is read and
    // record(0, ...) writes before the loop is ever entered. With no output
    // points there is no t_out[0] and no row 0, so both ran off the end and the
    // process died with a segfault rather than an exception the caller could
    // catch. The sibling RuleMonkey backend has refused this since it was
    // written (rulemonkey_interval_count); this says the same thing in the same
    // words. Checked before create_system() so nothing is built at all on this
    // path.
    require_positive_n_points("NfsimSimulator::run", times.effective_n_points());
    // Issue #1504 — and every time finite: a last time of inf stepped for ever,
    // past the budget, which is checked only between stepTo() hops, and a NaN
    // came back as a row at t = nan.
    times.require_walkable("NfsimSimulator::run");

    // GH #577 — the System is owned for the whole function, not from the
    // stepping loop onwards. It used to be a bare pointer freed in two places:
    // a catch around the loop, and a delete before the return. Everything
    // between its creation and that try block was unguarded — prepare_system()
    // ("NFsim setup failed" on a bad model or a failed override bake),
    // times.output_times(), result.allocate(), resolve_output_functions() — and
    // a throw from any of them walked out of the function leaving the whole
    // parsed System behind. That is megabytes each time on a real model (it
    // scales with molecule_limit: ~3 KB per call at 1,000, ~5 MB at 100,000),
    // and a parameter scan that trips prepare_system repeats it per point.
    // unique_ptr frees it on every path out, so the two hand-written deletes
    // and the catch-and-rethrow that existed only to run one of them are gone.
    std::unique_ptr<::NFcore::System> system_owner(impl_->create_system());
    auto *system = system_owner.get();
    impl_->prepare_system(system, seed);

    // Wall-clock budget. Checked between each stepTo() because NFsim's
    // sampler is opaque from the bngsim side — the smallest unit we can
    // interrupt is one output-point hop.
    WallClockBudget budget(timeout_seconds);

    // Read observable names
    const int n_obs = system->getNumOfObsForOutput();
    std::vector<std::string> obs_names(n_obs);
    for (int i = 0; i < n_obs; ++i) {
        obs_names[i] = system->getObsForOutput(i)->getName();
    }

    // Compute output time points. output_times() returns the explicit
    // sample_times when the caller supplied them (sorted ascending, with
    // sample_times[0] == t_start by the TimeSpec contract), otherwise the
    // uniform t_start..t_end / n_points grid. NFsim's stepTo() targets each
    // instant directly, so honoring an arbitrary, non-uniform list is just a
    // matter of iterating the resolved vector (GH #169). This mirrors BNG2.pl's
    // simulate_nf sample_times branch (BNGAction.pm).
    std::vector<double> t_out = times.output_times();
    const int n_points = static_cast<int>(t_out.size());

    // Allocate Result (0 species columns — NFsim only has observables)
    Result result;
    result.allocate(n_points, /*n_species=*/0, n_obs);
    result.set_observable_names(obs_names);

    // Global functions → Result expression columns.
    NfsimFunctionSet fn_set =
        resolve_output_functions(system, extract_function_names(impl_->xml_path));
    result.set_expression_names(fn_set.names);

    // Observable + function value buffers
    std::vector<double> obs_buf(n_obs);
    std::vector<double> fn_buf(fn_set.names.size());

    // Record initial state (t=0)
    for (int j = 0; j < n_obs; ++j) {
        obs_buf[j] = static_cast<double>(system->getObsForOutput(j)->getCount());
    }
    result.record(0, t_out[0], nullptr, obs_buf.data());
    eval_function_set(fn_set.funcs, fn_buf);
    result.record_expressions(0, fn_buf.data());
    // Not finite from the start (a rate law NaN in the initial state): refused
    // at once, a one-point run as well.
    throw_if_nonfinite_propensity(system, "NfsimSimulator::run", "run()", t_out[0], nullptr);

    // Simulation loop using stepTo(). The run starts from the initial state at
    // t_out[0] (= t_start) and never sees [0, t_start], as ode and ssa do and as
    // BNG2.pl's simulate_nf does (it runs NFsim for t_end - t_start). stepTo()
    // takes NFsim's own clock, which starts at the system's current time, so
    // each target is that clock plus the time elapsed since t_start; the row
    // keeps its absolute label. Stepping to the absolute t_out[i] ran the
    // pre-history too and labelled the t = 0 state as t_start (issue #703).
    // simulate() anchors its segments the same way (segment_base_time).
    const double clock0 = system->getCurrentTime();
    {
        StreamSuppressor suppress;
        for (int i = 1; i < n_points; ++i) {
            if (budget.active())
                budget.check();
            relay_nfsim_log_on_error(suppress,
                                     [&] { system->stepTo(clock0 + (t_out[i] - t_out[0])); });
            throw_if_nonfinite_propensity(system, "NfsimSimulator::run", "run()", t_out[i],
                                          nullptr);
            for (int j = 0; j < n_obs; ++j) {
                obs_buf[j] = static_cast<double>(system->getObsForOutput(j)->getCount());
            }
            result.record(i, t_out[i], nullptr, obs_buf.data());
            eval_function_set(fn_set.funcs, fn_buf);
            result.record_expressions(i, fn_buf.data());
        }
    }

    // Solver stats
    result.solver_stats().n_steps = system->getGlobalEventCounter();
    result.solver_stats().n_rhs_evals = system->getGlobalEventCounter();

    return result;
}

// ─── Session API — stateful, multi-action workflows ──────────────────────────

void NfsimSimulator::initialize(uint64_t seed) {
    require_nfsim_seed(seed);
    // Destroy any existing session
    if (impl_->session_system) {
        delete impl_->session_system;
        impl_->session_system = nullptr;
    }
    // Before anything that can throw: a failed initialize() leaves nothing of
    // the session it replaced, no stop and no snapshot of its molecules.
    impl_->session_stopped_at.reset();
    impl_->session_logical_time = 0.0;
    impl_->session_snapshots.clear();

    // Built aside and kept only once it is ready (issue #2236 review): a
    // System NFsim refused at setup is not a session. Kept as one, it went on
    // from the molecules setup had counted when it threw, with no stop, and
    // its cached functions still pointed into the System it replaced.
    std::unique_ptr<::NFcore::System> system(impl_->create_system());
    impl_->prepare_system(system.get(), seed);
    impl_->cache_obs_names(system.get());
    impl_->cache_function_set(system.get());
    impl_->session_system = system.release();
}

void NfsimSimulator::step_to(double time) {
    impl_->require_session();
    impl_->require_session_not_stopped("NfsimSimulator::step_to");
    require_finite_span("NfsimSimulator::step_to", impl_->session_logical_time, time);
    // Before the step, as simulate() checks its first sample: nothing has run
    // yet, so no stop.
    nfsim_session_work(&impl_->session_stopped_at, "step_to()", impl_->session_logical_time,
                       [&] { recompute_a_stale_total(impl_->session_system); });
    throw_if_nonfinite_propensity(impl_->session_system, "NfsimSimulator::step_to", "step_to()",
                                  impl_->session_logical_time, nullptr);
    StreamSuppressor suppress;
    nfsim_session_work(&impl_->session_stopped_at, "step_to()", time, [&] {
        relay_nfsim_log_on_error(suppress, [&] { impl_->session_system->stepTo(time); });
    });
    throw_if_nonfinite_propensity(impl_->session_system, "NfsimSimulator::step_to", "step_to()",
                                  time, &impl_->session_stopped_at);
    impl_->session_logical_time = time;
}

Result NfsimSimulator::simulate(double t_start, double t_end, int n_points, double timeout_seconds,
                                bool relative_time, const std::vector<double> &sample_times) {
    impl_->require_session();
    impl_->require_session_not_stopped("NfsimSimulator::simulate");
    auto *system = impl_->session_system;
    const int n_obs = impl_->session_n_obs;
    const double segment_base_time = impl_->session_logical_time;

    // Wall-clock budget. Same pattern as NfsimSimulator::run() — NFsim's
    // sampler is opaque so the smallest interruptible unit is one
    // output-point hop. On overrun the session_logical_time is left at the
    // segment_base_time captured on entry; the live System has advanced an
    // unknown distance into the segment and the only safe follow-up is
    // destroy_session().
    WallClockBudget budget(timeout_seconds);

    // Resolve the output schedule. Two parallel arrays of equal length:
    //   * t_out[i]       — the user-facing label stamped onto the Result.
    //   * abs_targets[i] — the absolute NFsim time stepTo() advances to.
    // The whole segment is anchored to the session clock captured on entry so
    // labels map consistently onto the internal clock even across
    // sub-intervals with no events.
    //
    // Source of the schedule:
    //   * sample_times non-empty (GH #184): honor the caller's exact instants,
    //     treated as absolute in the caller's frame with sample_times[0] the
    //     segment start. The live clock advances by (sample_times[i] -
    //     sample_times[0]) from segment_base_time — the same offset the
    //     uniform path applies via i*dt. stepTo() targets arbitrary instants
    //     (the stateless run(TimeSpec) path already relies on this), so a
    //     non-uniform list needs no special handling beyond the loop below.
    //   * otherwise the uniform t_start..t_end / n_points grid (unchanged;
    //     byte-identical to before so the golden/parity suites are stable).
    const bool explicit_times = !sample_times.empty();
    const int n_out = explicit_times ? static_cast<int>(sample_times.size()) : n_points;
    // GH #570 — same unguarded t_out[0] / record(0, ...) as run(); see there.
    require_positive_n_points("NfsimSimulator::simulate", n_out);
    if (explicit_times) {
        for (double t : sample_times) {
            if (!std::isfinite(t)) {
                std::ostringstream os;
                os << "NfsimSimulator::simulate: sample_times must all be finite, got " << t;
                throw std::runtime_error(os.str());
            }
        }
    } else {
        require_finite_span("NfsimSimulator::simulate", t_start, t_end);
    }

    std::vector<double> t_out(n_out);
    std::vector<double> abs_targets(n_out);
    if (explicit_times) {
        const double origin = sample_times.front();
        for (int i = 0; i < n_out; ++i) {
            const double offset = sample_times[i] - origin;
            t_out[i] = relative_time ? offset : sample_times[i];
            abs_targets[i] = segment_base_time + offset;
        }
    } else {
        const double dt = (n_out > 1) ? (t_end - t_start) / (n_out - 1) : 0.0;
        const double t_label_origin = relative_time ? 0.0 : t_start;
        for (int i = 0; i < n_out; ++i) {
            t_out[i] = t_label_origin + i * dt;
            abs_targets[i] = segment_base_time + i * dt;
        }
        // The last label is the span's end, as TimeSpec::output_times() makes
        // it (issue #693).
        if (n_out > 1)
            t_out.back() = relative_time ? t_end - t_start : t_end;
    }

    // Allocate Result
    Result result;
    result.allocate(n_out, /*n_species=*/0, n_obs);
    result.set_observable_names(impl_->session_obs_names);
    result.set_expression_names(impl_->session_fn_names);

    std::vector<double> obs_buf(n_obs);
    std::vector<double> fn_buf(impl_->session_fn_names.size());

    // Record initial state at the first output point (current system state)
    for (int j = 0; j < n_obs; ++j) {
        obs_buf[j] = static_cast<double>(system->getObsForOutput(j)->getCount());
    }
    result.record(0, t_out[0], nullptr, obs_buf.data());
    eval_function_set(impl_->session_fn_funcs, fn_buf);
    result.record_expressions(0, fn_buf.data());
    nfsim_session_work(&impl_->session_stopped_at, "simulate()", t_out[0],
                       [&] { recompute_a_stale_total(system); });
    throw_if_nonfinite_propensity(system, "NfsimSimulator::simulate", "simulate()", t_out[0],
                                  nullptr);

    // stepTo() for each subsequent time point
    {
        StreamSuppressor suppress;
        for (int i = 1; i < n_out; ++i) {
            if (budget.active())
                budget.check();
            nfsim_session_work(&impl_->session_stopped_at, "simulate()", t_out[i], [&] {
                relay_nfsim_log_on_error(suppress, [&] { system->stepTo(abs_targets[i]); });
            });
            throw_if_nonfinite_propensity(system, "NfsimSimulator::simulate", "simulate()",
                                          t_out[i], &impl_->session_stopped_at);

            for (int j = 0; j < n_obs; ++j) {
                obs_buf[j] = static_cast<double>(system->getObsForOutput(j)->getCount());
            }
            result.record(i, t_out[i], nullptr, obs_buf.data());
            eval_function_set(impl_->session_fn_funcs, fn_buf);
            result.record_expressions(i, fn_buf.data());
        }
    }

    const double segment_span =
        explicit_times ? (sample_times.back() - sample_times.front()) : (t_end - t_start);
    impl_->session_logical_time = segment_base_time + segment_span;

    result.solver_stats().n_steps = system->getGlobalEventCounter();
    result.solver_stats().n_rhs_evals = system->getGlobalEventCounter();

    return result;
}

// A session edit adds or takes out its molecules one at a time, and each one
// updates the rates of the reactions it is in and of those that read an
// observable it is counted in. Until the edit is done those counts are of no
// state the system is in, as the counts in the middle of a firing are not:
// k*(Xtot - Xu), the count of X(s~P) written as a difference, is -k between
// the two observables' updates for an X(s~U) added when there is no X(s~P),
// and NFsim refused the edit there, with some of its molecules added (issue
// #2236). So the update of every rate that reads an observable is held, as in
// a firing, and each is computed once from the state the edit leaves. A rate
// negative there is still refused. An edit NFsim refuses, there or partway
// (the molecule limit), stops the session, so the rates it held are dropped.
//
// NFsim's addMoleculeToRunningSystem and removeMoleculeFromRunningSystem count
// a molecule into and out of the Molecules observables only. A Species
// observable counts complexes, so an edit counts those itself, through the two
// helpers below: without them the observable kept the count it had before the
// edit, and so did every rate that reads it (issue #2256).
static void add_molecule_to_running_system(::NFcore::System *system, ::NFcore::MoleculeType *mt,
                                           ::NFcore::Molecule *mol) {
    mt->addMoleculeToRunningSystem(mol);
    if (system->isUsingComplex()) {
        system->addComplexToSpeciesObservables(mol->getComplex());
    }
    // addMoleculeToRunningSystem gives the molecule no value for the local
    // functions it holds, so a rule whose rate reads one never fired on it:
    // adding 100 A at t = 5 raised AB at t = 10 by 0.7, where RuleMonkey
    // raised it by 26.5 (bngsim/carry-new-molecule-local-functions).
    system->evaluateLocalFunctionsOnNewComplex(mol);
}

// The species calls take out free molecules only (resolve_exact_single_molecule_
// pattern refuses a bond), and a free molecule is a complex of its own, so the
// whole of what a Species observable counted goes out with it.
static void remove_molecule_from_running_system(::NFcore::System *system,
                                                ::NFcore::MoleculeType *mt,
                                                ::NFcore::Molecule *mol) {
    if (system->isUsingComplex()) {
        system->removeComplexFromSpeciesObservables(mol->getComplex());
    }
    mt->removeMoleculeFromRunningSystem(mol);
}

// A molecule of a population type stands for as many copies of its species as
// its population count says. Such a type has no components (NFsim refuses one
// that has), so its species is the type itself, and NFsim keeps one molecule
// for it, whose count the rules change. The edits change that count, as a
// firing does: the molecule leaves its observables, takes the new count and
// comes back, and each reaction it is a reactant of takes its rate again.
// Adding molecules instead added ones that held 0 and counted for nothing, and
// taking one out took out the molecule a rule making the species adds to.
static int copies_of(const ::NFcore::Molecule *mol) {
    return mol->isPopulationType() ? mol->getPopulation() : 1;
}

static void set_population_in_running_system(::NFcore::System *system, ::NFcore::MoleculeType *mt,
                                             ::NFcore::Molecule *mol, int population) {
    if (system->isUsingComplex()) {
        system->removeComplexFromSpeciesObservables(mol->getComplex());
    }
    mol->removeFromObservables();
    mol->setPopulation(population);
    mol->addToObservables();
    if (system->isUsingComplex()) {
        system->addComplexToSpeciesObservables(mol->getComplex());
    }
    mt->updateRxnMembership(mol);
}

// Adds count copies to the molecule that stands for the species, or makes one
// holding count when there is none yet.
static void add_population_copies(::NFcore::System *system, ::NFcore::MoleculeType *mt,
                                  const std::vector<::NFcore::Molecule *> &holders, int count) {
    if (holders.empty()) {
        ::NFcore::Molecule *mol = mt->genDefaultMolecule();
        mol->setPopulation(count);
        add_molecule_to_running_system(system, mt, mol);
        return;
    }
    ::NFcore::Molecule *mol = holders.front();
    set_population_in_running_system(system, mt, mol, mol->getPopulation() + count);
}

// Refused before the edit, so the session goes on as it was.
static void check_population_room(::NFcore::MoleculeType *mt,
                                  const std::vector<::NFcore::Molecule *> &holders, int count,
                                  const char *call) {
    if (!holders.empty() &&
        holders.front()->getPopulation() > std::numeric_limits<int>::max() - count) {
        throw std::runtime_error(std::string("NfsimSimulator::") + call + ": the population of '" +
                                 mt->getName() + "' would pass " +
                                 std::to_string(std::numeric_limits<int>::max()));
    }
}

static std::vector<::NFcore::Molecule *> live_molecules(::NFcore::MoleculeType *mt) {
    std::vector<::NFcore::Molecule *> molecules;
    const int n_molecules = mt->getMoleculeCount();
    for (int i = 0; i < n_molecules; ++i) {
        molecules.push_back(mt->getMolecule(i));
    }
    return molecules;
}

// An edit sets the count each fixed ($) species is held at from then on: the
// count of its free molecules the edit leaves. The network keeps a fixed
// species at a value set_concentration gives it; NFsim held one at its seeded
// count and put an edited one back there at the next firing, so
// set_species_count("C(s~0)", 50) on $C(s~0) 100 read 100 again at t = 1
// (issue #2327, bngsim/carry-fixed-species-by-species).
static void hold_fixed_species_at_their_counts(::NFcore::System *system) {
    for (int i = 0; i < system->getNumOfMoleculeTypes(); ++i) {
        system->getMoleculeType(i)->holdFixedSpeciesAtTheirCounts();
    }
}

template <typename Edit>
static void edit_with_held_observable_rates(::NFcore::System *system,
                                            std::optional<NfsimSessionStop> *stop, const char *call,
                                            double t_now, const StreamSuppressor &suppress,
                                            Edit &&edit) {
    nfsim_session_change(stop, call, t_now, suppress, [&] {
        system->beginDeferredFiringPropensityUpdates();
        try {
            edit();
        } catch (...) {
            system->dropDeferredFiringPropensityUpdates();
            throw;
        }
        system->endDeferredFiringPropensityUpdates();
        // The counts are settled: take again the local-function values an
        // edit left behind, and refuse a rate one leaves negative here, at
        // the edit (bngsim/carry-negative-local-rate), not at the next step.
        system->refreshDirtyGlobalLocalFunctions();
    });
}

void NfsimSimulator::add_molecules(const std::string &molecule_type_name, int count) {
    impl_->require_session();
    auto *system = impl_->session_system;

    // Find the MoleculeType by name
    ::NFcore::MoleculeType *mt = system->getMoleculeTypeByName(molecule_type_name);
    if (!mt) {
        throw std::runtime_error("NfsimSimulator::add_molecules: unknown MoleculeType '" +
                                 molecule_type_name + "'");
    }

    // Add molecules in default (unbound) state using NFsim's built-in method.
    // populateWithDefaultMolecules adds to the existing count (doesn't reset).
    // Each molecule is registered with reaction lists via addMoleculeToRunningSystem.
    if (mt->isPopulationType()) {
        check_population_room(mt, live_molecules(mt), count, "add_molecules()");
    }
    StreamSuppressor suppress;
    auto edit = [&] {
        if (mt->isPopulationType()) {
            add_population_copies(system, mt, live_molecules(mt), count);
            hold_fixed_species_at_their_counts(system);
            return;
        }
        for (int i = 0; i < count; ++i) {
            ::NFcore::Molecule *mol = mt->genDefaultMolecule();
            // genDefaultMolecule() may hand back a molecule a rule took out,
            // in the states it had then: after C(s~1) -> 0, add_molecules("C")
            // added C(s~1). Put every component in its default state.
            for (int c = 0; c < mt->getNumOfComponents(); ++c) {
                mol->setComponentState(c, mt->getDefaultComponentState(c));
            }
            add_molecule_to_running_system(system, mt, mol);
        }
        hold_fixed_species_at_their_counts(system);
    };
    edit_with_held_observable_rates(system, &impl_->session_stopped_at, "add_molecules()",
                                    impl_->session_logical_time, suppress, edit);
    system->invalidateStepToCache();
}

int NfsimSimulator::get_molecule_count(const std::string &molecule_type_name) const {
    impl_->require_session();
    auto *system = impl_->session_system;

    ::NFcore::MoleculeType *mt = system->getMoleculeTypeByName(molecule_type_name);
    if (!mt) {
        throw std::runtime_error("NfsimSimulator::get_molecule_count: unknown MoleculeType '" +
                                 molecule_type_name + "'");
    }
    if (!mt->isPopulationType()) {
        return mt->getMoleculeCount();
    }
    long long copies = 0;
    for (::NFcore::Molecule *mol : live_molecules(mt)) {
        copies += mol->getPopulation();
    }
    return static_cast<int>(std::min<long long>(copies, std::numeric_limits<int>::max()));
}

int NfsimSimulator::get_species_count(const std::string &pattern) const {
    impl_->require_session();
    auto resolved = resolve_exact_single_molecule_pattern(impl_->session_system, pattern);
    long long copies = 0;
    for (::NFcore::Molecule *mol : matching_molecules(resolved)) {
        copies += copies_of(mol);
    }
    return static_cast<int>(std::min<long long>(copies, std::numeric_limits<int>::max()));
}

void NfsimSimulator::Impl::add_species_as(const char *call, const std::string &pattern, int count) {
    auto resolved = resolve_exact_single_molecule_pattern(session_system, pattern);
    if (resolved.mt->isPopulationType()) {
        check_population_room(resolved.mt, matching_molecules(resolved), count, call);
    }
    StreamSuppressor suppress;
    auto edit = [&] {
        if (resolved.mt->isPopulationType()) {
            add_population_copies(session_system, resolved.mt, matching_molecules(resolved), count);
            hold_fixed_species_at_their_counts(session_system);
            return;
        }
        for (int i = 0; i < count; ++i) {
            ::NFcore::Molecule *mol = resolved.mt->genDefaultMolecule();
            for (const auto &kv : resolved.nonclass) {
                const ResolvedComponentConstraint &con = kv.second;
                if (con.has_state) {
                    mol->setComponentState(kv.first, con.state);
                }
            }
            // Symmetric class members: NFsim treats any permutation of states
            // across class indices as the same species, so any consistent
            // assignment of the sorted constraints to the sorted indices
            // realizes the requested species.
            for (const ResolvedClassGroup &group : resolved.classes) {
                if (!group.stateful) {
                    continue;
                }
                for (size_t k = 0; k < group.indices.size(); ++k) {
                    mol->setComponentState(group.indices[k], group.sorted_constraints[k].state);
                }
            }
            add_molecule_to_running_system(session_system, resolved.mt, mol);
        }
        hold_fixed_species_at_their_counts(session_system);
    };
    edit_with_held_observable_rates(session_system, &session_stopped_at, call, session_logical_time,
                                    suppress, edit);
    session_system->invalidateStepToCache();
}

void NfsimSimulator::Impl::remove_species_as(const char *call, const std::string &pattern,
                                             int count) {
    auto resolved = resolve_exact_single_molecule_pattern(session_system, pattern);
    auto matches = matching_molecules(resolved);
    long long found = 0;
    for (::NFcore::Molecule *mol : matches) {
        found += copies_of(mol);
    }
    if (found < count) {
        throw std::runtime_error("NfsimSimulator::remove_species: insufficient matches for '" +
                                 pattern + "' (requested " + std::to_string(count) + ", found " +
                                 std::to_string(found) + ")");
    }

    StreamSuppressor suppress;
    auto edit = [&] {
        if (resolved.mt->isPopulationType()) {
            // Take the copies off the molecules that stand for them; the
            // molecules stay, at 0 if need be, for the rules that add to them.
            int left = count;
            for (::NFcore::Molecule *mol : matches) {
                if (left == 0) {
                    break;
                }
                const int take = std::min(left, mol->getPopulation());
                if (take > 0) {
                    set_population_in_running_system(session_system, resolved.mt, mol,
                                                     mol->getPopulation() - take);
                    left -= take;
                }
            }
            hold_fixed_species_at_their_counts(session_system);
            return;
        }
        for (int i = 0; i < count; ++i) {
            ::NFcore::Molecule *mol = matches[static_cast<size_t>(i)];
            remove_molecule_from_running_system(session_system, resolved.mt, mol);
        }
        hold_fixed_species_at_their_counts(session_system);
    };
    edit_with_held_observable_rates(session_system, &session_stopped_at, call, session_logical_time,
                                    suppress, edit);
    session_system->invalidateStepToCache();
}

void NfsimSimulator::add_species(const std::string &pattern, int count) {
    impl_->require_session();
    if (count <= 0) {
        throw std::runtime_error("NfsimSimulator::add_species: count must be positive");
    }
    impl_->add_species_as("add_species()", pattern, count);
}

void NfsimSimulator::remove_species(const std::string &pattern, int count) {
    impl_->require_session();
    if (count <= 0) {
        throw std::runtime_error("NfsimSimulator::remove_species: count must be positive");
    }
    impl_->remove_species_as("remove_species()", pattern, count);
}

void NfsimSimulator::set_species_count(const std::string &pattern, int count) {
    impl_->require_session();
    if (count < 0) {
        throw std::runtime_error("NfsimSimulator::set_species_count: count must be nonnegative");
    }

    int current = get_species_count(pattern);
    int delta = count - current;
    if (delta > 0) {
        impl_->add_species_as("set_species_count()", pattern, delta);
    } else if (delta < 0) {
        impl_->remove_species_as("set_species_count()", pattern, -delta);
    }
}

std::vector<std::string> NfsimSimulator::get_observable_names() const {
    impl_->require_session();
    return impl_->session_obs_names;
}

std::vector<double> NfsimSimulator::get_observable_values() const {
    impl_->require_session();
    auto *system = impl_->session_system;
    const int n_obs = impl_->session_n_obs;
    std::vector<double> values(n_obs);
    for (int i = 0; i < n_obs; ++i) {
        values[i] = static_cast<double>(system->getObsForOutput(i)->getCount());
    }
    return values;
}

double NfsimSimulator::get_parameter(const std::string &name) const {
    impl_->require_session();
    return impl_->session_system->getParameter(name);
}

bool NfsimSimulator::has_session() const { return impl_->session_system != nullptr; }

void NfsimSimulator::destroy_session() {
    if (impl_->session_system) {
        delete impl_->session_system;
        impl_->session_system = nullptr;
    }
    impl_->session_logical_time = 0.0;
    impl_->session_stopped_at.reset();
    impl_->session_n_obs = 0;
    impl_->session_obs_names.clear();
    impl_->session_snapshots.clear();
}

void NfsimSimulator::save_species(const std::string &path) {
    impl_->require_session();
    StreamSuppressor suppress;
    // saveSpecies writes the BNG-format .species file: one line per
    // species pattern with its current count. The vendored impl prints
    // a progress line to cout before writing, suppressed here.
    impl_->session_system->saveSpecies(path);
}

void NfsimSimulator::save_concentrations(const std::string &label) {
    impl_->require_session();
    StreamSuppressor suppress;
    // Capture directly into our own per-label SystemSnapshot rather than
    // NFcore::System's single internal savedSnapshot, so distinct labels don't
    // clobber one another. Saving to an existing label replaces just that slot.
    auto snapshot = std::make_unique<::NFcore::SystemSnapshot>();
    snapshot->capture(impl_->session_system);
    impl_->session_snapshots[label] = std::move(snapshot);
}

void NfsimSimulator::restore_concentrations(const std::string &label) {
    impl_->require_session();
    auto it = impl_->session_snapshots.find(label);
    if (it == impl_->session_snapshots.end()) {
        throw std::runtime_error(
            "NfsimSimulator: no saved concentrations to restore under label '" + label +
            "'. Call save_concentrations() first.");
    }
    StreamSuppressor suppress;
    // Reaction propensities and the live agent population change wholesale;
    // drop NFsim's stepTo cache before the restore so the next
    // simulate()/step_to() re-samples (NFcore::System::resetConcentrations does
    // this too; SystemSnapshot::restore() alone does not).
    impl_->session_system->invalidateStepToCache();
    // The state's counts are held from then on, as after an edit.
    nfsim_session_change(&impl_->session_stopped_at, "restore_concentrations()",
                         impl_->session_logical_time, suppress, [&] {
                             it->second->restore(impl_->session_system);
                             hold_fixed_species_at_their_counts(impl_->session_system);
                         });
}

bool NfsimSimulator::has_saved_concentrations(const std::string &label) const {
    return impl_->session_snapshots.find(label) != impl_->session_snapshots.end();
}

std::vector<std::string> NfsimSimulator::saved_concentration_labels() const {
    std::vector<std::string> labels;
    labels.reserve(impl_->session_snapshots.size());
    for (const auto &kv : impl_->session_snapshots) {
        labels.push_back(kv.first);
    }
    std::sort(labels.begin(), labels.end());
    return labels;
}

} // namespace bngsim
