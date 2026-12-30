#ifndef BNGSIM_PARAM_OVERRIDE_XML_HPP
#define BNGSIM_PARAM_OVERRIDE_XML_HPP

// Shared BNG XML <Parameter> table + override propagation for the network-free
// session backends (NFsim, RuleMonkey).
//
// BNG2.pl emits every <Parameter> as both a precomputed `value=` and its
// symbolic `expr=`. The vendored engines record only `value=` and drop `expr=`,
// so a session set_param() on a base parameter leaves derived parameters
// (`Ntot = 100*scale`, `LT = LT_conc_M*NA*V_sim`, `_rateLawN`, ...) pinned at
// their XML-time values. That is silently wrong for a parameter scan or a
// multi-phase network-free protocol.
//
// This header closes the gap without patching either vendored loader: it parses
// every <Parameter> once, keeps the BNG-emitted expression strings, and
// re-evaluates the whole table through bngsim's ExprTk evaluator whenever
// overrides change. `write_param_overridden_xml` then bakes the propagated
// values back into a temp copy of the XML's `<Parameter value=>` attributes, so
// the engine picks up the overridden namespace when it parses seed-species
// concentrations and rate constants.
//
// The NFsim backend (GH #20 / #29) and the RuleMonkey backend (GH #44) both use
// this. Kept in its own translation-unit-free header so both wrappers share one
// implementation.

#include "bng2_operators.hpp"
#include "bngsim/c_locale_numbers.hpp"
#include "bngsim/expression.hpp"
#include "bngsim/platform_compat.hpp" // POSIX getpid() shim for Windows (GH #150)
#include "tfun_paths.hpp"             // detail::xml_unescape
#include "xml_start_tags.hpp"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bngsim::paramxml {

// Parse a whole `value=` payload as a double. False when it is not one number,
// so the caller can refuse rather than invent a value (issue #580). strtod rather
// than std::stod: stod throws on ERANGE, and the catch-all that used to wrap it
// here turned an overflowing `1e400` into 0.0 when the double it denotes is inf.
inline bool parse_xml_number(const std::string &text, double &out) {
    const char *begin = text.c_str();
    char *end = nullptr;
    const double v = c_strtod(begin, &end);
    if (end == begin) {
        return false;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0') {
        return false;
    }
    out = v;
    return true;
}

struct XmlParam {
    std::string name;
    std::string expr;
    double xml_value = 0.0;
    bool has_value = false; // whether the XML's value= is a number
};

class XmlParamTable {
  public:
    bool loaded = false;
    std::vector<XmlParam> params;                       // declaration order
    std::unordered_map<std::string, std::size_t> index; // name → params slot

    void load(const std::string &xml_path) {
        if (loaded) {
            return;
        }
        const auto text = xmltags::read_file(xml_path);
        if (!text) {
            throw std::runtime_error("XmlParamTable: cannot open XML file '" + xml_path + "'");
        }
        // Each <Parameter id="..." [type="..."] value="..." [expr="..."]/> inside
        // <ListOfParameters>...</ListOfParameters>, read as NFsim's XML reader
        // reads them and not by line: a file with other line breaks than
        // BNG2.pl's gave an empty table, or one with parameters missing, and a
        // set_param() then left what depends on the parameter at its old value.
        // The scan stops at the closing tag; nothing later in the XML concerns
        // this table.
        xmltags::for_each_in_list(
            *text, "ListOfParameters", "Parameter", [&](const xmltags::StartTag &tag) {
                auto id = tag.value(*text, "id");
                if (!id) {
                    return;
                }
                XmlParam p;
                p.name = *id;
                if (auto e = tag.value(*text, "expr")) {
                    p.expr = *e; // decoded: BNG2.pl writes `k>1` as `k&gt;1`
                }
                // With an `expr=`, `value=` counts only where the expression gives
                // another number. Without one it IS the value, and gets baked into
                // the override XML the engine reads, so an unreadable one used to
                // become a 0.0 the file never said (issue #580): refuse it instead.
                auto v = tag.value(*text, "value");
                p.has_value = v && parse_xml_number(*v, p.xml_value);
                if (!p.has_value && p.expr.empty()) {
                    throw std::runtime_error(
                        "XmlParamTable: parameter '" + p.name + "' has no expr= and " +
                        (v ? "its value= ('" + *v + "') is not a number" : "no value=") +
                        ", so it has no value to propagate parameter overrides from");
                }
                index[p.name] = params.size();
                params.push_back(std::move(p));
            });
        loaded = true;
    }
};

// The id of every parameter the XML declares: each <Parameter> tag in
// <ListOfParameters>, wherever its line breaks fall. No value is read, so a
// file NFsim can load gives its names. NfsimSimulator passes them to NFsim as
// the parameters that may change after the load: NFsim keeps a rule whose rate
// is zero at the load only when its rate parameter is one of them, and
// set_param() rewrites any parameter, dependents such as _rateLawN included.
inline std::set<std::string> xml_parameter_names(const std::string &xml_path) {
    const auto text = xmltags::read_file(xml_path);
    if (!text) {
        throw std::runtime_error("xml_parameter_names: cannot open XML file '" + xml_path + "'");
    }
    std::set<std::string> names;
    xmltags::for_each_in_list(*text, "ListOfParameters", "Parameter",
                              [&](const xmltags::StartTag &tag) {
                                  if (auto id = tag.value(*text, "id")) {
                                      names.insert(*id);
                                  }
                              });
    return names;
}

// Whether `expr` has a name that `is_named` takes.
template <typename IsNamed> bool reads_a_name(const std::string &expr, const IsNamed &is_named) {
    const auto word = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_';
    };
    for (std::size_t i = 0; i < expr.size();) {
        if (!word(expr[i])) {
            ++i;
            continue;
        }
        const std::size_t begin = i;
        while (i < expr.size() && word(expr[i])) {
            ++i;
        }
        // A word that starts with a digit is a number, or part of one: `1e5`.
        if ((expr[begin] < '0' || expr[begin] > '9') && is_named(expr.substr(begin, i - begin))) {
            return true;
        }
    }
    return false;
}

// Whether `v` is the number that `value`, of the eight digits BNG2.pl writes,
// stands for.
inline bool same_to_eight_digits(double v, double value) {
    return v == value || (std::isnan(v) && std::isnan(value)) ||
           (std::isfinite(value) && std::abs(v - value) <= 1e-7 * std::abs(value));
}

// The value of every parameter in the table with `overrides` applied, by name.
//
// Every expression is re-evaluated through ExprTk, since `value=` has only eight
// digits, too few for what depends on it. But an expression need not give its
// `value=` back: BNG2.pl counts a zero written `0.0` as true, and 2.9.5 makes
// `x && y` the value of `y`. Such a parameter keeps `value=`, on which the engine
// runs with no override, unless it reads an overridden one, itself or through
// others: setting a parameter does not move one that does not read it.
// (RuleMonkey has a rule of its own: `value=` stays while the expression's value
// does.)
//
// Evaluation walks the table in declaration order — BNG2.pl emits parameters
// such that every reference is to a previously-declared name, so a single
// pass produces a fixed point.
//
// Throws std::runtime_error if any parameter expression fails to compile or
// evaluate; that is intentionally loud because silently leaving downstream
// parameters at stale values is exactly the bug this closes. One that
// bng2::respell refuses, such as `-2^k`, throws only once it reads an overridden
// parameter.
//
// `kept`, where given, receives the names of the parameters that keep a
// `value=` their expression does not give back, or that bngsim has no reading
// of: numbers of BNG2.pl's that are not worked out here.
inline std::unordered_map<std::string, double>
evaluate_param_table_with_overrides(const XmlParamTable &table,
                                    const std::unordered_map<std::string, double> &overrides,
                                    std::vector<std::string> *kept = nullptr) {
    std::unordered_map<std::string, double> out;
    if (table.params.empty()) {
        return out;
    }

    ExprTkEvaluator evaluator;
    std::vector<double> slots(table.params.size());

    for (size_t i = 0; i < table.params.size(); ++i) {
        slots[i] = table.params[i].xml_value;
        try {
            evaluator.define_variable(table.params[i].name, &slots[i]);
        } catch (const std::exception &e) {
            throw std::runtime_error("XmlParamTable: cannot register parameter '" +
                                     table.params[i].name + "' with ExprTk evaluator (" + e.what() +
                                     "). Note: BNG built-in names like "
                                     "'time' clash with ExprTk's built-in functions.");
        }
    }

    const auto not_compiled = [](const XmlParam &p, const std::string &why) {
        return std::runtime_error("XmlParamTable: failed to compile expression for parameter '" +
                                  p.name + "' (expr='" + p.expr + "'): " + why);
    };
    std::vector<int> compiled(table.params.size(), -1);
    std::vector<std::string> unread(table.params.size()); // why bngsim gives it no reading
    for (size_t i = 0; i < table.params.size(); ++i) {
        const auto &p = table.params[i];
        if (p.expr.empty()) {
            continue;
        }
        try {
            compiled[i] = evaluator.compile(bng2::respell(p.expr, bng2::NotAs::kEqualsZero));
        } catch (const bng2::OperatorError &e) {
            unread[i] = e.what();
        } catch (const std::exception &e) {
            throw not_compiled(p, e.what());
        }
    }

    std::unordered_set<std::string> reached; // read an overridden parameter
    const auto is_reached = [&](const std::string &name) {
        return overrides.count(name) != 0 || reached.count(name) != 0;
    };
    for (size_t i = 0; i < table.params.size(); ++i) {
        const auto &p = table.params[i];
        auto it = overrides.find(p.name);
        if (it != overrides.end()) {
            slots[i] = it->second;
        } else if (!unread[i].empty()) {
            // Its `value=` holds until something it reads is overridden.
            if (!p.has_value || reads_a_name(p.expr, is_reached)) {
                throw not_compiled(p, unread[i]);
            }
            if (kept != nullptr) {
                kept->push_back(p.name);
            }
        } else if (compiled[i] >= 0) {
            const double v = evaluator.evaluate(compiled[i]);
            if (reads_a_name(p.expr, is_reached)) {
                reached.insert(p.name);
                slots[i] = v;
            } else if (!p.has_value || same_to_eight_digits(v, p.xml_value)) {
                slots[i] = v;
            } else if (kept != nullptr) {
                kept->push_back(p.name);
            }
        }
        out[p.name] = slots[i];
    }
    return out;
}

// Write a per-process unique temp XML alongside the system temp dir. Caller owns
// the returned path and must remove the file when done.
//
// Why a temp file (and not in-memory string): the vendored loaders take a path.
// The cost (one ~50 KB write + one ~50 KB read) is negligible next to parsing.
inline std::filesystem::path make_unique_tmp_xml_path() {
    namespace fs = std::filesystem;
    static std::atomic<uint64_t> counter{0};
    const auto pid = static_cast<long>(::getpid());
    const auto n = counter.fetch_add(1, std::memory_order_relaxed);
    fs::path tmp_dir = fs::temp_directory_path();
    return tmp_dir / ("bngsim_paramxml_" + std::to_string(pid) + "_" + std::to_string(n) + ".xml");
}

// Format an override-resolved value with full IEEE 754 precision so the
// rewritten XML round-trips exactly to the same bit pattern. The vendored
// loaders parse `value=` via strtod, which accepts `%.17g` output.
inline std::string format_override_value(double v) {
    char buf[64];
    c_snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

// Write a copy of `src_xml_path` to a fresh temp file, replacing the
// `value="..."` attribute of every `<Parameter id="X" .../>` in
// `<ListOfParameters>` whose id appears in `values`. All other content
// (including `<Species concentration="X">` references and
// `<RateConstant value="_rateLawN"/>` pointers) is kept byte for byte: the
// loaders resolve those through the parameter map, so rewriting
// `<Parameter value=>` cascades automatically. A tag with no `value=` is left
// as it is, and NFsim refuses the file.
//
// The tags are found as XmlParamTable finds them, wherever the line breaks fall.
//
// Throws std::runtime_error on I/O failure. Caller must remove the
// returned path when done.
inline std::filesystem::path
write_param_overridden_xml(const std::string &src_xml_path,
                           const std::unordered_map<std::string, double> &values) {
    namespace fs = std::filesystem;
    const auto text = xmltags::read_file(src_xml_path);
    if (!text) {
        throw std::runtime_error("write_param_overridden_xml: cannot open source XML '" +
                                 src_xml_path + "'");
    }
    std::vector<xmltags::Edit> edits;
    xmltags::for_each_in_list(
        *text, "ListOfParameters", "Parameter", [&](const xmltags::StartTag &tag) {
            const auto id = tag.value(*text, "id");
            const xmltags::Attribute *value = tag.find("value");
            if (!id || value == nullptr) {
                return;
            }
            const auto it = values.find(*id);
            if (it != values.end()) {
                edits.push_back(xmltags::set_value(*value, format_override_value(it->second)));
            }
        });
    fs::path tmp_path = make_unique_tmp_xml_path();
    std::ofstream out(tmp_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("write_param_overridden_xml: cannot open temp XML '" +
                                 tmp_path.string() + "'");
    }
    out << xmltags::spliced(*text, edits);
    out.close();
    if (!out) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        throw std::runtime_error("write_param_overridden_xml: write failure on temp XML '" +
                                 tmp_path.string() + "'");
    }
    return tmp_path;
}

} // namespace bngsim::paramxml

#endif // BNGSIM_PARAM_OVERRIDE_XML_HPP
