// bngsim/src/net_file_loader.cpp — .net file parser
//
// Parses BioNetGen .net files and feeds data into ModelBuilder.
// Format: begin parameters/species/reactions/groups/functions ... end ...
//
// Session 30: Refactored to use ModelBuilder as the sole construction path.
// NetFileLoader is now a thin parser — all model construction, optimization
// (ExprTk evaluator, stoichiometry, Jacobian sparsity, analytical Jacobian,
// graph coloring, SSA precompute) is handled by ModelBuilder::build().

#include "bngsim/net_file_loader.hpp"
#include "bng2_operators.hpp"
#include "bngsim/c_locale_numbers.hpp"
#include "bngsim/model_builder.hpp"
#include "bngsim/types.hpp"
#include "bngsim/utf8.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bngsim {

// ─── Utility functions ───────────────────────────────────────────────────────

static std::string trim(const std::string &s) {
    auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos)
        return "";
    auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

static std::vector<std::string> split(const std::string &s, char delim) {
    std::vector<std::string> tokens;
    std::istringstream iss(s);
    std::string token;
    while (std::getline(iss, token, delim)) {
        token = trim(token);
        if (!token.empty())
            tokens.push_back(token);
    }
    return tokens;
}

static std::vector<std::string> split_ws(const std::string &s) {
    std::vector<std::string> tokens;
    std::istringstream iss(s);
    std::string token;
    while (iss >> token)
        tokens.push_back(token);
    return tokens;
}

// tokens[first, last), joined by single spaces, to quote in an error.
static std::string join_tokens(const std::vector<std::string> &tokens, size_t first, size_t last) {
    std::string out;
    for (size_t i = first; i < last && i < tokens.size(); ++i) {
        if (!out.empty())
            out += ' ';
        out += tokens[i];
    }
    return out;
}

// Whether a whitespace-delimited token is a leading line index. BNG2.pl strips
// one with `s/^\s*\d+\s+//` — a run of digits delimited by whitespace — so a
// token is an index exactly when it is all digits (issue #600).
static bool is_line_index_token(const std::string &tok) {
    return !tok.empty() && std::all_of(tok.begin(), tok.end(),
                                       [](unsigned char c) { return std::isdigit(c) != 0; });
}

// Whether a token is a plain identifier — a name and nothing else. Used to tell
// a misspelled parameter reference apart from an arithmetic initial condition:
// `B0_typo` is a name that should have resolved, `2*A0` is an expression to
// evaluate (issue #600).
static bool is_bare_identifier(const std::string &tok) {
    if (tok.empty())
        return false;
    const unsigned char first = static_cast<unsigned char>(tok[0]);
    if (!(std::isalpha(first) || tok[0] == '_'))
        return false;
    return std::all_of(tok.begin(), tok.end(),
                       [](unsigned char c) { return std::isalnum(c) != 0 || c == '_'; });
}

// Whether a token is a `.net` functions-block name field: an identifier, with or
// without the empty argument list BNG2.pl writes (`rate_fn()`). `=` is not one,
// and neither is `rate_fn()=expr` written without spaces around the separator,
// nor a function taking arguments — which run_network refuses too ("Functions
// cannot contain arguments") — issue #606.
static bool is_function_name_token(const std::string &tok) {
    std::string bare = tok;
    if (bare.size() >= 2 && bare.compare(bare.size() - 2, 2, "()") == 0)
        bare.erase(bare.size() - 2);
    return is_bare_identifier(bare);
}

// ─── UTF-8 ───────────────────────────────────────────────────────────────────
// Refuses a line of a block the loader reads, its comment off, that is not
// UTF-8: its names and expressions reach Python, whose strict decoder raised a
// bare UnicodeDecodeError on them (issue #1653, bngsim/utf8.hpp). Only that
// text does: a comment, a block passed over and an action line do not, and a
// byte in one still loads, as run_network reads it.
static void require_utf8(const std::string &stripped, const char *what) {
    for (size_t i = 0; i < stripped.size();) {
        const size_t n = utf8_char_length(stripped, i);
        if (n == 0) {
            throw std::runtime_error(std::string(what) + " line '" + shown_as_utf8(stripped) +
                                     "' holds the byte 0x" +
                                     hex_byte(static_cast<unsigned char>(stripped[i])) +
                                     ", which is not UTF-8: bngsim reads the names and "
                                     "expressions of a .net file as UTF-8 text, so save the "
                                     "file as UTF-8");
        }
        i += n;
    }
}

// Strip trailing #comment. Returns trimmed content, optionally extracts comment.
static std::string strip_comment(const std::string &line, std::string *comment = nullptr) {
    int depth = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '(')
            ++depth;
        else if (line[i] == ')')
            --depth;
        else if (line[i] == '#' && depth == 0) {
            if (comment)
                *comment = trim(line.substr(i + 1));
            return trim(line.substr(0, i));
        }
    }
    if (comment)
        *comment = "";
    return trim(line);
}

// ─── Block markers ───────────────────────────────────────────────────────────
// A `begin <name>` or `end <name>` line, read as BNG2.pl's readFile reads one
// (Perl2/BNGModel.pm, read_block_array): the comment off, `begin` or `end` as
// the line's first word, case-sensitive, and the name the words after it joined
// by one blank, so `begin<TAB>reactions` and `begin  reactions` open the block
// `begin reactions` does, as they do for run_network. The markers used to be
// found by a search of the raw line for the one spelling with a single blank:
// any other spelling was passed over, and the block it opened loaded as nothing
// (0 reactions, a flat trajectory, no error), and `end reactions` inside a
// trailing comment ended the block, losing that line and every one after it
// (issue #1498).
struct BlockMarker {
    bool is_begin;
    std::string name;
};

static std::optional<BlockMarker> block_marker(const std::string &stripped) {
    // Only a line whose first word is `begin` or `end` is split: this is asked
    // of every data line, which its reader splits once already.
    const auto word = [&](const char *w, size_t n) {
        return stripped.compare(0, n, w) == 0 &&
               (stripped.size() == n || std::isspace(static_cast<unsigned char>(stripped[n])));
    };
    if (!word("begin", 5) && !word("end", 3))
        return std::nullopt;
    const auto tokens = split_ws(stripped);
    if (tokens.empty() || (tokens[0] != "begin" && tokens[0] != "end"))
        return std::nullopt;
    return BlockMarker{tokens[0] == "begin", join_tokens(tokens, 1, tokens.size())};
}

// Inside the reader of `block`: whether the comment-stripped line is its `end`.
// Another block's `end`, or a `begin`, is refused as BNG2.pl refuses it ("end X
// does not match begin Y", "begin block before end of previous block"); the
// line used to be read as data, or the block ended on it.
static bool ends_block(const std::string &stripped, const std::string &block) {
    const auto marker = block_marker(stripped);
    if (!marker)
        return false;
    if (marker->is_begin)
        throw std::runtime_error("'begin " + marker->name + "' before the end of the " + block +
                                 " block ('end " + block + "' is missing)");
    if (marker->name != block)
        throw std::runtime_error("'end " + marker->name + "' does not match 'begin " + block + "'");
    return true;
}

// A block that reaches the end of the file is refused, as BNG2.pl ("begin X has
// no matching end X") and run_network ("Error in end command") refuse it.
static void require_block_end(bool got_end, const std::string &block) {
    if (!got_end)
        throw std::runtime_error("'begin " + block + "' has no matching 'end " + block + "'");
}

// `name(...)`, with the `;` BNG2.pl allows after it (readFile's action pattern,
// `(\w+)\s*\((.*)\);?\s*$`): an action line, as BNG2.pl writes `setOption(...)`,
// `version(...)` and `substanceUnits(...)` at the top of a .net. Read for its
// shape only.
static bool is_action_line(const std::string &stripped) {
    const std::string call = !stripped.empty() && stripped.back() == ';'
                                 ? stripped.substr(0, stripped.size() - 1)
                                 : stripped;
    const auto open = call.find('(');
    if (open == std::string::npos || open == 0 || call.back() != ')')
        return false;
    return is_bare_identifier(trim(call.substr(0, open)));
}

static void skip_block(std::ifstream &file, const std::string &block) {
    std::string line;
    bool got_end = false;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        if (ends_block(strip_comment(line), block)) {
            got_end = true;
            break;
        }
    }
    require_block_end(got_end, block);
}

static std::string directory_of(const std::string &filepath) {
    auto pos = filepath.find_last_of("/\\");
    if (pos == std::string::npos)
        return ".";
    return filepath.substr(0, pos);
}

// ─── Parse blocks ────────────────────────────────────────────────────────────

// `expression`, written for the `what` named `name`, with BNG2.pl's operators
// `**`, `!`, `~` and `~=` as the engine writes them (see bng2_operators.hpp).
static std::string respelled(const std::string &what, const std::string &name,
                             const std::string &expression) {
    try {
        return bng2::respell(expression, bng2::NotAs::kCall);
    } catch (const bng2::OperatorError &e) {
        throw std::runtime_error(what + " '" + name + "': " + e.what());
    }
}

static std::vector<ParsedParam> parse_parameters(std::ifstream &file) {
    std::vector<ParsedParam> params;
    std::string line;
    bool got_end = false;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        std::string stripped = strip_comment(line);
        if (ends_block(stripped, "parameters")) {
            got_end = true;
            break;
        }
        require_utf8(stripped, "parameter");
        auto tokens = split_ws(stripped);
        if (tokens.empty())
            continue;

        // `[<index>] <name> <value>`, with the leading index optional for the
        // same reason as in the species block: `generate_network` writes
        // `1 A0 100` while `writeFile({format=>"net"})` writes `A0 100`.
        // Requiring the index discarded the whole parameters block of an
        // unindexed file silently, so every species IC and rate law that named a
        // parameter then failed to resolve against a block that had simply been
        // thrown away (issue #600).
        size_t field = 0;
        if (is_line_index_token(tokens[0]))
            ++field;
        if (field + 1 >= tokens.size()) {
            throw std::runtime_error("parameter line '" + stripped +
                                     "' has no name and value to read");
        }

        ParsedParam p;
        p.name = tokens[field];

        // Value/expression: join remaining tokens with a space, the way the
        // functions block does. Concatenating them instead deletes whitespace
        // that separates two word characters, so `if(k > 0.1 and thr > 0.5, ...)`
        // reads back as `if(k>0.1andthr>0.5, ...)` and ExprTk evaluates a
        // different, finite value without warning (issue #498).
        std::string value_str = tokens[field + 1];
        for (size_t i = field + 2; i < tokens.size(); ++i)
            value_str += " " + tokens[i];

        p.expression = value_str;
        p.is_expression = false;

        try {
            size_t pos;
            p.value = c_stod(value_str, &pos);
            if (pos < value_str.size()) {
                p.is_expression = true;
            }
        } catch (...) {
            p.is_expression = true;
            p.value = 0.0;
        }
        if (p.is_expression)
            p.expression = respelled("parameter", p.name, p.expression);

        params.push_back(std::move(p));
    }
    require_block_end(got_end, "parameters");

    // A value that is another parameter's name alone is that parameter, also
    // where the name reads as a number. BNG2.pl takes a parameter named `inf`,
    // `nan` or `Infinity` and writes `k2 inf` for one set to it; c_stod, like
    // strtod, reads those words (in any case) as infinity or NaN, so k2 was
    // infinite where BNG2.pl holds the parameter's 5, and `k4 1/k2` a silent 0.
    // The whole block is read first: the name may be declared further down.
    std::unordered_set<std::string> declared;
    for (const auto &p : params)
        declared.insert(p.name);
    // The same under one sign, which c_stod reads too: BNG2.pl writes `k2 -inf`.
    for (auto &p : params) {
        if (p.is_expression)
            continue;
        const std::string &text = p.expression;
        const bool is_signed = text.size() > 1 && (text[0] == '-' || text[0] == '+');
        const std::string named = is_signed ? text.substr(1) : text;
        if (named != p.name && declared.count(named) != 0) {
            p.is_expression = true;
            p.value = 0.0;
        }
    }
    return params;
}

// `param_name_to_idx` and `params` are mutable: an expression-valued initial
// concentration is lifted into a synthetic `_InitialConc<N>` parameter appended
// here, which the caller then feeds to ModelBuilder with the rest (issue #600).
static std::vector<ParsedSpecies>
parse_species(std::ifstream &file, std::unordered_map<std::string, int> &param_name_to_idx,
              std::vector<ParsedParam> &params, const std::string &block) {
    std::vector<ParsedSpecies> species;
    std::string line;
    bool got_end = false;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        std::string stripped = strip_comment(line);
        if (ends_block(stripped, block)) {
            got_end = true;
            break;
        }
        require_utf8(stripped, "species");
        auto tokens = split_ws(stripped);
        if (tokens.empty())
            continue;

        // A species line is `[<index>] <species> [<concentration>]`: the leading
        // index is OPTIONAL. BNG2.pl strips one only when present
        // (Perl2/SpeciesList.pm, `s/^\s*\d+\s+//`, kept with the comment "Can't
        // deprecate this because indices used in NET files"), and BNG2.pl writes
        // both shapes into a .net — `generate_network` emits the indexed form,
        // `writeFile({format=>"net"})` the bare one, and run_network reads
        // either. Requiring three tokens dropped every line of an unindexed
        // block *silently*: with reactions present the model then failed against
        // the wrong block ("reactant species index out of range"), and with none
        // it loaded clean as a zero-species model (issue #600).
        size_t field = 0;
        if (is_line_index_token(tokens[0]))
            ++field;
        if (field >= tokens.size()) {
            // A line carrying only an index has no species pattern to parse. It
            // used to be skipped; a species block must never lose an entry
            // quietly, so say so instead.
            throw std::runtime_error("species line '" + stripped +
                                     "' has an index but no species pattern");
        }
        // Reactions and groups name a species by its index, and the loader
        // reads that index as the species' line. An index that is not its line
        // is refused: run_network places the species at the index it declares,
        // BNG2.pl's readFile at its line (SpeciesList.pm strips the index), so
        // `2 B()` above `1 A()` was read as one of BioNetGen's two readings with
        // no word, and a reaction on species 1 ran on B() (issue #1512). The
        // index is compared as a number, so `01` on the first line is read as
        // both referees read it; an unindexed line keeps its place (#600).
        if (field == 1) {
            const std::string position = std::to_string(species.size() + 1);
            const auto first = tokens[0].find_first_not_of('0');
            const std::string index =
                first == std::string::npos ? std::string("0") : tokens[0].substr(first);
            if (index != position)
                throw std::runtime_error(
                    "species line '" + stripped + "' has index " + tokens[0] + " on the " + block +
                    " block's line " + position +
                    ": reactions and groups name a species by its index, and BioNetGen's "
                    "two readers place a species differently when its index is not its "
                    "line (run_network at its index, BNG2.pl's readFile at its line). "
                    "Number the species 1, 2, 3, ... in the order they are listed, or "
                    "leave the index off");
        }

        ParsedSpecies s;
        s.name = tokens[field++];
        s.fixed = false;
        s.is_param_ref = false;

        // `$` clamp marker may sit at index 0 (`$Sink()`) or right after an
        // `@<compartment>::` prefix (`@CP::$Sink()`). BNG2.pl emits the
        // latter form for cBNGL models — issue #41.
        if (!s.name.empty() && s.name[0] == '$') {
            s.fixed = true;
            s.name = s.name.substr(1);
        } else if (!s.name.empty() && s.name[0] == '@') {
            auto sep = s.name.find("::");
            if (sep != std::string::npos && sep + 2 < s.name.size() && s.name[sep + 2] == '$') {
                s.fixed = true;
                s.name.erase(sep + 2, 1);
            }
        }

        // Concentration: number or parameter name. It is the remainder of the
        // line, joined with single spaces the way the parameters block joins its
        // value tokens (issue #498), so a spaced expression stays one string
        // rather than having everything past the first token dropped.
        std::string conc_str;
        for (size_t i = field; i < tokens.size(); ++i) {
            if (!conc_str.empty())
                conc_str += " ";
            conc_str += tokens[i];
        }
        if (conc_str.empty()) {
            // `<species>` with no concentration column. BNG2.pl reads a
            // concentration only when text remains on the line, so an omitted
            // one is zero rather than an error.
            s.concentration = 0.0;
            species.push_back(std::move(s));
            continue;
        }
        const bool conc_signed = conc_str.size() > 1 && (conc_str[0] == '-' || conc_str[0] == '+');
        if (param_name_to_idx.count(conc_signed ? conc_str.substr(1) : conc_str) != 0) {
            // A declared parameter's name is that parameter, before it is tried
            // as a number: `2 B() inf` beside a parameter named `inf` seeds its
            // value, as BNG2.pl does, not the infinity c_stod reads the word as.
            // Under a sign (`-inf`) it is an expression, lifted below.
            s.is_param_ref = true;
            s.param_ref_name = conc_str;
        } else {
            try {
                size_t pos;
                s.concentration = c_stod(conc_str, &pos);
                if (pos < conc_str.size()) {
                    s.is_param_ref = true;
                    s.param_ref_name = conc_str;
                }
            } catch (...) {
                s.is_param_ref = true;
                s.param_ref_name = conc_str;
            }
        }

        if (s.is_param_ref) {
            auto it = param_name_to_idx.find(conc_str);
            if (it == param_name_to_idx.end() && !is_bare_identifier(conc_str)) {
                // An IC that is neither a number nor a name is an expression,
                // and run_network evaluates one: `1 A() 2*A0` seeds 200. Lift it
                // into a synthetic parameter exactly the way BNG2.pl's own
                // generate_network lifts a BNGL seed-species expression — it
                // writes `_InitialConc<N>` into the parameters block and the
                // name into the species column — and point the species at that.
                // The parameters block already compiles expressions through
                // ExprTk, re-resolves the species IC from the evaluated value
                // (issue #79), seeds forward sensitivities from the reference,
                // and since issue #602 refuses an expression naming a symbol the
                // model never declares, so a typo inside one stays loud rather
                // than seeding a silent zero (issue #571).
                int n = 1;
                std::string synthetic;
                do {
                    synthetic = "_InitialConc" + std::to_string(n++);
                } while (param_name_to_idx.count(synthetic) != 0);

                ParsedParam lifted;
                lifted.name = synthetic;
                lifted.expression =
                    respelled("the initial concentration of species", s.name, conc_str);
                lifted.is_expression = true;
                lifted.value = 0.0; // seed; build() evaluates and re-resolves
                param_name_to_idx[synthetic] = static_cast<int>(params.size());
                params.push_back(std::move(lifted));

                s.param_ref_name = synthetic;
                s.concentration = 0.0;
                species.push_back(std::move(s));
                continue;
            }
            if (it == param_name_to_idx.end()) {
                // A non-numeric IC token that names no declared parameter is
                // unresolvable: a typo, a parameter declared after the species
                // block, or an arithmetic IC such as `2*A0` (std::stod above
                // stops at `2`, so the whole token becomes the lookup key and
                // misses). Defaulting to 0.0 turns a real initial condition
                // into a silently wrong trajectory, so refuse it here the way
                // an unknown rate-law parameter and an out-of-range observable
                // index already fail loudly (issue #571).
                throw std::runtime_error("species '" + s.name + "' initial concentration '" +
                                         conc_str +
                                         "' is neither a number nor a declared parameter");
            }
            s.concentration = params[it->second].value;
        }

        species.push_back(std::move(s));
    }
    require_block_end(got_end, block);
    return species;
}

// A parameter is a constant: BNG2.pl refuses a parameter expression that names
// an observable or a function ("Parameter 'Atot' is referenced but not
// defined"). bngsim compiled one, because the evaluator's symbol table holds
// observables and function slots too, and evaluated it once at build, before
// any of them had a value, so it loaded as 0.0 and a reaction whose rate it was
// never fired (issue #844). #602 refuses a symbol the model never declares; an
// observable or a function is declared, so it passed. Refuse it here, naming
// the parameter and the symbol. A name that is also a parameter is left to
// ModelBuilder::build(): that is the SBML assignment-rule shape after `.net`
// conversion, a parameter row shadowed by a same-named function (#266). The slot
// belongs to the function, which rewrites it every step, so build() refuses a
// parameter that reads it, as it refuses one that calls time().
void refuse_parameters_that_read_state(const std::vector<ParsedParam> &params,
                                       const std::vector<ParsedFunction> &functions,
                                       const std::vector<ParsedObservable> &observables) {
    std::unordered_set<std::string> param_names;
    for (const auto &p : params)
        param_names.insert(p.name);
    std::unordered_map<std::string, const char *> state;
    for (const auto &o : observables)
        if (!param_names.count(o.name))
            state.emplace(o.name, "observable");
    for (const auto &f : functions)
        if (!param_names.count(f.name))
            state.emplace(f.name, "function");
    if (state.empty())
        return;

    for (const auto &p : params) {
        if (!p.is_expression)
            continue;
        const std::string &e = p.expression;
        for (size_t i = 0; i < e.size();) {
            const unsigned char c = static_cast<unsigned char>(e[i]);
            // An identifier starts with a letter or '_' not preceded by a word
            // character or '.', so the exponent of `1e5` or `2.5E-3` is skipped.
            const bool starts = (std::isalpha(c) || c == '_') &&
                                (i == 0 || !(std::isalnum(static_cast<unsigned char>(e[i - 1])) ||
                                             e[i - 1] == '_' || e[i - 1] == '.'));
            if (!starts) {
                ++i;
                continue;
            }
            size_t j = i;
            while (j < e.size() && (std::isalnum(static_cast<unsigned char>(e[j])) || e[j] == '_'))
                ++j;
            const std::string name = e.substr(i, j - i);
            auto it = state.find(name);
            if (it != state.end()) {
                throw std::runtime_error(
                    "parameter '" + p.name + "' = " + e + " reads the " + it->second + " '" + name +
                    "', but a parameter is a constant: it is evaluated once, before any "
                    "observable or function has a value, and would silently be 0. BioNetGen "
                    "refuses the same model. Write the state-dependent quantity as a function "
                    "and use that function as the rate law.");
            }
            i = j;
        }
    }
}

static std::vector<ParsedFunction> parse_functions(std::ifstream &file) {
    std::vector<ParsedFunction> functions;
    std::string line;
    bool got_end = false;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        std::string stripped = strip_comment(line);
        if (ends_block(stripped, "functions")) {
            got_end = true;
            break;
        }
        require_utf8(stripped, "functions");
        auto tokens = split_ws(stripped);
        if (tokens.empty())
            continue;

        // `<index> <name>() <expression>`, and unlike the species, parameters
        // and groups blocks the leading index is NOT optional here: run_network
        // refuses a functions line written without one (`ERROR: Found invalid
        // line "rate_fn()" while reading functions block`). That refusal covers
        // the `name() = expression` form `writeFile({format=>"net"})` writes, so
        // BNG's own writer emits a functions block no BNG reader accepts.
        // Requiring three tokens dropped the unindexed line silently, and taking
        // the name from a fixed second field read the `=` as the name — a
        // function literally called `=`, carrying the right expression under the
        // wrong name. Either way the load then died against the *wrong* block
        // ("reaction 0 (Elementary) references unknown parameter 'rate_fn'"),
        // blaming a reaction that was never at fault (issue #606).
        if (!is_line_index_token(tokens[0])) {
            throw std::runtime_error("functions line '" + stripped +
                                     "' needs a leading index: a .net functions line is "
                                     "'<index> <name>() <expression>'");
        }
        if (tokens.size() < 2) {
            throw std::runtime_error("functions line '" + stripped +
                                     "' has an index but no function name");
        }
        if (!is_function_name_token(tokens[1])) {
            throw std::runtime_error("functions line '" + stripped + "' has '" + tokens[1] +
                                     "' where a function name belongs");
        }
        if (tokens.size() < 3) {
            throw std::runtime_error("functions line '" + stripped +
                                     "' has an index and a name but no expression");
        }
        if (tokens[2][0] == '=') {
            // An index in front of the `writeFile` shape. run_network reads the
            // `=` as the whole expression and refuses it (muParser: "Unexpected
            // operator \"=\" found at position 0"); here it survived as the
            // expression's first character and reached ExprTk, which failed with
            // ERR248 rather than naming the line it came from (issue #606).
            throw std::runtime_error("functions line '" + stripped +
                                     "' separates its name and expression with '=', "
                                     "which is BNGL's form and not a .net's");
        }

        ParsedFunction func;
        func.name = tokens[1];
        auto paren = func.name.find('(');
        if (paren != std::string::npos)
            func.name = func.name.substr(0, paren);

        func.expression = tokens[2];
        for (size_t i = 3; i < tokens.size(); ++i)
            func.expression += " " + tokens[i];
        func.expression = respelled("function", func.name, func.expression);

        functions.push_back(std::move(func));
    }
    require_block_end(got_end, "functions");
    return functions;
}

// A reaction line is `<index> <reactants> <products> <rate law>`, and only a
// Sat, Hill or MM rate law runs past one token, on its constants. run_network
// refuses anything after the rate law ("Undefined rateLaw type", or for MM
// "Incorrect number of rate constants"); this loader
// read the line and dropped the rest, so `1 1 2 k delay=tau` loaded as an
// undelayed reaction and `MM kcat Km delay=tau` as plain MM (issue #1231).
static std::runtime_error tokens_after_rate_law(const std::string &line,
                                                const std::vector<std::string> &tokens,
                                                size_t first) {
    return std::runtime_error("reaction line '" + line + "' has '" +
                              join_tokens(tokens, first, tokens.size()) + "' after its rate law '" +
                              join_tokens(tokens, 3, first) +
                              "'; bngsim reads nothing after a rate law, so a per-reaction "
                              "modifier such as a delay is not supported");
}

// Takes the stat factor BNG2.pl writes ahead of a rate law (`0.5*kp2`,
// `2*MM kcat Km`) off the front of `token` and returns it; 1 when there is none.
// BNG2.pl writes the factor ahead of the type keyword for every type, and
// run_network reads it there whatever follows (Network3's read_Rxn_array runs
// `sscanf("%lf*%s")` on the token before matching the type), so `2*MM` is MM
// times 2, not a rate constant named `MM` (issue #1230).
static double take_stat_factor(std::string &token, const std::string &line) {
    const auto star = token.find('*');
    if (star == std::string::npos)
        return 1.0;
    // A stat factor is a number and nothing else: `2k*kf` and `nan*kf` used to
    // read as 2 and NaN times kf, because stod stops at the first character it
    // cannot use and accepts "nan". Anything else stays one name, which build()
    // refuses unless the model declares it (issue #803).
    const std::string prefix = token.substr(0, star);
    double factor = 0.0;
    try {
        size_t used = 0;
        factor = c_stod(prefix, &used);
        if (used != prefix.size() || !std::isfinite(factor))
            return 1.0;
    } catch (...) {
        return 1.0; // Not coeff*name, treat as plain name
    }
    // stod also takes a sign and C99 hex, so `-1*kf`, `0*kf` and `0x10*kf` read
    // as a factor of -1, 0 and 16: a reaction run backwards (a negative SSA
    // propensity), one that never fires, and a hex literal BNG2.pl never writes.
    // A statistical or unit-conversion factor is a positive decimal number.
    if (factor <= 0.0 || prefix.find_first_of("xXpP") != std::string::npos) {
        throw std::runtime_error("reaction line '" + line + "' has stat factor '" + prefix +
                                 "'; a stat factor must be a positive decimal number");
    }
    token.erase(0, star + 1);
    return factor;
}

// The species indices of a reaction line's reactant or product field. `0` is
// the null species and is left out, as run_network reads it. Anything else that
// is not a positive integer is refused by name: `-3` used to be filtered out
// with the 0, so `C -> B` loaded as `0 -> B` with no error where run_network
// refuses the file (issue #1498), and a token that was no number died inside
// std::stoi with no word of where.
static std::vector<int> species_indices(const std::string &field, const char *side,
                                        const std::string &line) {
    std::vector<int> out;
    for (const auto &tok : split(field, ',')) {
        // `+2` is species 2 to BNG2.pl and run_network, as it was here.
        const std::string digits = tok.size() > 1 && tok[0] == '+' ? tok.substr(1) : tok;
        if (!is_line_index_token(digits) || digits.size() > 9) {
            throw std::runtime_error("reaction line '" + line + "' names " + side + " species '" +
                                     tok +
                                     "', which is not a species index (1 or more, or 0 for none)");
        }
        const int idx = std::stoi(digits);
        if (idx > 0)
            out.push_back(idx);
    }
    return out;
}

static std::vector<ParsedReaction> parse_reactions(std::ifstream &file) {
    std::vector<ParsedReaction> reactions;
    std::string line;
    bool got_end = false;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        std::string comment;
        std::string stripped = strip_comment(line, &comment);
        if (ends_block(stripped, "reactions")) {
            got_end = true;
            break;
        }
        require_utf8(stripped, "reaction");
        auto tokens = split_ws(stripped);
        if (tokens.empty())
            continue;
        if (tokens.size() < 4) {
            // Unlike the other blocks, a reaction line's index is NOT optional:
            // the line is `<index> <reactants> <products> <rate law>`, and
            // run_network refuses a reactions block written without it
            // ("Reaction list not read because of errors. ERROR: No reactions
            // in the network."). So a short line is malformed rather than
            // something to pass over — and passing over it built a model with
            // no reactions at all, which loaded clean and integrated a flat
            // trajectory while reporting success (issue #600).
            throw std::runtime_error("reaction line '" + stripped +
                                     "' needs an index, reactants, products and a rate law");
        }

        ParsedReaction rxn;
        rxn.comment = comment;
        rxn.stat_factor = 1.0;

        // Reactants and products: comma-separated species indices, 0 = null.
        rxn.reactant_indices_1based = species_indices(tokens[1], "reactant", stripped);
        rxn.product_indices_1based = species_indices(tokens[2], "product", stripped);

        // Rate law. The stat factor comes off the first token before the type
        // is matched, as run_network reads it: `2*MM kcat Km` is MM times 2,
        // which BNG2.pl writes for a substrate with equivalent sites and this
        // loader used to refuse, first at build as an unknown parameter `MM`
        // and then by name (issue #1230).
        std::string rate_token = tokens[3];
        rxn.stat_factor = take_stat_factor(rate_token, stripped);

        // A rate law of one token is a rate constant or function whatever it is
        // called, as run_network reads it, so `Sat` or `Hill` alone (or `2*Sat`,
        // once its factor is off) names a parameter, as `MM` or `Ele` alone does,
        // rather than a Sat or Hill law with no constants.
        if ((rate_token == "Sat" || rate_token == "Hill") && tokens.size() > 4) {
            rxn.type = RateLawType::Functional;
            rxn.legacy_rate_law_type = rate_token;
            for (size_t i = 4; i < tokens.size(); ++i) {
                // Each constant is a parameter name; run_network looks every
                // one up ("Undefined rate constant"). The counts are checked in
                // rewrite_legacy_sat_hill_rate_laws, but Sat takes one constant
                // per reactant, so with two reactants `Sat k Km 2` loaded with
                // a literal 2 and `Sat k Km delay=tau` reached ExprTk (#1231).
                if (!is_bare_identifier(tokens[i]))
                    throw std::runtime_error(
                        "reaction line '" + stripped + "' gives its " + rate_token +
                        " rate law the constant '" + tokens[i] +
                        "', which is not a parameter name; bngsim reads nothing after a "
                        "rate law's constants, so a per-reaction modifier such as a delay "
                        "is not supported");
                rxn.legacy_rate_law_constants.push_back(tokens[i]);
            }

        } else if (rate_token == "MM" && tokens.size() >= 5) {
            // `MM kcat Km`; run_network refuses any other count of constants. A
            // lone `MM kcat` used to fall through to the elementary branch as a
            // rate constant named MM, refused at build as an unknown parameter.
            if (tokens.size() == 5)
                throw std::runtime_error("reaction line '" + stripped +
                                         "' gives MM one constant; an MM rate law takes "
                                         "two constants, 'MM kcat Km'");
            if (tokens.size() > 6)
                throw tokens_after_rate_law(stripped, tokens, 6);
            rxn.type = RateLawType::MichaelisMenten;
            rxn.mm_kcat_name = tokens[4];
            rxn.mm_km_name = tokens[5];

        } else {
            // Elementary or Functional: the rate constant's or function's name,
            // with its stat factor already taken off.
            if (rate_token.empty()) {
                // `0.5*` — a stat factor and nothing to multiply. ModelBuilder's
                // validation passes an empty rate name over, so this loaded as a
                // reaction that never fires (issue #803).
                throw std::runtime_error("reaction line '" + stripped +
                                         "' has a stat factor but no rate constant");
            }
            if (tokens.size() > 4) {
                // run_network reads more than one rate-law token as a type
                // keyword and its constants. One of its forms reaches this
                // branch. It used to be refused at build, as an unknown
                // parameter named after the keyword, or, in a model that
                // declared a parameter of that name, loaded at it with the
                // constants dropped.
                if (rate_token == "Ele")
                    throw std::runtime_error(
                        "reaction line '" + stripped +
                        "' spells out the Ele rate-law type, which BNG2.pl does not write; "
                        "bngsim reads an elementary rate law as its rate constant alone, "
                        "e.g. 'k' or '2*k'");
                throw tokens_after_rate_law(stripped, tokens, 4);
            }
            rxn.type = RateLawType::Elementary;
            rxn.rate_law_name = rate_token;
        }

        reactions.push_back(std::move(rxn));
    }
    require_block_end(got_end, "reactions");
    return reactions;
}

static std::vector<ParsedObservable> parse_groups(std::ifstream &file) {
    std::vector<ParsedObservable> observables;
    std::string line;
    bool got_end = false;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        std::string stripped = strip_comment(line);
        if (ends_block(stripped, "groups")) {
            got_end = true;
            break;
        }
        require_utf8(stripped, "group");
        auto tokens = split_ws(stripped);
        if (tokens.empty())
            continue;

        // `[<index>] <name> [<entries>]` — the leading index is optional here
        // too, and run_network reads an unindexed groups block ("Read 1
        // group(s)"). Taking the name from a fixed second field read the
        // *entry* as the name, so `Atot 1` became an observable called "1" with
        // no entries, and the load died on a duplicate-symbol error that blamed
        // the .net for names it did not contain (issue #600).
        size_t field = 0;
        if (is_line_index_token(tokens[0]))
            ++field;
        if (field >= tokens.size()) {
            throw std::runtime_error("group line '" + stripped +
                                     "' has an index but no observable name");
        }

        ParsedObservable obs;
        obs.name = tokens[field++];

        // Entries: comma-separated, possibly spread across tokens. They are
        // optional — BNG2.pl writes a bare `<index> <name>` for an observable
        // whose pattern matches no species in the network.
        if (field < tokens.size()) {
            std::string entries_str = tokens[field];
            for (size_t i = field + 1; i < tokens.size(); ++i)
                entries_str += tokens[i];

            for (const auto &es : split(entries_str, ',')) {
                double factor = 1.0;
                int sp_idx_1based = 0;
                auto star = es.find('*');
                if (star != std::string::npos) {
                    // All of it a number: stod stops at what it cannot read, so
                    // `1/2*1` read a factor of 1 with nothing said (#1235's
                    // mechanism, with the locale out of it).
                    const std::string text = es.substr(0, star);
                    size_t used = 0;
                    factor = c_stod(text, &used);
                    if (used != text.size() || !std::isfinite(factor)) {
                        throw std::runtime_error("group '" + obs.name + "' has entry '" + es +
                                                 "', whose factor '" + text + "' is not a number");
                    }
                    sp_idx_1based = std::stoi(es.substr(star + 1));
                } else {
                    sp_idx_1based = std::stoi(es);
                }
                obs.entries.emplace_back(sp_idx_1based, factor);
            }
        }

        observables.push_back(std::move(obs));
    }
    require_block_end(got_end, "groups");
    return observables;
}

// ─── tfun expression parsing helper ──────────────────────────────────────────
// Supports both file-based and inline tfun syntax used by BioNetGen.
//
// Supported patterns in .net functions block:
//   File-based:  tfun('file.tfun')
//                tfun('file.tfun', index)
//                tfun('file.tfun', index, method=>"step")
//   Inline:      tfun([x0,x1,...], [y0,y1,...], index)
//                tfun([x0,x1,...], [y0,y1,...], index, method=>"step")

struct TfunSpec {
    std::string filename; // non-empty for file-based
    std::string index_name;
    std::string method; // "linear" (default) or "step"
    // Inline data (populated when filename is empty)
    std::vector<double> xs;
    std::vector<double> ys;
    bool is_inline = false;
};

// Parse a bracket-delimited array: [1,2,3,4] → vector<double>
static std::vector<double> parse_bracket_array(const std::string &expr, size_t &pos) {
    std::vector<double> vals;
    if (pos >= expr.size() || expr[pos] != '[')
        return vals;
    ++pos; // skip '['
    while (pos < expr.size() && expr[pos] != ']') {
        // Skip whitespace
        while (pos < expr.size() && (expr[pos] == ' ' || expr[pos] == '\t'))
            ++pos;
        if (pos >= expr.size() || expr[pos] == ']')
            break;
        // Read number
        size_t num_start = pos;
        while (pos < expr.size() && expr[pos] != ',' && expr[pos] != ']' && expr[pos] != ' ')
            ++pos;
        std::string num_str = expr.substr(num_start, pos - num_start);
        if (!num_str.empty()) {
            double v = 0.0;
            size_t used = 0;
            try {
                v = c_stod(num_str, &used);
            } catch (...) {
                break;
            }
            // A value stod read only the front of (`1/2` read 1) is refused, not
            // truncated with nothing said (#1235's mechanism).
            if (used != num_str.size()) {
                throw std::runtime_error("table function '" + expr + "' has value '" + num_str +
                                         "', which is not a number");
            }
            vals.push_back(v);
        }
        // Skip comma
        if (pos < expr.size() && expr[pos] == ',')
            ++pos;
    }
    if (pos < expr.size() && expr[pos] == ']')
        ++pos; // skip ']'
    return vals;
}

// Parse method=>"..." option from remaining expression
static std::string parse_method_option(const std::string &expr, size_t pos) {
    auto mpos = expr.find("method", pos);
    if (mpos == std::string::npos)
        return "linear";
    auto arrow = expr.find("=>", mpos);
    if (arrow == std::string::npos)
        return "linear";
    auto q1 = expr.find_first_of("'\"", arrow + 2);
    if (q1 == std::string::npos)
        return "linear";
    char quote = expr[q1];
    auto q2 = expr.find(quote, q1 + 1);
    if (q2 == std::string::npos)
        return "linear";
    return expr.substr(q1 + 1, q2 - q1 - 1);
}

// Find the matching ')' for the '(' at expr[open_pos]. Returns std::string::npos
// if the parens are unbalanced.
static size_t find_matching_close_paren(const std::string &expr, size_t open_pos) {
    size_t depth = 1;
    for (size_t i = open_pos + 1; i < expr.size(); ++i) {
        if (expr[i] == '(')
            ++depth;
        else if (expr[i] == ')') {
            if (--depth == 0)
                return i;
        }
    }
    return std::string::npos;
}

// The index argument at `p`, which is left past it: a name, with the "()" of a
// call when the model wrote one (`Atot()`, `time()`). BioNetGen keeps a tfun's
// index as written and puts it in the .net so, and register_table_function_
// strips the "()" as it does for add_table_function. Read up to the first
// parenthesis, `Atot()` was `Atot(`, and the load failed with "index variable
// 'Atot(' not found".
static std::string read_tfun_index(const std::string &expr, size_t &p) {
    const size_t start = p;
    while (p < expr.size() && expr[p] != ',' && expr[p] != ')' && expr[p] != ' ' &&
           expr[p] != '\t') {
        if (expr[p] == '(') {
            const size_t close = find_matching_close_paren(expr, p);
            if (close == std::string::npos)
                break; // unbalanced: the name is what precedes it
            const std::string name = expr.substr(start, p - start);
            const bool empty_call =
                expr.find_first_not_of(" \t", p + 1) == close; // `k()` or `k( )`
            const std::string call = expr.substr(start, close + 1 - start);
            p = close + 1;
            return empty_call ? name + "()" : call;
        }
        ++p;
    }
    return expr.substr(start, p - start);
}

// The index read at `start`, ending at `p`, must be the whole argument: one
// name. BioNetGen 2.9.5 copies a tfun's index into the .net as the model wrote
// it, and `time + 1` was read as `time` (and `k + time` as `k`) with nothing
// said, since the index stops at a blank (issue #1674 review).
static void require_one_name_index(const std::string &expr, size_t start, size_t p) {
    size_t next = expr.find_first_not_of(" \t", p);
    if (next != std::string::npos && expr[next] == '(') {
        // `time ()`: a call written with a blank, still one name.
        const size_t close = expr.find_first_not_of(" \t", next + 1);
        if (close != std::string::npos && expr[close] == ')')
            next = expr.find_first_not_of(" \t", close + 1);
    }
    if (next == std::string::npos || expr[next] == ',' || expr[next] == ')')
        return;
    size_t end = expr.find_first_of(",)", next);
    if (end == std::string::npos)
        end = expr.size();
    const size_t last = expr.find_last_not_of(" \t", end - 1);
    throw std::runtime_error("tfun index '" + expr.substr(start, last + 1 - start) +
                             "' is not one name. A table is indexed by time, a parameter, an "
                             "observable or a function: define a function for the expression and "
                             "index the table by it.");
}

// Whether the argument at `pos` is the method option, `method=>"step"`. An index
// whose name begins with "method" (`method_k`) was taken for the option by its
// first six letters, and the table was read over the clock with nothing said.
static bool is_method_option(const std::string &expr, size_t pos) {
    if (expr.compare(pos, 6, "method") != 0)
        return false;
    const size_t next = expr.find_first_not_of(" \t", pos + 6);
    return next != std::string::npos && expr.compare(next, 2, "=>") == 0;
}

static bool parse_tfun_expression(const std::string &expr, TfunSpec &spec) {
    auto pos = expr.find("tfun(");
    if (pos == std::string::npos)
        return false;

    size_t start = pos + 5; // after "tfun("

    // Skip whitespace
    while (start < expr.size() && (expr[start] == ' ' || expr[start] == '\t'))
        ++start;

    if (start >= expr.size())
        return false;

    // ── Inline mode: tfun([x,...], [y,...], index) ───────────────────────
    if (expr[start] == '[') {
        spec.is_inline = true;
        size_t p = start;
        spec.xs = parse_bracket_array(expr, p);
        // Skip comma + whitespace
        while (p < expr.size() && (expr[p] == ',' || expr[p] == ' ' || expr[p] == '\t'))
            ++p;
        spec.ys = parse_bracket_array(expr, p);
        // Skip comma + whitespace to get index name
        while (p < expr.size() && (expr[p] == ',' || expr[p] == ' ' || expr[p] == '\t'))
            ++p;
        const size_t index_start = p;
        const std::string index = read_tfun_index(expr, p);
        if (!index.empty())
            require_one_name_index(expr, index_start, p);
        spec.index_name = index.empty() ? "time" : index;
        spec.method = parse_method_option(expr, p);
        spec.filename = "";
        return !spec.xs.empty() && !spec.ys.empty();
    }

    // ── File-based mode: tfun('file.tfun', index) ────────────────────────
    auto q1 = expr.find_first_of("'\"", start);
    if (q1 == std::string::npos)
        return false;
    char quote = expr[q1];
    auto q2 = expr.find(quote, q1 + 1);
    if (q2 == std::string::npos)
        return false;

    spec.is_inline = false;
    spec.filename = expr.substr(q1 + 1, q2 - q1 - 1);
    spec.index_name = "time";
    spec.method = "linear";

    auto after_filename = expr.find_first_not_of(" \t", q2 + 1);
    if (after_filename != std::string::npos && expr[after_filename] == ',') {
        auto idx_start = expr.find_first_not_of(" \t", after_filename + 1);
        if (idx_start != std::string::npos) {
            // Check if next token is method=> or an index name
            if (is_method_option(expr, idx_start)) {
                spec.method = parse_method_option(expr, idx_start);
            } else {
                size_t idx_end = idx_start;
                spec.index_name = read_tfun_index(expr, idx_end);
                require_one_name_index(expr, idx_start, idx_end);
                // Check for method after index
                spec.method = parse_method_option(expr, idx_end);
            }
        }
    }

    return true;
}

// Located tfun(...) call inside a larger function expression.
struct TfunCallLocation {
    size_t start; // index of 't' in "tfun("
    size_t end;   // one past the matching ')'
    TfunSpec spec;
};

// Find the next "tfun(" token starting at or after `pos`. The token must be a
// whole identifier (not part of a longer name like `mytfun(`).
static size_t find_next_tfun_token(const std::string &expr, size_t pos) {
    while (pos < expr.size()) {
        auto p = expr.find("tfun(", pos);
        if (p == std::string::npos)
            return std::string::npos;
        if (p == 0) {
            return p;
        }
        char prev = expr[p - 1];
        if (!(std::isalnum(static_cast<unsigned char>(prev)) || prev == '_'))
            return p;
        pos = p + 1;
    }
    return std::string::npos;
}

// Locate and parse every tfun(...) call inside `expr`. Caller decides whether
// to treat the result as a whole-body tfun (legacy path) or a set of embedded
// calls that require expression rewriting.
static std::vector<TfunCallLocation> find_all_tfun_calls(const std::string &expr) {
    std::vector<TfunCallLocation> out;
    size_t cursor = 0;
    while (cursor < expr.size()) {
        size_t start = find_next_tfun_token(expr, cursor);
        if (start == std::string::npos)
            break;
        size_t open_paren = start + 4; // points at '('
        size_t close_paren = find_matching_close_paren(expr, open_paren);
        if (close_paren == std::string::npos)
            break; // malformed — let downstream surface the error
        TfunCallLocation loc;
        loc.start = start;
        loc.end = close_paren + 1;
        std::string call_substr = expr.substr(start, loc.end - start);
        if (!parse_tfun_expression(call_substr, loc.spec))
            break; // can't parse — bail out so caller falls back gracefully
        out.push_back(std::move(loc));
        cursor = loc.end;
    }
    return out;
}

// True iff `expr`, modulo surrounding whitespace, is exactly a single tfun(...) call.
// Used to preserve the legacy "table function adopts the BNG function name" naming
// convention for backward compatibility (table_function_names asserts in tests).
static bool is_whole_body_tfun(const std::string &expr) {
    auto first = expr.find_first_not_of(" \t");
    auto last = expr.find_last_not_of(" \t");
    if (first == std::string::npos)
        return false;
    if (expr.compare(first, 5, "tfun(") != 0)
        return false;
    size_t close_paren = find_matching_close_paren(expr, first + 4);
    if (close_paren == std::string::npos)
        return false;
    return close_paren == last;
}

// The loader's own reading of one functions line's tfun(...) calls, as a step
// on its own so `bngsim._net_reader` — which parses the .net in Python and
// builds through the same ModelBuilder — can take the same answer from the same
// spec parse instead of growing a second one (issue #597).
//
// Two shapes, and the naming convention distinguishes them:
// (a) Whole-body tfun (legacy): the expression IS a tfun(...) call, and the
//     table adopts the BNG function's name. The expression is returned
//     unchanged; ModelBuilder::build() rewrites it to "tfun_<name>()" once the
//     table is loaded.
// (b) Embedded tfun (wrapper-form or multi-tfun): the expression CONTAINS one
//     or more tfun(...) calls inside arithmetic. Each becomes a synthetic
//     anonymous table named "<func>__tfun<k>", and the expression comes back
//     with each call replaced by "tfun_<func>__tfun<k>()" so ExprTk sees a
//     zero-arg call with the wrapping arithmetic preserved.
NetFunctionTables net_function_tables(const std::string &func_name, const std::string &expression) {
    NetFunctionTables out;
    out.expression = expression;

    auto emit = [&out](const std::string &name, const std::string &header_name,
                       const TfunSpec &spec) {
        NetTableFunction table;
        table.name = name;
        table.header_name = header_name;
        table.index_name = spec.index_name;
        table.method = spec.method;
        table.is_inline = spec.is_inline;
        if (spec.is_inline) {
            table.xs = spec.xs;
            table.ys = spec.ys;
        } else {
            table.filepath = spec.filename;
        }
        out.tables.push_back(std::move(table));
    };

    if (is_whole_body_tfun(expression)) {
        TfunSpec spec;
        if (parse_tfun_expression(expression, spec)) {
            emit(func_name, /*header_name=*/"", spec);
            return out;
        }
    }

    auto calls = find_all_tfun_calls(expression);
    if (calls.empty())
        return out;

    std::string rewritten;
    rewritten.reserve(expression.size());
    size_t cursor = 0;
    for (size_t k = 0; k < calls.size(); ++k) {
        const auto &call = calls[k];
        rewritten.append(expression, cursor, call.start - cursor);
        std::string synth_name = func_name + "__tfun" + std::to_string(k);
        rewritten += "tfun_";
        rewritten += synth_name;
        rewritten += "()";
        cursor = call.end;
        // The .tfun file still labels its value column by the name the modeller
        // wrote, so a synthetic table validates its header against that.
        emit(synth_name, /*header_name=*/call.spec.is_inline ? "" : func_name, call.spec);
    }
    rewritten.append(expression, cursor, std::string::npos);
    out.expression = std::move(rewritten);
    return out;
}

// ─── Legacy Sat/Hill .net canonicalization ──────────────────────────────────

static std::string unique_name(const std::string &base, std::unordered_set<std::string> &used) {
    std::string name = base;
    int suffix = 1;
    while (used.find(name) != used.end()) {
        name = base + "_" + std::to_string(suffix++);
    }
    used.insert(name);
    return name;
}

static std::string make_single_species_observable(int reaction_index, int species_index_1based,
                                                  int reactant_position_1based,
                                                  std::vector<ParsedObservable> &observables,
                                                  std::unordered_set<std::string> &used_obs_names) {
    std::string base = "__bngsim_net_rewrite_obs_r" + std::to_string(reaction_index) + "_" +
                       std::to_string(reactant_position_1based);
    std::string obs_name = unique_name(base, used_obs_names);

    ParsedObservable obs;
    obs.name = obs_name;
    obs.entries.emplace_back(species_index_1based, 1.0);
    observables.push_back(std::move(obs));
    return obs_name;
}

static std::string parenthesize_sum(const std::string &lhs, const std::string &rhs) {
    return "(" + lhs + " + " + rhs + ")";
}

static std::string parenthesize_product(const std::vector<std::string> &terms) {
    if (terms.empty())
        return "1";
    if (terms.size() == 1)
        return terms[0];

    std::string expr = "(";
    for (size_t i = 0; i < terms.size(); ++i) {
        if (i > 0)
            expr += " * ";
        expr += terms[i];
    }
    expr += ")";
    return expr;
}

static std::vector<std::string> rewrite_legacy_sat_hill_rate_laws(
    std::vector<ParsedReaction> &reactions, const std::vector<ParsedParam> &params,
    std::vector<ParsedFunction> &functions, std::vector<ParsedObservable> &observables) {
    std::unordered_set<std::string> used_function_names;
    for (const auto &func : functions)
        used_function_names.insert(func.name);
    for (const auto &param : params)
        used_function_names.insert(param.name);

    std::unordered_set<std::string> used_observable_names;
    for (const auto &obs : observables)
        used_observable_names.insert(obs.name);
    for (const auto &param : params)
        used_observable_names.insert(param.name);
    for (const auto &func : functions)
        used_observable_names.insert(func.name);

    int sat_count = 0;
    int hill_count = 0;

    for (int i = 0; i < static_cast<int>(reactions.size()); ++i) {
        auto &rxn = reactions[i];
        if (rxn.legacy_rate_law_type.empty())
            continue;

        const int reaction_index = i + 1;
        // The rewrite reads reactant POSITIONS, as BNG2.pl and run_network do,
        // so a repeated reactant (`1 1,1 2 0.5*Sat kcat Km`, which BNG2.pl
        // writes for A() + A() -> B() Sat(kcat,Km)) is exact: the Functional
        // reaction multiplies f by every reactant position (the falling
        // factorial for SSA), as Network3's rxn_rate multiplies the law by
        // x_i at each position i at or past the saturation constants (#1527).
        const std::vector<int> &reactants = rxn.reactant_indices_1based;

        ParsedFunction func;
        func.name = unique_name("__bngsim_net_rewrite_" + rxn.legacy_rate_law_type + "_" +
                                    std::to_string(reaction_index),
                                used_function_names);

        if (rxn.legacy_rate_law_type == "Sat") {
            ++sat_count;
            if (rxn.legacy_rate_law_constants.size() < 2) {
                throw std::runtime_error(
                    "Saturation type .net rate laws require at least 2 rate constants "
                    "('Sat k K') in reaction " +
                    std::to_string(reaction_index));
            }
            const int n_saturation_constants =
                static_cast<int>(rxn.legacy_rate_law_constants.size()) - 1;
            if (reactants.empty()) {
                throw std::runtime_error("Legacy Sat .net rate law requires at least one "
                                         "reactant in reaction " +
                                         std::to_string(reaction_index));
            }
            if (n_saturation_constants > static_cast<int>(reactants.size())) {
                throw std::runtime_error(
                    "Saturation type .net rate laws cannot have more saturation constants "
                    "than reactants in reaction " +
                    std::to_string(reaction_index));
            }

            const std::string &k_name = rxn.legacy_rate_law_constants[0];
            std::vector<std::string> denominator_terms;
            for (int r = 0; r < n_saturation_constants; ++r) {
                std::string obs_name = make_single_species_observable(
                    reaction_index, reactants[r], r + 1, observables, used_observable_names);
                denominator_terms.push_back(
                    parenthesize_sum(rxn.legacy_rate_law_constants[r + 1], obs_name));
            }
            func.expression = k_name + " / " + parenthesize_product(denominator_terms);
        } else if (rxn.legacy_rate_law_type == "Hill") {
            ++hill_count;
            if (rxn.legacy_rate_law_constants.size() != 3) {
                throw std::runtime_error("Hill type .net rate laws require exactly 3 rate "
                                         "constants ('Hill Vmax Kh h') in reaction " +
                                         std::to_string(reaction_index));
            }
            if (reactants.empty()) {
                throw std::runtime_error("Legacy Hill .net rate law requires at least one "
                                         "reactant in reaction " +
                                         std::to_string(reaction_index));
            }

            const std::string &vmax = rxn.legacy_rate_law_constants[0];
            const std::string &kh = rxn.legacy_rate_law_constants[1];
            const std::string &h = rxn.legacy_rate_law_constants[2];
            std::string obs_name = make_single_species_observable(
                reaction_index, reactants[0], 1, observables, used_observable_names);

            // The reaction multiplies this function by S, so it stands for the
            // law Vmax*S^h/(Kh^h + S^h). For 0 < h < 1 the body is S^(h-1): inf
            // at S = 0, where inf*0 is NaN and the law, and run_network's HILL,
            // give 0 (issue #1497); and a negative base to a non-integer power
            // below 0, where a step that overshoots 0 lands. The guard gives the
            // function 0 for S <= 0 at those h, and changes nothing else: every
            // S > 0 reads the body, and so does every S at h >= 1, where the body
            // is finite at 0 and is the slope the Jacobian's product rule reads
            // there (Vmax/Kh at h = 1), and at h <= 0, which run_network does not
            // read as 0 either (at h = 0 its law is Vmax/2).
            //
            // `S > 0` and not `S == 0`: the core roots an inequality over state
            // (issue #897) and holds a run that slides along it, where an
            // equality is not rooted, and a run pinned at S = 0 by an influx
            // ground there without end. BNG2.pl's parser has no `!=`, and
            // write_bngl refuses it. _saturable_jacobian reads this guard in
            // exactly this form.
            //
            // Every Hill law takes the guard (issue #1636). Its h is a
            // parameter (the reader refuses a constant that is not one), and
            // set_param, a BNGL setParameter or a parameter_scan can move it
            // into (0, 1) after the network is loaded, where the bare body
            // fails at S = 0. Written only for an h in (0, 1) at load, as #1497
            // first did, it missed those. A root costs every step it is
            // watched (300 Hill reactions with h >= 1 ran 10x slower with it),
            // so a solve folds the condition to true where (h <= 0) or
            // (h >= 1) holds at its parameter values, and roots nothing for it
            // (_switch_sensitivity.fold_parameter_decided).
            const std::string body = vmax + " * (" + obs_name + " ^ (" + h + " - 1)) / ((" + kh +
                                     " ^ " + h + ") + (" + obs_name + " ^ " + h + "))";
            func.expression = "if((" + obs_name + " > 0) or (" + h + " <= 0) or (" + h +
                              " >= 1), " + body + ", 0)";
        } else {
            throw std::runtime_error("Unsupported legacy .net rate law '" +
                                     rxn.legacy_rate_law_type + "'");
        }

        rxn.type = RateLawType::Functional;
        rxn.rate_law_name = func.name;
        functions.push_back(std::move(func));
    }

    std::vector<std::string> warnings;
    if (sat_count > 0 || hill_count > 0) {
        std::string warning = "Legacy/deprecated BioNetGen .net rate law token";
        if (sat_count + hill_count != 1)
            warning += "s";
        warning += " auto-rewritten by bngsim loader: ";
        bool need_sep = false;
        if (sat_count > 0) {
            warning += "Sat";
            if (sat_count > 1)
                warning += " (" + std::to_string(sat_count) + ")";
            need_sep = true;
        }
        if (hill_count > 0) {
            if (need_sep)
                warning += ", ";
            warning += "Hill";
            if (hill_count > 1)
                warning += " (" + std::to_string(hill_count) + ")";
        }
        warning += ". Rewrite the source BNGL as explicit Functional rate laws. "
                   "Use Sat k K as f() = k/(K+S), not k*S/(K+S), because BNGL "
                   "functional rates multiply in every reactant, a repeated one "
                   "once per copy. Use Hill Vmax Kh h as "
                   "f() = Vmax*S^(h-1)/(Kh^h+S^h), and for 0 < h < 1 as "
                   "f() = if(S > 0, Vmax*S^(h-1)/(Kh^h+S^h), 0): unguarded, that "
                   "one is inf*0 at S = 0, where the law is 0.";
        warnings.push_back(std::move(warning));
    }
    return warnings;
}

// ─── Main loader ─────────────────────────────────────────────────────────────

// Whether the file holds a carriage return that ends no CRLF line. BNG2.pl and
// run_network read one as a blank inside its line, not as a line end, and so
// does this loader: a file whose lines end in a bare CR (classic Mac OS) is one
// line, and a CR in place of one newline joins two lines (issue #1511).
static bool holds_bare_cr(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    char c;
    while (file.get(c)) {
        if (c == '\r' && file.peek() != '\n')
            return true;
    }
    return false;
}

static NetFileStructure read_net_file_blocks(const std::string &path);

NetFileStructure parse_net_file_structure(const std::string &path) {
    try {
        return read_net_file_blocks(path);
    } catch (const std::exception &e) {
        // A refusal can quote a line no block reads (one outside any block, a
        // block's name), which require_utf8 never saw. A byte in it that is
        // not UTF-8 is shown as `\xhh`, so the refusal reaches Python rather
        // than a UnicodeDecodeError in its place (issue #1653).
        const std::string words = e.what();
        //
        // Read only on the way out: a refusal of such a file names the line
        // the CR made, which is not a line the file's author sees. That line
        // can run to the whole file, and its CRs, printed, return the cursor
        // over the message, so they are shown as `\r` and the reading's own
        // words are cut short: 300 characters keep its refusal and the start
        // of the line it quotes, which is where the author looks, with the
        // hint after them on one screen. Uncut, a CR file of 2,000 parameters
        // was quoted whole: 33,000 to 41,000 characters.
        if (!holds_bare_cr(path)) {
            const std::string shown = shown_as_utf8(words);
            if (shown == words)
                throw;
            throw std::runtime_error(shown);
        }
        //
        // The cut ends between whole units: a UTF-8 character, a CR shown as
        // `\r`, or a byte that is not UTF-8 shown as `\xhh`. One cut inside a
        // character left a byte Python cannot decode, and the refusal arrived
        // as a UnicodeDecodeError that said nothing of it; one cut inside a
        // `\xhh` showed a byte the file does not hold. " ..." marks text left
        // unshown, not a length: words of exactly 300 characters are whole.
        constexpr std::size_t kMaxShown = 300;
        std::string what;
        std::size_t i = 0;
        while (i < words.size() && what.size() < kMaxShown) {
            const std::size_t n = utf8_char_length(words, i);
            if (n == 0) {
                what += "\\x" + hex_byte(static_cast<unsigned char>(words[i]));
                ++i;
            } else if (words[i] == '\r') {
                what += "\\r";
                ++i;
            } else {
                what.append(words, i, n);
                i += n;
            }
        }
        if (i < words.size())
            what += " ...";
        // Not every refusal of such a file comes of the CR: one inside a line,
        // as in \r\r\n line endings, changes nothing, so the hint says where a
        // CR joins two lines rather than that this one did.
        throw std::runtime_error(
            what + ". The file holds a carriage return that is not followed by a newline. "
                   "BioNetGen reads one as a blank inside its line rather than as a line end, so "
                   "where one stands in place of a newline the lines on either side of it are one "
                   "line; save the file with LF or CRLF line endings");
    }
}

static NetFileStructure read_net_file_blocks(const std::string &path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        // An ifstream opens a directory and reads nothing, which loaded as an
        // empty model (issue #803).
        throw std::runtime_error("Cannot open .net file: " + path + " is a directory");
    }
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open .net file: " + path);
    }

    NetFileStructure out;
    out.net_file_dir = directory_of(path);

    // ── Phase 1: Parse all blocks into intermediate data ─────────────────
    std::vector<ParsedParam> &parsed_params = out.params;
    std::vector<ParsedSpecies> &parsed_species = out.species;
    std::vector<ParsedFunction> &parsed_functions = out.functions;
    std::vector<ParsedReaction> &parsed_reactions = out.reactions;
    std::vector<ParsedObservable> &parsed_observables = out.observables;

    // Build param name→index map incrementally during parse for species IC resolution
    std::unordered_map<std::string, int> param_name_to_idx;

    // A block of each kind may appear once. A second one used to replace the
    // first: a second parameters block dropped the `_InitialConc<N>` a species
    // block before it had lifted, and left the name -> index map pointing into
    // a list that no longer matched, so a species IC read another parameter's
    // value (issue #803). BNG2.pl writes each block once.
    std::unordered_set<std::string> blocks_seen;
    auto once = [&](const char *block) {
        if (!blocks_seen.insert(block).second) {
            throw std::runtime_error(std::string("the .net file has more than one ") + block +
                                     " block");
        }
    };

    // The blocks BNG2.pl can write into a .net besides the five this loader
    // reads (with include_model=1: compartments, molecule types, observables,
    // energy patterns, population types and maps, reaction rules; and the
    // reactions_text restatement of the reactions block, issue #13), and the
    // actions and protocol blocks BNG2.pl reads after a model. They are passed
    // over whole. A block of any other name is refused as BNG2.pl refuses it
    // ("Could not process block type"): it used to be passed over line by line,
    // so `begin reaction` loaded 0 reactions with no error.
    static const std::unordered_set<std::string> kSkippedBlocks = {
        "compartments",     "molecule types",  "observables",    "energy patterns",
        "population types", "population maps", "reaction rules", "reactions_text",
        "actions",          "protocol"};
    // The model, as BNG2.pl's readFile reads one: open from the file's first
    // line, so neither `begin model` nor `end model` is needed; `begin model` at
    // most once ("Only one model definition allowed per file"); `end model`
    // closes it ("end model encountered without enclosing begin model"), after
    // which only the actions and protocol blocks may follow ("X cannot be
    // defined outside of a model").
    bool in_model = true;
    int begin_models = 0;
    std::string line;
    while (std::getline(file, line)) {
        std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#')
            continue;
        const std::string stripped = strip_comment(trimmed);
        if (stripped.empty())
            continue;
        const auto marker = block_marker(stripped);
        if (!marker) {
            // Outside every block, a .net holds the actions BNG2.pl writes at
            // its top, `setOption(...)`, `version(...)` and `substanceUnits(...)`,
            // which this loader has no use for. Any other line is data no block
            // will read, and is refused, which is stricter than both referees:
            // BNG2.pl warns of it ("Unidentified input!") and run_network passes
            // it over. Such a line is a block whose `begin` was not read: given
            // `Begin reactions`, BNG2.pl warns of it, of each reaction line and
            // of `end reactions`, and exits 0 having read no reactions.
            if (is_action_line(stripped))
                continue;
            throw std::runtime_error(
                "the .net file has a line outside any block: '" + stripped +
                "'. A BioNetGen .net file holds only its begin/end blocks and the actions "
                "BNG2.pl writes above them (setOption, version, substanceUnits)");
        }
        const std::string &name = marker->name;
        if (name == "model") {
            if (marker->is_begin) {
                if (++begin_models > 1)
                    throw std::runtime_error(
                        "a second 'begin model': a .net file holds one model definition");
                in_model = true;
            } else {
                if (!in_model)
                    throw std::runtime_error("'end model' after the model has ended");
                in_model = false;
            }
            continue;
        }
        if (!marker->is_begin)
            throw std::runtime_error("'end " + name + "' without a 'begin " + name + "' before it");
        if (!in_model && name != "actions" && name != "protocol")
            throw std::runtime_error("'begin " + name + "' after 'end model': " + name +
                                     " cannot be defined outside of a model");
        if (name == "parameters") {
            once("parameters");
            // Appended, not assigned: a species block read first may already
            // have lifted `_InitialConc<N>` parameters into this list.
            for (auto &p : parse_parameters(file)) {
                param_name_to_idx[p.name] = static_cast<int>(parsed_params.size());
                parsed_params.push_back(std::move(p));
            }
        } else if (name == "species" || name == "seed species") {
            // BNG2.pl reads `seed species` as the species block (BNGModel.pm).
            once("species");
            parsed_species = parse_species(file, param_name_to_idx, parsed_params, name);
        } else if (name == "functions") {
            once("functions");
            parsed_functions = parse_functions(file);
        } else if (name == "reactions") {
            once("reactions");
            parsed_reactions = parse_reactions(file);
        } else if (name == "groups") {
            once("groups");
            parsed_observables = parse_groups(file);
        } else if (kSkippedBlocks.count(name) != 0) {
            skip_block(file, name);
        } else {
            throw std::runtime_error("Could not process block type '" + name +
                                     "': a .net file's blocks are parameters, species, "
                                     "functions, reactions and groups");
        }
    }
    // A file with none of the blocks this loader reads used to load as a model
    // of 0 species and 0 reactions, with no error: a 0-byte file, one of blank
    // or comment lines only, and one whose lines end in a bare CR behind the
    // `# Created by BioNetGen` line BNG2.pl writes first, which is then one
    // comment line (issue #1511). run_network refuses each ("Couldn't read
    // rates array"). A block that is there and empty still loads.
    if (blocks_seen.empty())
        throw std::runtime_error(
            "the .net file has no parameters, species, functions, reactions or groups "
            "block: it is empty, or holds only comments, actions or blocks this loader "
            "passes over");

    out.load_warnings = rewrite_legacy_sat_hill_rate_laws(parsed_reactions, parsed_params,
                                                          parsed_functions, parsed_observables);
    return out;
}

NetworkModel NetFileLoader::load(const std::string &path) {
    NetFileStructure parsed = parse_net_file_structure(path);
    NetworkModel model = build_net_file_structure(parsed);
    model.set_load_warnings_(std::move(parsed.load_warnings));
    return model;
}

NetworkModel build_net_file_structure(const NetFileStructure &parsed) {
    const auto &parsed_params = parsed.params;
    const auto &parsed_species = parsed.species;
    const auto &parsed_functions = parsed.functions;
    const auto &parsed_observables = parsed.observables;
    const auto &parsed_reactions = parsed.reactions;

    refuse_parameters_that_read_state(parsed_params, parsed_functions, parsed_observables);

    // ── Phase 2: Feed parsed data into ModelBuilder ──────────────────────
    // `bngsim.build_model_from_parsed` makes these same calls from the same
    // records (issue #803); a change here belongs there too, and the corpus
    // round-trip test (test_net_reader_round_trip.py) fails until it lands.
    ModelBuilder builder;
    builder.set_net_file_dir(parsed.net_file_dir);

    // 2a. Parameters
    for (const auto &p : parsed_params) {
        builder.add_parameter(p.name, p.value, p.expression, p.is_expression);
    }

    // 2b. Species
    for (int i = 0; i < static_cast<int>(parsed_species.size()); ++i) {
        const auto &s = parsed_species[i];
        builder.add_species(s.name, s.concentration, s.fixed);
        if (s.is_param_ref) {
            builder.add_species_param_ref(i, s.param_ref_name);
        }
    }

    // 2c. Functions — lift out each line's tfun(...) calls and register the
    // tables before build() compiles the expressions that call them.
    // `net_function_tables` is the shared step; see its comment for the two
    // shapes and their naming convention.
    for (const auto &func : parsed_functions) {
        NetFunctionTables tables = net_function_tables(func.name, func.expression);
        builder.add_function(func.name, tables.expression);
        for (const auto &table : tables.tables) {
            if (table.is_inline) {
                builder.add_inline_table_function_spec(table.name, table.xs, table.ys,
                                                       table.index_name, table.method);
            } else {
                builder.add_table_function_spec(table.name, table.filepath, table.index_name,
                                                table.method, table.header_name);
            }
        }
    }

    // 2d. Observables (groups)
    for (const auto &obs : parsed_observables) {
        // Convert 1-based → 0-based species indices
        std::vector<std::pair<int, double>> entries_0based;
        entries_0based.reserve(obs.entries.size());
        for (const auto &[sp_idx_1, factor] : obs.entries) {
            entries_0based.emplace_back(sp_idx_1 - 1, factor);
        }
        builder.add_observable(obs.name, entries_0based);
    }

    // 2e. Reactions
    for (const auto &rxn : parsed_reactions) {
        // Convert 1-based → 0-based species indices
        std::vector<int> reactants_0based;
        for (int ri : rxn.reactant_indices_1based)
            reactants_0based.push_back(ri - 1);
        std::vector<int> products_0based;
        for (int pi : rxn.product_indices_1based)
            products_0based.push_back(pi - 1);

        if (rxn.type == RateLawType::MichaelisMenten) {
            // MM rate law: pass "kcat_name,km_name" as rate_law string
            std::string mm_rate = rxn.mm_kcat_name + "," + rxn.mm_km_name;
            builder.add_reaction(reactants_0based, products_0based, RateLawType::MichaelisMenten,
                                 mm_rate, rxn.stat_factor);
        } else {
            // Elementary or Functional (resolved during build())
            builder.add_reaction(reactants_0based, products_0based, rxn.type, rxn.rate_law_name,
                                 rxn.stat_factor);
        }
    }

    // ── Phase 3: Build the model ─────────────────────────────────────────
    // ModelBuilder::build() handles ALL post-parse processing:
    // - ExprTk evaluator setup (parameter/observable/function registration)
    // - Synthetic parameter creation for functions
    // - Expression compilation (parameters, functions)
    // - Inter-function reference resolution (funcName() → funcName)
    // - Species IC re-resolution from parameter values
    // - Table function loading and registration
    // - Functional reaction type resolution
    // - Stoichiometry matrix construction
    // - Jacobian sparsity pattern computation
    // - Analytical Jacobian pre-computation
    // - Graph coloring (Curtis-Powell-Reid)
    // - SSA propensity pre-computation
    return builder.build();
}

} // namespace bngsim
