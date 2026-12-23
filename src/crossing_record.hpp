#ifndef BNGSIM_CROSSING_RECORD_HPP
#define BNGSIM_CROSSING_RECORD_HPP

// The crossing record, and the functions of it alone that the branch-variable engine calls
// at each crossing: the crossing's τ and kind, the column jump, a batch's jump, a slide's
// entry, and the side a state on its surface takes.
//
// docs/development/integrator-contract.md states what each owes ("The crossing record", G5,
// G7's step 6, G8 and G9), and docs/development/sensitivity-terms.md §3 to §5 gives the
// formulas. The one number here, kTermEps, is a row of
// docs/development/tolerance-table.md, with its derivation and the tests that pin it.
//
// Invariants:
//  - A function here reads only its arguments. It holds no solver state, evaluates no
//    right-hand side, and moves no state or clock to either side of a surface.
//  - A surface g is oriented so that the state approaches it from g < 0, so a crossing has
//    gdot_before > 0. Its after side is g > 0.
//  - Columns are column-major: column j of an n-by-np block is [j*n, (j+1)*n), one
//    contiguous vector per parameter, as CVODES holds them.
//  - An argument that breaks a precondition (a size, a non-finite entry, an order of fires)
//    is refused with std::invalid_argument. Nothing is guessed.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace bngsim::crossing {

// ── Zero to within its rounding ─────────────────────────────────────────────────────────────

/// How far each term of a sum may be off before it is summed, in ε of its own size: a product
/// of two factors, each within 8·ε of its exact value, as a value computed in at most 16
/// rounded operations with no cancellation is. Forming and summing k nonzero terms adds at
/// most γ_k ≈ k·ε/2 more, which k·ε covers twice over, so a sum of k nonzero terms is
/// within (k + 16)·ε of the sum of their magnitudes.
inline constexpr double kTermEps = 16.0;

/// A sum as computed, with what its rounding is measured against.
struct Sum {
    double value = 0.0;    ///< the sum, accumulated in index order
    double scale = 0.0;    ///< the sum of its terms' magnitudes
    std::size_t terms = 0; ///< how many of its terms are not zero
};

/// a·b + c over n entries, accumulated in index order.
inline Sum dot_plus(const double *a, const double *b, std::size_t n, double c) {
    Sum s;
    for (std::size_t i = 0; i < n; ++i) {
        const double term = a[i] * b[i];
        if (term != 0.0) {
            s.value += term;
            s.scale += std::fabs(term);
            ++s.terms;
        }
    }
    if (c != 0.0) {
        s.value += c;
        s.scale += std::fabs(c);
        ++s.terms;
    }
    return s;
}

/// a·b + c over n entries, where each b[i] was itself summed from b_terms[i] nonzero terms whose
/// magnitudes added to b_scale[i] (issue #2055: a balanced flow k1 - k2*X on a one-species surface
/// X - c has one dot term but cancelled inside f[i]). When b_scale is null, matches dot_plus.
inline Sum dot_plus_scaled(const double *a, const double *b, const double *b_scale,
                           const std::size_t *b_terms, std::size_t n, double c) {
    if (b_scale == nullptr) {
        return dot_plus(a, b, n, c);
    }
    Sum s;
    for (std::size_t i = 0; i < n; ++i) {
        const double ai = a[i];
        if (ai == 0.0) {
            continue;
        }
        const double term = ai * b[i];
        const double mag = std::max(std::fabs(b[i]), b_scale[i]);
        if (term != 0.0 || mag > 0.0) {
            s.value += term;
            s.scale += std::fabs(ai) * mag;
            const std::size_t k = b_terms != nullptr && b_terms[i] > 0 ? b_terms[i] : 1;
            s.terms += k;
        }
    }
    if (c != 0.0) {
        s.value += c;
        s.scale += std::fabs(c);
        ++s.terms;
    }
    return s;
}

/// a·b + c, where a[i] is the entry of `a` at index[i] of b, and `a` is 0 at every other.
inline Sum sparse_dot_plus(const std::vector<int> &index, const std::vector<double> &a,
                           const double *b, double c) {
    std::vector<double> at(index.size());
    for (std::size_t i = 0; i < index.size(); ++i)
        at[i] = b[index[i]];
    return dot_plus(a.data(), at.data(), at.size(), c);
}

/// dot_plus_scaled, with `a` given as sparse_dot_plus takes it.
inline Sum sparse_dot_plus_scaled(const std::vector<int> &index, const std::vector<double> &a,
                                  const std::vector<double> &b, const std::vector<double> &b_scale,
                                  const std::vector<std::size_t> &b_terms, double c) {
    const std::size_t m = index.size();
    std::vector<double> value(m), scale(m);
    std::vector<std::size_t> terms(m);
    for (std::size_t i = 0; i < m; ++i) {
        const auto at = static_cast<std::size_t>(index[i]);
        value[i] = b[at];
        scale[i] = b_scale[at];
        terms[i] = b_terms[at];
    }
    return dot_plus_scaled(a.data(), value.data(), scale.data(), terms.data(), m, c);
}

/// What a sum's rounding can be: (terms + kTermEps)·ε·scale.
inline double rounding_bound(const Sum &s) {
    return (static_cast<double>(s.terms) + kTermEps) * std::numeric_limits<double>::epsilon() *
           s.scale;
}

/// The sum cannot be told from 0: |value| is within its rounding.
inline bool zero_to_within_rounding(const Sum &s) {
    return std::fabs(s.value) <= rounding_bound(s);
}

/// +1 or −1 for a sum whose rounding cannot change its sign, 0 for one within its rounding.
inline int sign_beyond_rounding(const Sum &s) {
    if (zero_to_within_rounding(s)) {
        return 0;
    }
    return s.value > 0.0 ? 1 : -1;
}

// ── The record ──────────────────────────────────────────────────────────────────────────────

/// What a switch's condition reads (#1922's first class), or an event's trigger.
enum class Reads : std::uint8_t {
    Time,  ///< time and parameters only: scheduled, τ = ∂T/∂p as given
    Clock, ///< a counter clock #1922 recognizes: scheduled as a time switch (D7)
    State, ///< any other species: a root, τ from the implicit-function formula
};

/// What changes at the crossing (#1922's second class, or an event).
enum class Effect : std::uint8_t {
    Jump,  ///< the right-hand side jumps
    Bend,  ///< only its derivative does (max, min, abs): the columns do not jump
    Event, ///< an event assigns the state
};

/// One event's fire at an instant: its assignment's partials, its priority, its place, and
/// which state its assignment reads (sensitivity-terms.md §4):
///
///   useValuesFromTriggerTime, armed before the batch   D₀, the state before the batch
///   useValuesFromTriggerTime, armed by fire j           D_j, the state fire j left
///   not useValuesFromTriggerTime                        D_{k−1}, what the fires before it left
///
/// A canceled fire assigns nothing. Its place is right after the fire that canceled it (and
/// after any others that fire canceled), so it counts as waiting, for the priority check, at
/// every fire placed before it; a canceled fire with no fire that fires before it is refused.
struct Fire {
    std::vector<std::size_t> rows;       ///< the species it assigns, each at most once
    std::vector<double> h_x;             ///< ∂h/∂x: rows.size() by n, row-major
    std::vector<double> h_p;             ///< ∂h/∂p: rows.size() by np, row-major
    std::vector<double> h_t;             ///< ∂h/∂t: one per row
    std::optional<double> priority;      ///< empty where the event states none
    std::size_t place = 0;               ///< its place in the batch's execution order, from 0
    bool reads_trigger_time = true;      ///< useValuesFromTriggerTime
    std::optional<std::size_t> armed_by; ///< the place of the fire that armed it, or of a later
                                         ///< one its values waited for (a compartment's size
                                         ///< jump); empty if they were read before the batch
    bool canceled = false;               ///< the fire just before it made its trigger false
};

/// One crossing, as the contract's table gives it. The fields above gdot_before are written
/// by whoever builds the record; complete() fills gdot_before and those after it, and every
/// function here fills them again from the rest, so a derived field written by hand is never
/// read.
struct Record {
    std::size_t which = 0; ///< the switch's index in #1922's table, or the event's
    Reads reads = Reads::State;
    Effect effect = Effect::Jump;
    double t_star = 0.0;
    std::size_t n = 0;                  ///< species
    std::size_t np = 0;                 ///< columns
    std::vector<double> x_before;       ///< the state at t*; for a switch, equal to x_after
    std::vector<double> x_after;        ///< for an event, h(x⁻, p, t*)
    std::vector<int> b_before;          ///< the branch vector before
    std::vector<int> b_after;           ///< and after
    std::vector<double> f_before;       ///< f(t*, x⁻, p; b⁻)
    std::vector<double> f_after;        ///< f(t*, x⁺, p; b⁺)
    std::vector<double> f_before_scale; ///< optional per-species |term| sum of f_before (0 or n)
    std::vector<double> f_after_scale;  ///< optional per-species |term| sum of f_after (0 or n)
    std::vector<std::size_t> f_before_terms; ///< optional per-species nonzero term counts (0 or n)
    std::vector<std::size_t> f_after_terms;  ///< optional per-species nonzero term counts (0 or n)
    std::vector<double> g_x;                 ///< ∂g/∂x at (t*, x⁻): n
    double g_t = 0.0;                        ///< ∂g/∂t
    std::vector<double> g_p;                 ///< ∂g/∂p: np
    std::vector<double> dT_dp;    ///< ∂T/∂p for a time or clock switch or trigger: np
    std::vector<double> s_before; ///< the columns at t*, from before: n*np
    std::optional<Fire> event;    ///< the event's fire, for Effect::Event

    Sum gdot_before;         ///< g_x·f⁻ + g_t
    Sum gdot_after;          ///< g_x·f⁺ + g_t
    std::vector<double> tau; ///< ∂t*/∂p: np; NaN for a column that may move a grazing crossing
    std::vector<std::uint8_t> moves; ///< np: 1 where the column may move the crossing
};

/// What kind of crossing a record is. Grazing is read before the rest.
enum class Kind : std::uint8_t {
    Transversal, ///< gdot_before > 0 and gdot_after > 0: the state crosses
    Slide,       ///< gdot_before > 0 > gdot_after: both flows point into the surface (G8)
    Grazing,     ///< gdot_before zero to within its rounding: τ is unbounded
    SlideEdge,   ///< gdot_after zero to within its rounding: the edge of a slide
    Receding,    ///< gdot_before < 0: not a crossing from g < 0; G9's rule decides the side
};

namespace detail {

[[noreturn]] inline void refuse(const std::string &what) {
    throw std::invalid_argument("crossing record: " + what);
}

template <class V> inline void need_size(const V &v, std::size_t size, const char *name) {
    if (v.size() != size) {
        refuse(std::string(name) + " has " + std::to_string(v.size()) + " entries, not " +
               std::to_string(size));
    }
}

inline void need_finite(const std::vector<double> &v, const char *name) {
    for (double e : v) {
        if (!std::isfinite(e)) {
            refuse(std::string(name) + " holds a value that is not finite");
        }
    }
}

inline void check_fire(const Fire &fire, std::size_t n, std::size_t np) {
    const std::size_t m = fire.rows.size();
    need_size(fire.h_x, m * n, "a fire's h_x");
    need_size(fire.h_p, m * np, "a fire's h_p");
    need_size(fire.h_t, m, "a fire's h_t");
    need_finite(fire.h_x, "a fire's h_x");
    need_finite(fire.h_p, "a fire's h_p");
    need_finite(fire.h_t, "a fire's h_t");
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t row : fire.rows) {
        if (row >= n) {
            refuse("a fire assigns species " + std::to_string(row) + " of " + std::to_string(n));
        }
        if (seen[row] != 0) {
            refuse("a fire assigns species " + std::to_string(row) + " twice");
        }
        seen[row] = 1;
    }
    if (fire.priority.has_value() && !std::isfinite(*fire.priority)) {
        refuse("a fire's priority is not finite");
    }
}

} // namespace detail

/// The crossing's kind from its two normal speeds. Grazing comes first, so a record whose
/// gdot_before cannot be told from 0 is grazing whatever gdot_after is.
inline Kind classify(const Sum &gdot_before, const Sum &gdot_after) {
    const int before = sign_beyond_rounding(gdot_before);
    if (before == 0) {
        return Kind::Grazing;
    }
    if (before < 0) {
        return Kind::Receding;
    }
    const int after = sign_beyond_rounding(gdot_after);
    if (after == 0) {
        return Kind::SlideEdge;
    }
    return after > 0 ? Kind::Transversal : Kind::Slide;
}

inline Record complete(Record r);

namespace detail {

/// kind() of a record whose derived fields complete() has just filled.
inline Kind kind_of_completed(const Record &r) {
    if (r.reads != Reads::State) {
        return Kind::Transversal;
    }
    if (r.effect == Effect::Event) {
        const int before = sign_beyond_rounding(r.gdot_before);
        if (before == 0) {
            return Kind::Grazing;
        }
        return before > 0 ? Kind::Transversal : Kind::Receding;
    }
    return classify(r.gdot_before, r.gdot_after);
}

} // namespace detail

/// The kind of a record. A scheduled crossing (a time or clock switch, or a time trigger) is
/// transversal: its τ is the schedule's own. An event's trigger has no after side, so only its
/// approach is read.
inline Kind kind(const Record &r) { return detail::kind_of_completed(complete(r)); }

/// The record with its derived fields filled: the two normal speeds, τ and which columns
/// move the crossing.
///
/// τ is ∂T/∂p as given for a scheduled crossing, and −(g_p + g_x·s⁻)/ġ⁻ for a state one, its
/// numerator taken as computed. A column moves the crossing where its τ is not 0. At a grazing
/// crossing a column whose numerator has no nonzero term does not move it, and every other
/// column may: its τ is NaN, since the record cannot tell one that moves it from one whose
/// numerator only rounds away from 0.
inline Record complete(Record r) {
    const std::size_t n = r.n;
    const std::size_t np = r.np;
    detail::need_size(r.x_before, n, "x_before");
    detail::need_size(r.x_after, n, "x_after");
    detail::need_size(r.f_before, n, "f_before");
    detail::need_size(r.f_after, n, "f_after");
    detail::need_size(r.g_x, n, "g_x");
    detail::need_size(r.g_p, np, "g_p");
    detail::need_size(r.s_before, n * np, "s_before");
    detail::need_size(r.b_after, r.b_before.size(), "b_after");
    detail::need_finite(r.x_before, "x_before");
    detail::need_finite(r.x_after, "x_after");
    detail::need_finite(r.f_before, "f_before");
    detail::need_finite(r.f_after, "f_after");
    detail::need_finite(r.g_x, "g_x");
    detail::need_finite(r.g_p, "g_p");
    detail::need_finite(r.s_before, "s_before");
    if (!std::isfinite(r.t_star) || !std::isfinite(r.g_t)) {
        detail::refuse("t_star or g_t is not finite");
    }
    if ((r.effect == Effect::Event) != r.event.has_value()) {
        detail::refuse("an event's record holds its fire, and only an event's does");
    }
    if (r.event.has_value()) {
        detail::check_fire(*r.event, n, np);
    } else if (r.x_before != r.x_after) {
        detail::refuse("a switch's state is the same on both sides of it");
    }

    if (!r.f_before_scale.empty()) {
        detail::need_size(r.f_before_scale, n, "f_before_scale");
        detail::need_finite(r.f_before_scale, "f_before_scale");
    }
    if (!r.f_after_scale.empty()) {
        detail::need_size(r.f_after_scale, n, "f_after_scale");
        detail::need_finite(r.f_after_scale, "f_after_scale");
    }
    if (!r.f_before_terms.empty()) {
        detail::need_size(r.f_before_terms, n, "f_before_terms");
    }
    if (!r.f_after_terms.empty()) {
        detail::need_size(r.f_after_terms, n, "f_after_terms");
    }

    r.gdot_before =
        dot_plus_scaled(r.g_x.data(), r.f_before.data(),
                        r.f_before_scale.empty() ? nullptr : r.f_before_scale.data(),
                        r.f_before_terms.empty() ? nullptr : r.f_before_terms.data(), n, r.g_t);
    r.gdot_after = dot_plus_scaled(
        r.g_x.data(), r.f_after.data(), r.f_after_scale.empty() ? nullptr : r.f_after_scale.data(),
        r.f_after_terms.empty() ? nullptr : r.f_after_terms.data(), n, r.g_t);
    if (!std::isfinite(r.gdot_before.scale) || !std::isfinite(r.gdot_after.scale)) {
        detail::refuse("a normal speed's terms overflow");
    }

    r.tau.assign(np, 0.0);
    r.moves.assign(np, 0);
    if (r.reads != Reads::State) {
        detail::need_size(r.dT_dp, np, "dT_dp");
        detail::need_finite(r.dT_dp, "dT_dp");
        for (std::size_t j = 0; j < np; ++j) {
            r.tau[j] = r.dT_dp[j];
            r.moves[j] = r.dT_dp[j] != 0.0 ? 1 : 0;
        }
        return r;
    }
    const bool grazing = zero_to_within_rounding(r.gdot_before);
    for (std::size_t j = 0; j < np; ++j) {
        const Sum num = dot_plus(r.g_x.data(), r.s_before.data() + j * n, n, r.g_p[j]);
        if (!std::isfinite(num.scale)) {
            detail::refuse("a column's numerator overflows");
        }
        if (grazing) {
            if (num.terms > 0) {
                r.moves[j] = 1;
                r.tau[j] = std::numeric_limits<double>::quiet_NaN();
            }
            continue;
        }
        r.tau[j] = -num.value / r.gdot_before.value;
        r.moves[j] = r.tau[j] != 0.0 ? 1 : 0;
    }
    return r;
}

// ── The jump ────────────────────────────────────────────────────────────────────────────────

/// Why a column of a jump is refused.
enum class Refusal : std::uint8_t {
    None,
    Grazing,   ///< owed (D12): it may move a grazing jump, which has no derivative; s is NaN
    SlideEdge, ///< permitted: it moves a jump at the edge of a slide; its s holds the value
};

/// The columns just after an instant.
struct Columns {
    std::vector<double> s;        ///< n*np, column-major
    std::vector<Refusal> refused; ///< np
};

/// The columns of one instant: the flows before it on the old branches at x⁻, and after it
/// on the new ones at x⁺ (a slide's sliding field in place of its after branch's flow), one
/// τ that every member shares, and the events' fires in any order. Members whose τ differ in a
/// column do not cross together under it: such a tie is jumped one member at a time through
/// the flows between them, in the order the column moves them, by jump().
struct Batch {
    std::size_t n = 0;
    std::size_t np = 0;
    std::vector<double> s_before; ///< n*np
    std::vector<double> f_before; ///< n
    std::vector<double> f_after;  ///< n
    std::vector<double> tau;      ///< np; a column whose τ is NaN comes back NaN
    std::vector<Fire> fires;
};

/// G7's step 6: the batch's jump, composed once, as sensitivity-terms.md §4 composes it.
///
///   D₀ = s⁻ + f⁻·τ
///   D_k = D_{k−1}, except on the rows fire k assigns: h_x·D_read + h_p + h_t·τ
///   s⁺ = D_n − f⁺·τ on an assigned row, and s⁻ + (f⁻ − f⁺)·τ on any other
///
/// with the fires in place order, D_read as Fire names it, and a canceled fire assigning
/// nothing. With no fires this is a switch's jump, s⁻ + (f⁻ − f⁺)·τ, and with one it is §3's
/// event jump. The places must agree with the priorities: a fire goes before every fire of
/// lower priority waiting when it fires, though one it or a later fire arms may come after it
/// whatever its priority.
inline std::vector<double> batch_jump(const Batch &b) {
    const std::size_t n = b.n;
    const std::size_t np = b.np;
    detail::need_size(b.s_before, n * np, "s_before");
    detail::need_size(b.f_before, n, "f_before");
    detail::need_size(b.f_after, n, "f_after");
    detail::need_size(b.tau, np, "tau");
    detail::need_finite(b.s_before, "s_before");
    detail::need_finite(b.f_before, "f_before");
    detail::need_finite(b.f_after, "f_after");
    for (double t : b.tau) {
        if (std::isinf(t)) {
            detail::refuse("a column's tau is infinite");
        }
    }

    const std::size_t m = b.fires.size();
    std::vector<const Fire *> order(m, nullptr);
    for (const Fire &fire : b.fires) {
        detail::check_fire(fire, n, np);
        if (fire.place >= m || order[fire.place] != nullptr) {
            detail::refuse("the fires' places are not 0 to " + std::to_string(m) +
                           " - 1, each once");
        }
        order[fire.place] = &fire;
    }
    bool fired = false; // whether a fire that fires is placed before the one at k
    for (std::size_t k = 0; k < m; ++k) {
        const Fire &fire = *order[k];
        if (fire.canceled && !fired) {
            detail::refuse("a canceled fire has no fire before it to cancel it");
        }
        fired = fired || !fire.canceled;
        if (fire.armed_by.has_value() && (*fire.armed_by >= k || order[*fire.armed_by]->canceled)) {
            detail::refuse("a fire is armed by one that does not fire before it");
        }
        if (fire.canceled || !fire.priority.has_value()) {
            continue; // a canceled fire does not fire, so nothing waits on it
        }
        // Every fire placed after this one that was already waiting when it fired, canceled
        // ones too: a canceled fire was waiting until a fire before it canceled it.
        for (std::size_t q = k + 1; q < m; ++q) {
            const Fire &later = *order[q];
            const bool waiting = !later.armed_by.has_value() || *later.armed_by < k;
            if (waiting && later.priority.has_value() && *later.priority > *fire.priority) {
                detail::refuse("a fire of higher priority, already waiting, is placed after one "
                               "of lower");
            }
        }
    }

    std::vector<double> out(n * np);
    std::vector<std::vector<double>> history(m + 1, std::vector<double>(n));
    std::vector<std::uint8_t> assigned(n);
    for (std::size_t j = 0; j < np; ++j) {
        const double tau = b.tau[j];
        const double *s = b.s_before.data() + j * n;
        for (std::size_t i = 0; i < n; ++i) {
            history[0][i] = s[i] + b.f_before[i] * tau;
        }
        std::fill(assigned.begin(), assigned.end(), 0);
        for (std::size_t k = 0; k < m; ++k) {
            const Fire &fire = *order[k];
            history[k + 1] = history[k];
            if (fire.canceled) {
                continue;
            }
            // Every row of one fire reads the same D, and writes the next one, D_{k+1}, which
            // no fire reads until this one is done: its rows are assigned at once.
            const std::vector<double> &read = !fire.reads_trigger_time ? history[k]
                                              : fire.armed_by.has_value()
                                                  ? history[*fire.armed_by + 1]
                                                  : history[0];
            for (std::size_t r = 0; r < fire.rows.size(); ++r) {
                double v = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    v += fire.h_x[r * n + i] * read[i];
                }
                history[k + 1][fire.rows[r]] = v + fire.h_p[r * np + j] + fire.h_t[r] * tau;
                assigned[fire.rows[r]] = 1;
            }
        }
        double *col = out.data() + j * n;
        for (std::size_t i = 0; i < n; ++i) {
            col[i] = assigned[i] != 0 ? history[m][i] - b.f_after[i] * tau
                                      : s[i] + (b.f_before[i] - b.f_after[i]) * tau;
        }
    }
    return out;
}

/// The entry into a slide (G8).
struct SlideEntry {
    double lambda = 0.0;     ///< the after branch's weight; the before branch's is 1 − λ
    std::vector<double> f_s; ///< the sliding field (1 − λ)·f⁻ + λ·f⁺, so g_x·f_s + g_t = 0
    std::vector<double> s;   ///< s⁻ + (f⁻ − f_s)·τ
};

/// A slide's entry, for a record whose kind is Slide and whose effect is Jump:
/// λ = ġ⁻/(ġ⁻ − ġ⁺), f_s = (1 − λ)·f⁻ + λ·f⁺ and s⁺ = s⁻ + (f⁻ − f_s)·τ. f⁻ − f_s is
/// formed as λ·(f⁻ − f⁺), so a row whose flow does not jump keeps s⁻ and f⁻ to the bit.
inline SlideEntry slide_entry(const Record &record) {
    const Record r = complete(record);
    if (r.effect != Effect::Jump || detail::kind_of_completed(r) != Kind::Slide) {
        detail::refuse("a slide's entry is asked of a record that is not a slide on a jump");
    }
    const std::size_t n = r.n;
    SlideEntry e;
    e.lambda = r.gdot_before.value / (r.gdot_before.value - r.gdot_after.value);
    e.f_s.resize(n);
    std::vector<double> d(n);
    for (std::size_t i = 0; i < n; ++i) {
        d[i] = e.lambda * (r.f_before[i] - r.f_after[i]);
        e.f_s[i] = r.f_before[i] - d[i];
    }
    e.s.resize(n * r.np);
    for (std::size_t j = 0; j < r.np; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            e.s[j * n + i] = r.s_before[j * n + i] + d[i] * r.tau[j];
        }
    }
    return e;
}

/// G5's jump of one record, with the refusals the record decides.
///
///   a jump    s⁺ = s⁻ + (f⁻ − f⁺)·τ, a slide's entry in place of it on a slide
///   a bend    s⁺ = s⁻, every column valued, grazing or not
///   an event  §3's assigned and unassigned rows, through batch_jump, the event alone at its
///             instant (one with others is composed by batch_jump)
///
/// A column that may move a grazing jump or event is refused, owed (its s is NaN). A column
/// that moves a jump at the edge of a slide is refused, permitted: its s holds the jump's
/// value, the same whether the state crosses or slides. A receding record is refused: G9's
/// rule decides its side first.
inline Columns jump(const Record &record) {
    const Record r = complete(record);
    const std::size_t n = r.n;
    const std::size_t np = r.np;
    Columns out;
    out.refused.assign(np, Refusal::None);
    if (r.effect == Effect::Bend) {
        out.s = r.s_before;
        return out;
    }
    const Kind k = detail::kind_of_completed(r);
    if (k == Kind::Receding) {
        detail::refuse("the record's flow before does not carry the state onto the surface");
    }
    Batch b;
    b.n = n;
    b.np = np;
    b.s_before = r.s_before;
    b.f_before = r.f_before;
    b.f_after = k == Kind::Slide ? slide_entry(r).f_s : r.f_after;
    b.tau = r.tau;
    if (r.event.has_value()) {
        // Alone at its instant, the event reads the state at its trigger, D₀.
        b.fires.push_back(*r.event);
        b.fires.back().place = 0;
        b.fires.back().armed_by.reset();
    }
    for (std::size_t j = 0; j < np; ++j) {
        if (r.moves[j] == 0) {
            continue;
        }
        if (k == Kind::Grazing) {
            out.refused[j] = Refusal::Grazing; // complete() left its τ NaN
        } else if (k == Kind::SlideEdge) {
            out.refused[j] = Refusal::SlideEdge;
        }
    }
    out.s = batch_jump(b);
    return out;
}

// ── The side a state on its surface takes ───────────────────────────────────────────────────

/// What the state does on its surface.
enum class Motion : std::uint8_t {
    Crosses, ///< it leaves on O's side, on O's branch
    Slides,  ///< it follows the blend of the two flows (G8)
    Parks,   ///< it stays on the surface, on the branch the rule gives
    Leaves,  ///< it leaves on W's side, on W's branch
};

/// A switch whose state is on its surface: at the start, where an event leaves it, or at its
/// own located crossing. W is the branch the condition as written gives there, O the other.
struct OnSurface {
    int written = 0;      ///< W's branch
    int other = 0;        ///< O's branch
    int written_side = 1; ///< +1 where W's condition holds at g > 0, −1 at g < 0
    Sum written_speed;    ///< g_x·f + g_t on W's flow
    Sum other_speed;      ///< the same on O's flow
};

/// G9's rule.
struct Side {
    int branch = 0; ///< the branch the run takes; for a slide, O's, the after branch
    Motion motion = Motion::Parks;
    int rule_case = 0;                   ///< 1 to 6, as G9 numbers them
    bool more_than_one_solution = false; ///< case 6: the condition as written decided (D13)
};

/// G9's rule for a state on its surface. Each flow carries the state off the surface to one
/// side, or holds it there (its normal speed zero to within its rounding):
///
///   1. W's flow carries it to O's side, and O's on into O's side: O's branch, it crosses;
///   2. W's flow carries it to O's side, and O's points back into the surface: a slide;
///   3. W's flow carries it to O's side, and O's holds it: parked on O's branch;
///   4. W's flow carries it into W's side, and O's points into the surface or holds it:
///      W's branch, it leaves on W's side;
///   5. W's flow holds it, and O's points into the surface or holds it: parked on W's branch;
///   6. W's flow carries it into W's side or holds it, while O's carries it into O's side:
///      more than one solution leaves the surface, and the condition as written decides
///      (D13): W's branch, leaving on W's side or parked.
inline Side side_on_surface(const OnSurface &s) {
    if (s.written_side != 1 && s.written_side != -1) {
        detail::refuse("written_side is neither +1 nor -1");
    }
    // +1 toward W's side, −1 toward O's, 0 holds.
    const int w = s.written_side * sign_beyond_rounding(s.written_speed);
    const int o = s.written_side * sign_beyond_rounding(s.other_speed);
    Side out;
    if (w < 0) {
        out.branch = s.other;
        if (o < 0) {
            out.motion = Motion::Crosses;
            out.rule_case = 1;
        } else if (o > 0) {
            out.motion = Motion::Slides;
            out.rule_case = 2;
        } else {
            out.motion = Motion::Parks;
            out.rule_case = 3;
        }
        return out;
    }
    out.branch = s.written;
    out.motion = w > 0 ? Motion::Leaves : Motion::Parks;
    if (o < 0) {
        out.rule_case = 6;
        out.more_than_one_solution = true;
    } else {
        out.rule_case = w > 0 ? 4 : 5;
    }
    return out;
}

} // namespace bngsim::crossing

#endif // BNGSIM_CROSSING_RECORD_HPP
