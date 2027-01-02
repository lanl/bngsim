// bngsim/tests/test_held_parts.cpp: the parts of the held engine that need no model
// (docs/development/held-engine.md): the search for when a trigger turns, the search for where
// a condition on the time crosses, whether the order of two crossings matters, the stops of a run,
// and the time the solver keeps.
//
// Each expected value is worked out by hand from the small case beside it. What the parts do
// together, in a run, is what python/tests/test_held_*.py checks.

#include "held_clock_search.hpp"
#include "held_engine.hpp"
#include "held_order.hpp"
#include "held_schedule.hpp"
#include "held_turn_search.hpp"
#include "held_turns.hpp"
#include "solver_clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace bngsim;
using namespace bngsim::held;
using Vec = std::vector<double>;

static int tests_run = 0;
static int tests_passed = 0;
static const double kNaN = std::numeric_limits<double>::quiet_NaN();
static const double kInf = std::numeric_limits<double>::infinity();

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cout << "    CHECK failed: " #cond " (line " << __LINE__ << ")\n";                \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK_REFUSED(expr)                                                                        \
    do {                                                                                           \
        bool refused = false;                                                                      \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const std::invalid_argument &) {                                                  \
            refused = true;                                                                        \
        }                                                                                          \
        if (!refused) {                                                                            \
            std::cout << "    CHECK_REFUSED failed: " #expr " (line " << __LINE__ << ")\n";        \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define RUN_TEST(func)                                                                             \
    do {                                                                                           \
        ++tests_run;                                                                               \
        std::cout << "  " << #func << "... " << std::flush;                                        \
        int rc = 1;                                                                                \
        try {                                                                                      \
            rc = func();                                                                           \
        } catch (const std::exception &e) {                                                        \
            std::cout << "threw: " << e.what() << " ";                                             \
        }                                                                                          \
        if (rc == 0) {                                                                             \
            ++tests_passed;                                                                        \
            std::cout << "OK" << std::endl;                                                        \
        } else {                                                                                   \
            std::cout << "FAILED" << std::endl;                                                    \
        }                                                                                          \
    } while (0)

static bool near(double got, double want, double rtol) {
    return std::fabs(got - want) <= rtol * std::fabs(want);
}

// ── A host and an integrator that are only asked what a test gives them ──────────────────────

[[noreturn]] static void not_asked() { throw std::logic_error("not asked in this test"); }

// Holds the slots, and takes two times within 1e-9 of each other as one instant.
class SlotsHost : public Host {
  public:
    explicit SlotsHost(Vec slots) : slots_(std::move(slots)) {}

    void flip(const std::vector<HeldFlip> &flips) override {
        for (const HeldFlip &fl : flips)
            slots_[static_cast<std::size_t>(fl.slot)] = fl.value;
    }
    double branch(int slot) const override { return slots_[static_cast<std::size_t>(slot)]; }
    bool one_instant(double a, double b) const override { return std::fabs(a - b) <= 1e-9; }
    bool update_dependents(double, const double *, bool &) override { return false; }

    void row_branches(const std::vector<HeldFlip> &) override { not_asked(); }
    bool read_at_row(double, const double *) override { not_asked(); }
    void row(int, double, const double *, const double *) override { not_asked(); }
    void in_band(double, double, const double *) override { not_asked(); }
    void require_finite(double, const double *, const double *, const double *) override {
        not_asked();
    }
    void require_finite_before(double, const double *, const double *,
                               const std::vector<HeldFlip> &) override {
        not_asked();
    }
    void tick() override { not_asked(); }
    int n_roots() const override { not_asked(); }
    double eval_root(int, double, const double *) override { not_asked(); }
    void eval_roots(double, const double *, Vec &) override { not_asked(); }
    void eval_root_grad(int, double, const double *, std::vector<int> &, Vec &, double &,
                        bool) override {
        not_asked();
    }
    double eval_roundn_scale(int, int, double, const double *) override { not_asked(); }
    void sync_root_cells(double, const double *) override { not_asked(); }
    void check_departing_refusals(double, const double *, const std::vector<RootHit> &) override {
        not_asked();
    }
    void check_departing_instant_refusals(double, const double *, const HeldInstant &,
                                          const HeldClocks *) override {
        not_asked();
    }
    void check_rest(double, double, double, const double *, bool,
                    const std::vector<RootHit> &) override {
        not_asked();
    }
    [[noreturn]] void refuse_slide(double, const std::vector<int> &) override { not_asked(); }
    [[noreturn]] void refuse_branch_not_unique(double, const std::vector<int> &) override {
        not_asked();
    }
    int n_events() const override { not_asked(); }
    bool init_events_at_start(double, const double *, std::vector<int> &) override { not_asked(); }
    void finish_events_at_start(double, const double *, bool) override { not_asked(); }
    double next_pending_event_time() const override { not_asked(); }
    void on_event_advance(double, const double *, bool) override { not_asked(); }
    void on_event_step(double, const double *) override { not_asked(); }
    bool trigger_turns_on(int, double, const double *, double) override { not_asked(); }
    std::vector<char> read_triggers(double, const double *) override { not_asked(); }
    std::vector<char> triggers_held() const override { not_asked(); }
    void hold_triggers(std::vector<signed char>) override { not_asked(); }
    bool fire_events(double, double *, const std::vector<HeldEventStop> &,
                     const std::vector<RootHit> &, const std::vector<int> &, double, bool,
                     const std::function<void(int)> &, std::vector<int> &,
                     std::vector<HeldEventFireInfo> *) override {
        not_asked();
    }
    bool event_moves_schedule(int) const override { not_asked(); }
    HeldRescheduleResult reschedule(double, double, const double *, const double *,
                                    const std::vector<int> &, bool,
                                    const std::vector<int> &) override {
        not_asked();
    }
    bool timer_stops(double, double, const double *, const std::vector<int> &,
                     std::vector<TimerStop> &) override {
        not_asked();
    }
    void go_on_from(double /*t*/, const double * /*x*/) override { not_asked(); }
    void note_event_on_surface(double, const double *, int) override { not_asked(); }
    ColumnsHost &columns() override { not_asked(); }

  private:
    Vec slots_;
};

// One species with two sensitivity columns, whose flow is `flow` of slots 0 and 1.
class OneFlow : public Integrator {
  public:
    using Flow = double (*)(double, double);
    OneFlow(const Host &host, Flow flow) : host_(host), flow_(flow) {}

    int size() const override { return 1; }
    int columns() const override { return 2; }
    bool flows(double, const double *, double *f, const double *, double *) override {
        f[0] = flow_(host_.branch(0), host_.branch(1));
        return true;
    }
    void parameters_changed() override {}

    double time() const override { not_asked(); }
    double *state() override { not_asked(); }
    const double *sensitivities() override { not_asked(); }
    AdvanceResult advance(double, double) override { not_asked(); }
    void restart(double, const double *, const double *) override { not_asked(); }
    bool too_close(double) const override { not_asked(); }

  private:
    const Host &host_;
    Flow flow_;
};

// ── When a trigger turns, and how that moves ─────────────────────────────────────────────────

int test_a_turn_is_found_to_the_clocks_rounding() {
    const TurnSearch search(2.0, 1e-3);
    const double at = 1.234e-5;
    const std::optional<double> found =
        search.find([&](double, double dt) { return dt >= at; }, 0.0, 0.0);
    CHECK(found.has_value());
    CHECK(near(*found, at, 1e-15));
    return 0;
}

int test_a_turn_past_the_reach_is_not_found() {
    const TurnSearch search(2.0, 1e-3);
    CHECK(!search.find([](double, double dt) { return dt >= 2e-3; }, 0.0, 0.0).has_value());
    CHECK(!search.find([](double, double) { return true; }, 0.0, 0.0).has_value());
    return 0;
}

// `floor(X) >= 3` as X, at 3, rises by 0.7 a time unit. X moved by δ gets there δ/0.7 sooner.
int test_the_time_of_a_step_moves_with_what_it_steps_on() {
    const auto holds = [](double by, double dt) { return std::floor(3.0 + by + 0.7 * dt) >= 3.0; };
    const std::optional<double> speed = TurnSearch(1.0, 1.0).speed(holds, 0.0, 1e-3, 1e-9, 0.0);
    CHECK(speed.has_value());
    CHECK(near(*speed, -1.0 / 0.7, 1e-9));
    return 0;
}

// `piecewise(X, Y > 1, 0) >= 2` as Y, at 1, rises by 0.3 a time unit and X is 5.
int test_the_time_of_a_jump_over_the_threshold_is_set_by_what_makes_it_jump() {
    const auto holds = [](double x, double y) { return (y > 1.0 ? x : 0.0) >= 2.0; };
    const TurnSearch search(1.0, 1.0);
    const std::optional<double> of_y =
        search.speed([&](double by, double dt) { return holds(5.0, 1.0 + by + 0.3 * dt); }, 0.0,
                     1e-3, 1e-9, 0.0);
    CHECK(of_y.has_value());
    CHECK(near(*of_y, -1.0 / 0.3, 1e-9));
    const std::optional<double> of_x =
        search.speed([&](double by, double dt) { return holds(5.0 + by, 1.0 + 0.3 * dt); }, 0.0,
                     1e-3, 1e-9, 0.0);
    CHECK(of_x.has_value());
    CHECK(std::fabs(*of_x) < 1e-9);
    return 0;
}

// `max(X, Y) >= 3` as both reach 3 together. X moved up gets there sooner, and moved down leaves
// Y to get there: the time has no derivative.
int test_a_time_set_by_two_things_at_once_has_no_speed() {
    const auto holds = [](double by, double dt) {
        return std::fmax(3.0 + by + dt, 3.0 + dt) >= 3.0;
    };
    CHECK(!TurnSearch(1.0, 1.0).speed(holds, 0.0, 1e-3, 1e-9, 0.0).has_value());
    return 0;
}

// A trigger that holds while floor(X) is odd, as X reaches 3 at a speed of 1. Moved by 2, a
// whole period, it turns at the same time again, at another of its turns.
int test_a_trigger_that_repeats_is_not_given_the_speed_of_another_turn() {
    const auto holds = [](double by, double dt) {
        return std::fmod(std::floor(3.0 + by + dt), 2.0) == 1.0;
    };
    const std::optional<double> speed = TurnSearch(1.0, 0.9).speed(holds, 0.0, 2.0, 1e-9, 0.0);
    CHECK(speed.has_value());
    CHECK(near(*speed, -1.0, 1e-9));
    return 0;
}

// 1e9 cells that grow by 1 a time unit, and one more that grows by half of itself. A move of a
// millionth of a cell shifts the turn by a time in which the many go up by a few of their own
// roundings, and less than one of those leaves them where they are: the one cell alone then sets
// the time, at 3 times its speed.
int test_a_shift_the_many_do_not_feel_is_none() {
    const auto holds = [](double by, double dt) {
        const double many = 1e9 + dt;
        return (many - 1e9) + (1.0 + by) * std::exp(0.5 * dt) >= 1.0;
    };
    const double grain = std::ldexp(1.0, -23) / 1.5; // the time of one rounding of 1e9
    const TurnSearch search(1.0, 1.0);
    const std::optional<double> speed = search.speed(holds, 0.0, 1e-6, 1e-12, grain);
    CHECK(speed.has_value());
    CHECK(near(*speed, -1.0 / 1.5, 0.05));
    return 0;
}

// ── Whether the order of two crossings matters ───────────────────────────────────────────────

int test_two_speeds_agree_to_within_rounding_only() {
    CHECK(taus_agree(0.1 + 0.2, 0.3));
    CHECK(taus_agree(0.0, 0.0));
    CHECK(!taus_agree(1.0, 1.0 + 1e-12));
    CHECK(!taus_agree(0.0, 1e-300));
    CHECK(!taus_agree(kNaN, kNaN));
    CHECK(!taus_agree(kInf, kInf));
    CHECK(!taus_agree(kInf, 1.0));
    return 0;
}

int test_a_bend_moves_at_the_speed_of_its_crossing() {
    const HeldFlip jump{0, 1.0, true, {2.0, 0.0, kNaN}, {2.0, 3.0, 4.0}};
    const HeldFlip bend{1, 1.0, true, {}, {5.0, 0.0, 0.0}};
    CHECK(rate_of(jump, 0) == 2.0);
    CHECK(rate_of(jump, 1) == 3.0);
    CHECK(std::isnan(rate_of(jump, 2))); // no derivative there, whatever `moves` says
    CHECK(tau_of(bend, 0) == 0.0);
    CHECK(rate_of(bend, 0) == 5.0);
    CHECK(rate_of(HeldFlip{2, 1.0, true, {}, {}}, 0) == 0.0);
    return 0;
}

int test_crossings_that_move_alike_are_one_group() {
    const Vec rates = {0.3, 1.0, 0.1 + 0.2, 1.0};
    const std::vector<RateGroup> groups =
        grouped({0, 1, 2, 3}, [&](std::size_t k) { return rates[k]; });
    CHECK(groups.size() == 2);
    CHECK((groups[0].members == std::vector<std::size_t>{0, 2}));
    CHECK((groups[1].members == std::vector<std::size_t>{1, 3}));
    return 0;
}

int test_changes_that_add_commute_and_those_that_multiply_do_not() {
    CHECK((CornerFlows{{1.0}, {3.0}, {5.0}, {7.0}}.commute()));
    CHECK((CornerFlows{{0.1}, {0.3}, {0.4}, {0.6}}.commute())); // but for rounding
    CHECK(!(CornerFlows{{1.0}, {2.0}, {3.0}, {6.0}}.commute()));
    CHECK(!(CornerFlows{{1.0, 1.0}, {3.0, 2.0}, {5.0, 3.0}, {7.0, 6.0}}.commute()));
    CHECK(!(CornerFlows{{kInf}, {1.0}, {1.0}, {1.0}}.commute()));
    CHECK(flows_agree({1.0, 0.1 + 0.2}, {1.0, 0.3}));
    CHECK(!flows_agree({1.0, 2.0}, {1.0, 2.1}));
    return 0;
}

// Slot 0 goes from 1 to 2 and slot 1 from 1 to 3. Column 0 moves the two alike, column 1 apart.
static Flips flip_of(int slot, double value, Vec tau) {
    Flips flips;
    flips.add(HeldFlip{slot, value, true, tau, tau}, 1.0);
    return flips;
}

int test_the_order_of_two_switches_matters_only_where_they_do_not_add() {
    const double x = 0.0;
    const Flips a = flip_of(0, 2.0, {1.0, 1.0});
    const Flips b = flip_of(1, 3.0, {1.0, 0.0});
    SlotsHost host({2.0, 3.0});

    OneFlow sum(host, [](double p, double q) { return p + q; });
    std::vector<int> at_a_tie;
    check_order(sum, host, 1.0, &x, a, b, at_a_tie);
    CHECK(at_a_tie.empty());

    OneFlow product(host, [](double p, double q) { return p * q; });
    check_order(product, host, 1.0, &x, a, b, at_a_tie);
    CHECK((at_a_tie == std::vector<int>{1}));

    // It leaves the slots as it found them, one that something else has set since among them.
    host.flip({HeldFlip{1, 4.0, true, {}, {}}});
    check_order(product, host, 1.0, &x, a, b, at_a_tie);
    CHECK(host.branch(0) == 2.0 && host.branch(1) == 4.0);
    return 0;
}

int test_a_switch_that_crosses_again_has_no_order_with_itself() {
    const double x = 0.0;
    SlotsHost host({3.0, 2.0});
    OneFlow product(host, [](double p, double q) { return p * q; });
    Flips both = flip_of(0, 2.0, {1.0, 1.0});
    both.add(HeldFlip{1, 2.0, true, {1.0, 1.0}, {1.0, 1.0}}, 1.0);
    std::vector<int> at_a_tie;
    check_order(product, host, 1.0, &x, both, flip_of(0, 3.0, {0.0, 0.0}), at_a_tie);
    CHECK(at_a_tie.empty());
    return 0;
}

int test_a_run_remembers_its_last_eight_instants() {
    std::vector<int> recent;
    for (int k = 0; k < 10; ++k)
        remember_instant(recent, k);
    CHECK((recent == std::vector<int>{2, 3, 4, 5, 6, 7, 8, 9}));
    return 0;
}

// ── The stops of a run ───────────────────────────────────────────────────────────────────────

static HeldInstant turning(double t, int slot, double value, int rounding = 0) {
    HeldInstant in;
    in.t = t;
    in.flips.push_back(HeldFlip{slot, value, true, {}, {}, rounding});
    return in;
}

static HeldInstant firing(double t, int event, bool strict) {
    HeldInstant in;
    in.t = t;
    HeldEventStop st;
    st.event_idx = event;
    st.moved_from_crossing = strict;
    in.event_stops.push_back(st);
    return in;
}

// The stops `schedule` has still to come, each with the clocks it may have to land.
static std::vector<Stop> rest_of(StopSchedule schedule) {
    std::vector<Stop> out;
    for (; schedule.has_next(); schedule.advance())
        out.push_back(schedule.next());
    return out;
}

int test_the_stops_are_the_instants_and_the_pulses_in_order() {
    HeldPlan plan;
    plan.instants = {turning(1.0, 0, 2.0), turning(3.0, 0, 1.0)};
    plan.stops = {4.0, 3.0, 2.0, 0.0};
    StopSchedule schedule(plan, 0.0);
    // The pulse at the start is none, and the one at 3 is one stop with the instant there.
    const Vec times = {1.0, 2.0, 3.0, 4.0};
    const std::vector<bool> pulses = {false, true, true, true};
    for (std::size_t k = 0; k < times.size(); ++k) {
        CHECK(schedule.has_next() && schedule.next_time() == times[k]);
        CHECK(schedule.peek()->pulse == pulses[k]);
        CHECK((schedule.peek()->instant != nullptr) == (k % 2 == 0));
        schedule.advance();
    }
    CHECK(!schedule.has_next() && schedule.peek() == nullptr && schedule.next_time() == kInf);
    return 0;
}

int test_a_plan_out_of_order_is_refused() {
    HeldPlan plan;
    plan.instants = {turning(2.0, 0, 2.0), turning(1.0, 0, 1.0)};
    CHECK_REFUSED(StopSchedule(plan, 0.0));
    plan.instants = {turning(1.0, 0, 2.0)};
    CHECK_REFUSED(StopSchedule(plan, 1.0));
    return 0;
}

// Event 0 fires at 1, and event 1 a rounding error later. They are read together, unless event 1
// is strict, whose trigger does not hold yet at 1.
int test_events_a_rounding_error_apart_are_read_together() {
    const SlotsHost host({});
    const double later = std::nextafter(1.0, 2.0);
    for (const bool strict : {false, true}) {
        HeldPlan plan;
        plan.instants = {firing(1.0, 0, false), firing(later, 1, strict), firing(2.0, 2, false)};
        StopSchedule schedule(plan, 0.0);
        const std::vector<HeldEventStop> here = schedule.peek()->instant->event_stops;
        schedule.advance();
        const std::vector<HeldEventStop> &read = schedule.event_stops(here, 1.0, host);
        CHECK(read.size() == (strict ? 1U : 2U));
        CHECK(read[0].event_idx == 0 && !read[0].to_come);
        if (!strict)
            CHECK(read[1].event_idx == 1 && read[1].to_come);
        schedule.advance();
        CHECK(schedule.event_stops(here, later, host).size() == 1); // the one at 2 is not here
    }
    return 0;
}

// An event at 1 gives the rest of the run a new plan. The switch of slot 1, due a rounding error
// later, is not in it, for the new plan starts past that crossing: it still turns.
// An instant is moved to another time, or some of its events alone, and is one with what is there.
int test_an_instant_is_moved_to_where_it_is_taken() {
    HeldPlan plan;
    plan.clocks = HeldClocks{0.0, {4}, {10.0}, {2.0}};
    plan.instants = {firing(1.0, 0, false), turning(2.0, 0, 2.0), turning(3.0, 1, 2.0)};
    plan.instants[0].flips = turning(1.0, 2, 5.0).flips;
    plan.instants[0].event_stops.push_back(firing(1.0, 1, true).event_stops[0]);
    plan.instants[0].lands_clocks = true;
    plan.event_meta.resize(2);
    const auto all = [](const HeldEventStop &) { return true; };
    const auto strict = [](const HeldEventStop &st) { return st.moved_from_crossing; };

    StopSchedule alone(plan, 0.0);
    CHECK(alone.after(1.0)->t == 2.0 && alone.after(3.0) == nullptr);
    alone.move(1.0, 1.5, all, true);
    std::vector<Stop> left = rest_of(alone);
    CHECK(left.size() == 3 && left[0].t == 1.5 && left[1].t == 2.0 && left[2].t == 3.0);
    CHECK(left[0].instant->event_stops.size() == 2 && sets(left[0].instant->flips, 2));
    CHECK(left[0].clocks != nullptr && left[0].clocks->at(0, 3.0) == 16.0);

    StopSchedule joined(plan, 0.0);
    joined.move(1.0, 2.0, all, true);
    left = rest_of(joined);
    CHECK(left.size() == 2 && left[0].t == 2.0 && left[1].t == 3.0);
    CHECK(left[0].instant->event_stops.size() == 2);
    CHECK(sets(left[0].instant->flips, 0) && sets(left[0].instant->flips, 2));

    // One event alone: the other, and the switch, stay.
    StopSchedule parted(plan, 0.0);
    parted.move(1.0, 1.5, strict, false);
    left = rest_of(parted);
    CHECK(left.size() == 4 && left[0].t == 1.0 && left[1].t == 1.5);
    CHECK(left[0].instant->event_stops.size() == 1 && sets(left[0].instant->flips, 2));
    CHECK(left[0].instant->event_stops[0].event_idx == 0 && left[0].clocks != nullptr);
    CHECK(left[1].instant->event_stops.size() == 1 && left[1].instant->flips.empty());
    CHECK(left[1].instant->event_stops[0].event_idx == 1);

    StopSchedule there(plan, 0.0);
    there.move(1.0, 1.0, all, true);
    CHECK(there.same_rest(StopSchedule(plan, 0.0)));
    return 0;
}

int test_a_new_plan_does_not_lose_a_crossing_still_due() {
    const SlotsHost host({1.0, 1.0});
    const double later = std::nextafter(1.0, 2.0);
    HeldPlan plan;
    plan.instants = {firing(1.0, 0, false), turning(later, 1, 2.0), turning(5.0, 0, 2.0)};
    plan.event_meta.resize(1);
    plan.event_meta[0].moved_slots = {0};
    StopSchedule schedule(plan, 0.0);
    schedule.took(*schedule.peek()->instant, host);
    schedule.advance();
    HeldRescheduleResult next;
    next.instants = {turning(3.0, 0, 2.0)};
    schedule.replace_after(1.0, std::move(next), {0}, plan, host);
    std::vector<Stop> left = rest_of(schedule);
    CHECK(left.size() == 2);
    CHECK(left[0].t == later && sets(left[0].instant->flips, 1));
    CHECK(left[1].t == 3.0 && sets(left[1].instant->flips, 0));

    // Unless the event moved that switch: then the new plan has it where it is.
    plan.event_meta[0].moved_slots = {0, 1};
    StopSchedule moved(plan, 0.0);
    moved.took(*moved.peek()->instant, host);
    moved.advance();
    HeldRescheduleResult other;
    other.instants = {turning(3.0, 0, 2.0)};
    moved.replace_after(1.0, std::move(other), {0}, plan, host);
    left = rest_of(moved);
    CHECK(left.size() == 1 && left[0].t == 3.0);
    return 0;
}

// The switch of slot 1 turned at 1. The new plan, from a clock that stands a little short of it,
// has the crossing again: the run does not take it twice.
int test_a_new_plan_does_not_repeat_a_crossing_taken() {
    const SlotsHost host({1.0, 1.0});
    HeldPlan plan;
    HeldInstant first = turning(1.0, 1, 2.0);
    first.event_stops = firing(1.0, 0, false).event_stops;
    plan.instants = {first, turning(6.0, 1, 1.0)};
    plan.event_meta.resize(1);
    plan.event_meta[0].moved_slots = {0};
    StopSchedule schedule(plan, 0.0);
    schedule.took(first, host);
    schedule.advance();
    HeldRescheduleResult next;
    next.instants = {turning(1.0 + 1e-12, 1, 2.0), turning(3.0, 0, 2.0), turning(6.0, 1, 1.0)};
    schedule.replace_after(1.0, std::move(next), {0}, plan, host);
    const std::vector<Stop> left = rest_of(schedule);
    CHECK(left.size() == 2);
    CHECK(left[0].t == 3.0 && left[1].t == 6.0);
    return 0;
}

// The clocks a stop may have to land stand where the plan in hand has them. An instant of the
// last plan's, still due, has them where that plan did.
int test_a_stop_has_the_clocks_of_the_plan_it_is_from() {
    const SlotsHost host({1.0, 1.0, 1.0});
    const double later = std::nextafter(1.0, 2.0);
    HeldPlan plan;
    plan.clocks = HeldClocks{0.0, {4}, {10.0}, {2.0}};
    plan.instants = {firing(1.0, 0, false), turning(later, 1, 2.0), turning(5.0, 0, 2.0),
                     turning(6.0, 2, 2.0)};
    plan.instants[1].lands_clocks = plan.instants[2].lands_clocks = true;
    plan.event_meta.resize(1);
    plan.event_meta[0].moved_slots = {0};
    StopSchedule schedule(plan, 0.0);
    CHECK(schedule.next().clocks == nullptr); // it sets nothing the system reads
    schedule.took(*schedule.peek()->instant, host);
    schedule.advance();
    CHECK(schedule.next().clocks != nullptr && schedule.next().clocks->at(0, 3.0) == 16.0);

    HeldRescheduleResult next;
    next.whole = false;
    next.gone = {later, 5.0}; // it starts past the one at `later`
    next.instants = {turning(3.0, 0, 2.0)};
    next.instants[0].lands_clocks = true;
    next.clocks = HeldClocks{1.0, {4}, {0.0}, {3.0}};
    schedule.replace_after(1.0, std::move(next), {0}, plan, host);
    const std::vector<Stop> left = rest_of(schedule);
    CHECK(left.size() == 3 && left[0].t == later && left[1].t == 3.0 && left[2].t == 6.0);
    CHECK(left[0].clocks != nullptr && left[0].clocks->at(0, 3.0) == 16.0);
    CHECK(left[1].clocks != nullptr && left[1].clocks->at(0, 3.0) == 6.0);
    CHECK(left[2].clocks == nullptr);
    return 0;
}

// ── A replan that hands over only what changed (#2435) ───────────────────────────────────────

// A plan of a few switches and events, as a replan would work it out: by time, the instants.
using Rest = std::map<double, HeldInstant>;

static bool same_instant(const HeldInstant &a, const HeldInstant &b) {
    const auto flips = [](const std::vector<HeldFlip> &x, const std::vector<HeldFlip> &y) {
        return std::equal(x.begin(), x.end(), y.begin(), y.end(),
                          [](const HeldFlip &p, const HeldFlip &q) {
                              return p.slot == q.slot && p.value == q.value;
                          });
    };
    return a.t == b.t && a.lands_clocks == b.lands_clocks && flips(a.flips, b.flips) &&
           flips(a.row_flips, b.row_flips) &&
           std::equal(a.event_stops.begin(), a.event_stops.end(), b.event_stops.begin(),
                      b.event_stops.end(), [](const HeldEventStop &p, const HeldEventStop &q) {
                          return p.event_idx == q.event_idx && p.strict == q.strict;
                      });
}

static bool same_stops(const std::vector<Stop> &a, const std::vector<Stop> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Stop &x, const Stop &y) {
        if (x.t != y.t || x.pulse != y.pulse || (x.instant == nullptr) != (y.instant == nullptr) ||
            (x.clocks == nullptr) != (y.clocks == nullptr))
            return false;
        return (x.instant == nullptr || same_instant(*x.instant, *y.instant)) &&
               (x.clocks == nullptr || x.clocks->at(0, x.t) == y.clocks->at(0, y.t));
    });
}

// Draws plans of 4 switches and 3 events on a coarse grid of times, with some a rounding error
// after a grid time, so that a crossing is often still due where an event fires, or just taken.
class Plans {
  public:
    explicit Plans(unsigned seed) : draw_(seed) {}

    int below(int n) { return static_cast<int>(draw_() % static_cast<unsigned>(n)); }

    // A crossing or two more at times after `t`.
    void add(Rest &rest, double t) {
        for (int k = 1 + below(3); k > 0; --k) {
            double at = std::floor(t) + below(6);
            at += below(3) == 0 ? 1e-10 * (1 + below(4)) : 0.0;
            if (!(at > t))
                continue;
            HeldInstant &in = rest.try_emplace(at).first->second;
            in.t = at;
            if (below(2) == 0) {
                const int slot = below(4);
                if (sets(in.flips, slot))
                    continue;
                in.flips.push_back(HeldFlip{slot, double(below(3)), true, {}, {}});
                if (below(2) == 0)
                    in.row_flips.push_back(HeldFlip{slot, 7.0, true, {}, {}});
                in.lands_clocks = true;
            } else {
                HeldEventStop st;
                st.event_idx = below(3);
                in.event_stops.push_back(st);
            }
        }
    }

    // `rest` after `t`, with some of its instants gone or changed, and some more.
    Rest after(const Rest &rest, double t) {
        Rest next;
        for (const auto &[at, in] : rest)
            if (at > t && below(4) != 0)
                next.emplace(at, in);
        add(next, t);
        return next;
    }

  private:
    std::mt19937 draw_;
};

static std::vector<HeldInstant> listed(const Rest &rest) {
    std::vector<HeldInstant> out;
    for (const auto &[t, in] : rest)
        out.push_back(in);
    return out;
}

// Two runs take the same stops and the same replans, one handed the whole rest of the plan and the
// other only what changed in it. They have the same stops all along, where a crossing just taken
// comes again, one still due is kept, and the next replan finds either as the run left it.
int test_a_plan_changed_in_part_is_the_plan_given_whole() {
    const SlotsHost host({1.0, 1.0, 1.0, 1.0});
    int replans = 0;
    int parts = 0;
    int amended = 0;
    for (unsigned seed = 0; seed < 400; ++seed) {
        Plans plans(seed);
        Rest rest;
        for (int k = 0; k < 6; ++k)
            plans.add(rest, 2.0 * k);
        HeldPlan plan;
        plan.instants = listed(rest);
        plan.stops = {1.5, 3.0, 8.0};
        plan.clocks = HeldClocks{0.0, {0}, {0.5}, {1.25}};
        plan.event_meta.resize(3);
        plan.event_meta[0].moved_slots = {0};
        plan.event_meta[1].moved_triggers = {1};
        StopSchedule whole(plan, 0.0);
        StopSchedule part(plan, 0.0);
        bool first = true;
        while (whole.has_next()) {
            const Stop at = whole.next();
            CHECK(same_stops({at}, {part.next()}));
            for (StopSchedule *run : {&whole, &part}) {
                if (at.instant != nullptr)
                    run->took(*at.instant, host);
                run->advance();
            }
            if (plans.below(2) == 0)
                continue;
            const Rest next = plans.after(rest, at.t);
            HeldRescheduleResult all;
            all.instants = listed(next);
            all.stops = {at.t + 0.25, 8.0};
            all.clocks = HeldClocks{at.t, {0}, {double(plans.below(5))}, {0.75}};
            HeldRescheduleResult changed = all;
            if (!first) {
                changed.whole = false;
                changed.instants.clear();
                for (const auto &[t, in] : rest)
                    if (t > at.t && next.count(t) == 0)
                        changed.gone.push_back(t);
                for (const auto &[t, in] : next)
                    if (rest.count(t) == 0 || !same_instant(rest.at(t), in) || plans.below(5) == 0)
                        changed.instants.push_back(in);
                parts += changed.instants.size() < all.instants.size() ? 1 : 0;
            }
            const std::vector<int> fired = {plans.below(3)};
            whole.replace_after(at.t, std::move(all), fired, plan, host);
            part.replace_after(at.t, std::move(changed), fired, plan, host);
            rest = next;
            first = false;
            ++replans;
            const std::vector<Stop> left = rest_of(whole);
            CHECK(same_stops(left, rest_of(part)));
            std::size_t as_planned = 0;
            for (const Stop &stop : left)
                if (stop.instant != nullptr && rest.count(stop.t) != 0 &&
                    same_instant(*stop.instant, rest.at(stop.t)))
                    ++as_planned;
            amended += as_planned < rest.size() ? 1 : 0;
        }
        CHECK(!part.has_next());
    }
    // Not vacuous: many replans hand over a part, and the run amends many.
    CHECK(replans > 1000 && parts > 500 && amended > 200);
    return 0;
}

// ── The stops of the timers, which the run places itself (issue #2477) ────────────────────────

static HeldEventStop trigger_stop(int event, bool strict = false, bool stays = false) {
    HeldEventStop st;
    st.event_idx = event;
    st.strict = strict;
    st.stays = stays;
    return st;
}

static HeldInstant firing_with(double t, std::vector<HeldEventStop> stops) {
    HeldInstant in;
    in.t = t;
    in.event_stops = std::move(stops);
    return in;
}

// Event 0 is a timer: a fire sets the time its own trigger counts from. Events 1 and 2 move
// nothing; event 3 moves a switch.
static HeldPlan plan_with_a_timer() {
    HeldPlan plan;
    plan.event_meta.resize(4);
    plan.event_meta[0].moved_triggers = {0};
    plan.event_meta[0].moves_schedule = true;
    plan.event_meta[3].moved_slots = {0};
    plan.event_meta[3].moves_schedule = true;
    return plan;
}

// The stops of a run that the first replan, at `t`, gave the instants `rest`.
static StopSchedule replanned(const HeldPlan &plan, double t, std::vector<HeldInstant> rest,
                              const Host &host, std::vector<double> pulses = {}) {
    StopSchedule schedule(plan, t);
    HeldRescheduleResult next;
    next.instants = std::move(rest);
    next.stops = std::move(pulses);
    schedule.replace_after(t, std::move(next), {0}, plan, host);
    return schedule;
}

int test_a_timer_moves_to_where_the_run_places_it() {
    const SlotsHost host({1.0});
    const HeldPlan plan = plan_with_a_timer();
    StopSchedule schedule = replanned(plan, 1.0,
                                      {firing_with(2.0, {trigger_stop(0)}), turning(2.5, 0, 2.0),
                                       firing_with(4.0, {trigger_stop(1)})},
                                      host);
    // Its fire at 1.5 (an event of its own, say) puts its next one at 3.
    CHECK(schedule.place_timers(1.5, {0}, {0}, {{3.0, trigger_stop(0)}}, plan));
    std::vector<Stop> left = rest_of(schedule);
    CHECK(left.size() == 3);
    CHECK(left[0].t == 2.5 && sets(left[0].instant->flips, 0));
    CHECK(left[1].t == 3.0 && left[1].instant->event_stops.size() == 1 &&
          left[1].instant->event_stops[0].event_idx == 0);
    CHECK(left[2].t == 4.0);

    // The next replan is of what the plan had before: it takes out 2.0, which has gone already,
    // and has nothing to say of 3.0.
    HeldRescheduleResult next;
    next.whole = false;
    next.gone = {2.0};
    next.instants = {firing_with(5.0, {trigger_stop(0)})};
    schedule.replace_after(1.75, std::move(next), {0}, plan, host);
    left = rest_of(schedule);
    CHECK(left.size() == 3);
    CHECK(left[0].t == 2.5 && left[1].t == 4.0 && left[2].t == 5.0);
    return 0;
}

// Whether the run may put a stop of the timer at `t`, among the instants `rest`. Where it may
// not, the schedule is as it was.
static bool placed_at(double t, const std::vector<HeldInstant> &rest,
                      std::vector<double> pulses = {}, HeldEventStop stop = trigger_stop(0)) {
    const SlotsHost host({1.0});
    const HeldPlan plan = plan_with_a_timer();
    StopSchedule schedule = replanned(plan, 1.0, rest, host, std::move(pulses));
    const StopSchedule before = schedule;
    const bool placed = schedule.place_timers(1.5, {0}, {0}, {{t, stop}}, plan);
    return placed || !schedule.same_rest(before);
}

int test_a_timer_close_to_another_stop_is_the_plans_to_place() {
    const std::vector<HeldInstant> a_switch = {firing_with(2.0, {trigger_stop(0)}),
                                               turning(3.0, 0, 2.0)};
    CHECK(placed_at(3.5, a_switch));
    CHECK(!placed_at(3.0, a_switch));
    CHECK(!placed_at(std::nextafter(3.0, 9.0), a_switch));
    CHECK(!placed_at(3.0 + 1e-12, a_switch));
    CHECK(!placed_at(3.0 - 1e-12, a_switch));
    CHECK(placed_at(3.0 + 1e-11, a_switch));
    // Next to another event's stop, too.
    CHECK(!placed_at(3.0, {firing_with(3.0, {trigger_stop(1)})}));
    CHECK(!placed_at(3.0 + 1e-12, {firing_with(3.0, {trigger_stop(1)})}));
    // Its stop at 2 is to go, and that instant is a switch's as well.
    HeldInstant shared = turning(2.0, 0, 2.0);
    shared.event_stops = {trigger_stop(0)};
    CHECK(!placed_at(3.0, {shared}));
    CHECK(placed_at(2.0, {shared})); // it stays where it was: nothing changes
    // And next to a smooth pulse's.
    CHECK(!placed_at(2.75, a_switch, {2.75}));
    return 0;
}

int test_timers_are_the_plans_to_place_where_the_last_replan_was_put_right() {
    const SlotsHost host({1.0, 1.0});
    const HeldPlan plan = plan_with_a_timer();
    // The run took slot 1's switch at 1, and the replan there has it again a rounding later.
    HeldPlan first = plan;
    first.instants = {turning(1.0, 1, 2.0), turning(6.0, 1, 1.0)};
    StopSchedule schedule(first, 0.0);
    // Before the run's first replan it has no list of what crosses where.
    CHECK(!schedule.place_timers(0.5, {0}, {0}, {{3.0, trigger_stop(0)}}, first));
    schedule.took(*schedule.peek()->instant, host);
    schedule.advance();
    HeldRescheduleResult next;
    next.instants = {turning(1.0 + 1e-13, 1, 2.0), turning(6.0, 1, 1.0)};
    schedule.replace_after(1.0, std::move(next), {0}, first, host);
    CHECK(rest_of(schedule).size() == 1); // it is not taken twice
    CHECK(!schedule.place_timers(1.5, {0}, {0}, {{3.0, trigger_stop(0)}}, first));
    return 0;
}

// Event 1, which stands true after its fire, has no stop held at its next crossing. That is the
// plan's to see to; where it crosses no more, there is nothing to see to.
int test_an_event_that_may_stand_after_its_fire_leaves_the_timers_to_the_plan() {
    const SlotsHost host({1.0});
    const HeldPlan plan = plan_with_a_timer();
    StopSchedule schedule =
        replanned(plan, 1.0, {firing_with(2.0, {trigger_stop(1)}), turning(5.0, 0, 2.0)}, host);
    CHECK(!schedule.place_timers(1.5, {0, 1}, {0}, {{3.0, trigger_stop(0)}}, plan));
    // Nor is there one to place from while the run has a stop to take.
    CHECK(!schedule.place_timers(2.0, {0}, {0}, {{3.0, trigger_stop(0)}}, plan));
    schedule.took(*schedule.peek()->instant, host);
    schedule.advance();
    CHECK(schedule.place_timers(2.0, {0, 1}, {0}, {{3.0, trigger_stop(0)}}, plan));
    return 0;
}

// A trigger held at its crossing has a stop there only where the run stops for something else that
// cannot have it plan again.
int test_a_held_crossing_of_a_timer_has_no_stop_by_itself() {
    const SlotsHost host({1.0});
    const HeldPlan plan = plan_with_a_timer();
    const HeldEventStop held = trigger_stop(0, /*strict=*/true, /*stays=*/true);
    StopSchedule schedule =
        replanned(plan, 1.0, {turning(4.0, 0, 2.0), firing_with(5.0, {trigger_stop(3)})}, host);
    CHECK(schedule.place_timers(1.5, {0}, {0}, {{3.0, held}, {just_after(3.0), trigger_stop(0)}},
                                plan));
    const std::vector<Stop> left = rest_of(schedule);
    CHECK(left.size() == 3 && left[0].t == just_after(3.0) && left[1].t == 4.0);
    // By a switch or another event's stop it is the plan's to place.
    CHECK(!schedule.place_timers(1.5, {0}, {0}, {{4.0, held}}, plan));
    CHECK(!schedule.place_timers(1.5, {0}, {0}, {{5.0, held}, {just_after(5.0), trigger_stop(0)}},
                                 plan));
    return 0;
}

int test_switches_a_rounding_error_apart_turn_at_one_instant() {
    const SlotsHost host({1.0, 1.0, 1.0});
    const double later = std::nextafter(1.0, 2.0);

    Turns turns;
    turns.add(turning(1.0, 0, 2.0, 1), host);
    turns.add(turning(later, 1, 2.0), host);
    CHECK(turns.last() == later && turns.reach(1.0, host) && !turns.reach(2.0, host));
    CHECK(turns.in_rounding().size() == 2);

    // Not a switch the instant leaves as it was, nor one an event has set.
    turns.add(turning(later, 2, 1.0), host);
    CHECK(turns.in_rounding().size() == 2);
    turns.drop({HeldFlip{1, 3.0, true, {}, {}}});
    CHECK(turns.in_rounding().empty());

    // Nor where every time is exact, for then so is the order.
    Turns exact;
    exact.add(turning(1.0, 0, 2.0), host);
    exact.add(turning(later, 1, 2.0), host);
    CHECK(exact.in_rounding().empty());

    // A later instant starts anew.
    turns.add(turning(4.0, 1, 2.0), host);
    CHECK(turns.last() == 4.0 && turns.in_rounding().empty());
    return 0;
}

// ── Where a condition on the time crosses ───────────────────────────────────────────────────

// The first crossing of `g` from `a` to `b`, looked for from `n` places, on the side it has at `a`.
struct ClockLook {
    std::optional<ClockSearch::Crossing> found;
    int readings = 0; // beside the `n` + 1 it starts from
};
static ClockLook look(const std::function<double(double)> &g, double a, double b,
                      std::size_t n = 16) {
    ClockLook out;
    const std::vector<double> t = clock_places(a, b, n);
    Vec at(t.size());
    std::transform(t.begin(), t.end(), at.begin(), g);
    const double side = at.front() > 0.0 ? 1.0 : -1.0;
    ClockSearch search(
        [&](double u) {
            ++out.readings;
            return g(u);
        },
        [side](double v) { return v * side <= 0.0; }, 1e-13 * (std::fabs(a) + std::fabs(b)));
    out.found = search.first(t, at);
    return out;
}

int test_the_places_of_a_look_go_up_from_end_to_end_with_no_even_spacing() {
    for (const std::size_t n : {std::size_t{1}, std::size_t{8}, std::size_t{4096}}) {
        const std::vector<double> t = clock_places(2.0, 5.0, n);
        CHECK(t.size() == n + 1 && t.front() == 2.0 && t.back() == 5.0);
        const double even = 3.0 / static_cast<double>(n);
        double narrowest = kInf;
        double widest = 0.0;
        for (std::size_t p = 1; p <= n; ++p) {
            narrowest = std::min(narrowest, t[p] - t[p - 1]);
            widest = std::max(widest, t[p] - t[p - 1]);
        }
        CHECK(narrowest >= 0.39 * even && widest <= 1.61 * even);
        CHECK(n < 4096 || (narrowest < 0.5 * even && widest > 1.5 * even));
    }
    CHECK(clock_places(0.0, 1.0, 64) == clock_places(0.0, 1.0, 64));
    return 0;
}

int test_a_crossing_on_the_time_is_the_first_double_past_it() {
    const auto g = [](double t) { return t * t - 2.0; };
    const ClockLook at = look(g, 0.0, 3.0);
    CHECK(at.found.has_value());
    CHECK(at.found->g >= 0.0 && at.found->g == g(at.found->t));
    CHECK(g(std::nextafter(at.found->t, 0.0)) < 0.0);
    CHECK(!look(g, 0.0, 1.41).found.has_value());
    CHECK(!look(g, 1.42, 1e6).found.has_value());
    return 0;
}

// `(t - 1.3)² - w²` is below zero for 2w, far less than there is between two places.
int test_a_crossing_and_the_one_back_between_two_places_are_seen() {
    for (const double w : {1e-2, 1e-4, 1e-6}) {
        const ClockLook at =
            look([w](double t) { return (t - 1.3) * (t - 1.3) - w * w; }, 0.0, 10.0);
        CHECK(at.found.has_value());
        CHECK(std::fabs(at.found->t - (1.3 - w)) < 1e-9 * w + 1e-9);
        CHECK(at.readings < 400);
    }
    CHECK(
        !look([](double t) { return (t - 1.3) * (t - 1.3) + 1e-9; }, 0.0, 10.0).found.has_value());
    return 0;
}

// `sin(w·t + 0.5) > 0` turns first at (pi - 0.5)/w, for any w: also where the places are many
// periods apart, and where a period fits the even spacing.
int test_a_fast_wave_is_seen_from_places_many_periods_apart() {
    const double pi = std::acos(-1.0);
    for (const double w : {1.0, 2.0 * pi * 1.6, 2.0 * pi * 16.0, 1234.5, 98765.4}) {
        const ClockLook at = look([w](double t) { return std::sin(w * t + 0.5); }, 0.0, 10.0);
        CHECK(at.found.has_value());
        CHECK(near(at.found->t, (pi - 0.5) / w, 1e-9));
    }
    return 0;
}

// The line `t - 5` with a ripple on it: it first gets to zero where the ripple takes it there, a
// little before 5. Seen from the places it has one crossing.
int test_a_ripple_on_a_crossing_makes_it_come_sooner() {
    const auto g = [](double t) { return t - 5.0 + 1e-4 * std::sin(1e6 * t); };
    const ClockLook at = look(g, 0.0, 10.0);
    CHECK(at.found.has_value());
    double first = 0.0;
    for (double t = 5.0 - 1.1e-4; t < 5.0; t += 1e-9)
        if (g(t) >= 0.0) {
            first = t;
            break;
        }
    CHECK(std::fabs(at.found->t - first) < 2e-9);
    return 0;
}

// What a look costs where there is nothing to find: a wave that stays well away from zero is not
// read again, and one a search can make nothing of is given up.
int test_a_look_reads_no_more_than_it_must() {
    CHECK(look([](double t) { return 3.0 + std::sin(t); }, 0.0, 10.0, 256).readings == 0);
    std::mt19937_64 noise(7);
    const ClockLook at =
        look([&](double) { return 1.0 + std::uniform_real_distribution<>(0.0, 1.0)(noise); }, 0.0,
             10.0, 256);
    CHECK(!at.found.has_value());
    CHECK(static_cast<std::size_t>(at.readings) >= kHeldClockMostReadings);
    CHECK(static_cast<std::size_t>(at.readings) < kHeldClockMostReadings + 100);
    return 0;
}

int test_the_clocks_of_a_plan_are_checked() {
    HeldClocks clocks;
    clocks.species = {1};
    CHECK_REFUSED((check_clocks(clocks, 2), 0));
    clocks.start = {1.0};
    CHECK_REFUSED((check_clocks(clocks, 2), 0));
    clocks.rates = {1.0};
    check_clocks(clocks, 2);
    CHECK_REFUSED((check_clocks(clocks, 1), 0));
    clocks.species = {-1};
    CHECK_REFUSED((check_clocks(clocks, 2), 0));
    return 0;
}

// ── The time the solver keeps (#1836) ────────────────────────────────────────

static int test_the_solvers_time_is_the_runs_until_it_restarts() {
    const SolverClock clock;
    CHECK(!clock.moved());
    for (const double t : {0.0, -0.0, 0.1, -3.7, 1e300, kInf, -kInf}) {
        CHECK(clock.own(t) == t && std::signbit(clock.own(t)) == std::signbit(t));
        CHECK(clock.time(t) == t && std::signbit(clock.time(t)) == std::signbit(t));
    }
    CHECK(std::isnan(clock.own(kNaN)) && std::isnan(clock.time(kNaN)));
    return 0;
}

static int test_the_solver_counts_from_where_it_restarts() {
    // Around 2^53 the doubles are 1 apart below it and 2 above.
    const double far = std::ldexp(1.0, 53);
    SolverClock clock;
    clock.restart(far, clock.own(far));
    CHECK(clock.moved());
    CHECK(clock.own(far) == 0.0 && clock.time(0.0) == far);
    CHECK(clock.own(far - 1.0) == -1.0 && clock.own(far + 4.0) == 4.0);
    // The run's time is the last double at or before the solver's.
    CHECK(clock.time(1e-9) == far && clock.time(1.999) == far && clock.time(2.0) == far + 2.0);
    CHECK(clock.time(-1e-9) == far - 1.0);
    CHECK(clock.own(kInf) == kInf && clock.time(kInf) == kInf);
    // The sum of two that are far apart is not a double of either.
    CHECK(clock.time(std::numeric_limits<double>::max()) == std::numeric_limits<double>::max());
    return 0;
}

static int test_a_crossing_between_two_times_of_the_run_is_kept() {
    const double far = std::ldexp(1.0, 53);
    SolverClock clock;
    clock.restart(far, clock.own(far));
    // A state crosses 0.75 later. The run stands at the double before, and the solver starts again
    // there, but the run's next double is now 1.25 away and not 2.
    const double u = 0.75;
    clock.restart(clock.time(u), u);
    CHECK(clock.time(0.0) == far);
    CHECK(clock.own(far + 2.0) == 1.25);
    CHECK(clock.time(std::nextafter(1.25, 0.0)) == far && clock.time(1.25) == far + 2.0);
    // And again 0.5 later.
    clock.restart(clock.time(0.5), 0.5);
    CHECK(clock.own(far + 2.0) == 0.75);
    return 0;
}

static int test_a_time_of_the_run_is_the_first_of_the_solvers_not_before_it() {
    std::mt19937_64 gen(1836);
    std::uniform_real_distribution<double> part(0.0, 1.0);
    std::uniform_int_distribution<int> power(-60, 60);
    const auto some = [&](bool any_sign) {
        const double v = std::ldexp(1.0 + part(gen), power(gen));
        return any_sign && part(gen) < 0.5 ? -v : v;
    };
    for (int k = 0; k < 200000; ++k) {
        SolverClock clock;
        const double start = some(true);
        clock.restart(start, start);
        for (int more = static_cast<int>(3.0 * part(gen)); more > 0; --more) {
            const double u = some(false);
            clock.restart(clock.time(u), u);
        }
        const double t = part(gen) < 0.2 ? start : some(true);
        const double u = clock.own(t);
        CHECK(clock.time(u) >= t && clock.time(std::nextafter(u, -kInf)) < t);
        // Any time, and one a few doubles of the run's from where the solver started again.
        const double here = clock.time(0.0);
        for (const double v : {some(false), 8.0 * part(gen) * (std::nextafter(here, kInf) - here)}) {
            const double at = clock.time(v);
            CHECK(clock.own(at) <= v && clock.own(std::nextafter(at, kInf)) > v);
        }
    }
    return 0;
}

int main() {
    std::cout << "Parts of the held engine (#2428)\n";
    RUN_TEST(test_a_turn_is_found_to_the_clocks_rounding);
    RUN_TEST(test_a_turn_past_the_reach_is_not_found);
    RUN_TEST(test_the_time_of_a_step_moves_with_what_it_steps_on);
    RUN_TEST(test_the_time_of_a_jump_over_the_threshold_is_set_by_what_makes_it_jump);
    RUN_TEST(test_a_time_set_by_two_things_at_once_has_no_speed);
    RUN_TEST(test_a_trigger_that_repeats_is_not_given_the_speed_of_another_turn);
    RUN_TEST(test_a_shift_the_many_do_not_feel_is_none);
    RUN_TEST(test_two_speeds_agree_to_within_rounding_only);
    RUN_TEST(test_a_bend_moves_at_the_speed_of_its_crossing);
    RUN_TEST(test_crossings_that_move_alike_are_one_group);
    RUN_TEST(test_changes_that_add_commute_and_those_that_multiply_do_not);
    RUN_TEST(test_the_order_of_two_switches_matters_only_where_they_do_not_add);
    RUN_TEST(test_a_switch_that_crosses_again_has_no_order_with_itself);
    RUN_TEST(test_a_run_remembers_its_last_eight_instants);
    RUN_TEST(test_the_stops_are_the_instants_and_the_pulses_in_order);
    RUN_TEST(test_a_plan_out_of_order_is_refused);
    RUN_TEST(test_events_a_rounding_error_apart_are_read_together);
    RUN_TEST(test_an_instant_is_moved_to_where_it_is_taken);
    RUN_TEST(test_a_new_plan_does_not_lose_a_crossing_still_due);
    RUN_TEST(test_a_new_plan_does_not_repeat_a_crossing_taken);
    RUN_TEST(test_a_stop_has_the_clocks_of_the_plan_it_is_from);
    RUN_TEST(test_a_plan_changed_in_part_is_the_plan_given_whole);
    RUN_TEST(test_a_timer_moves_to_where_the_run_places_it);
    RUN_TEST(test_a_timer_close_to_another_stop_is_the_plans_to_place);
    RUN_TEST(test_timers_are_the_plans_to_place_where_the_last_replan_was_put_right);
    RUN_TEST(test_an_event_that_may_stand_after_its_fire_leaves_the_timers_to_the_plan);
    RUN_TEST(test_a_held_crossing_of_a_timer_has_no_stop_by_itself);
    RUN_TEST(test_switches_a_rounding_error_apart_turn_at_one_instant);
    RUN_TEST(test_the_places_of_a_look_go_up_from_end_to_end_with_no_even_spacing);
    RUN_TEST(test_a_crossing_on_the_time_is_the_first_double_past_it);
    RUN_TEST(test_a_crossing_and_the_one_back_between_two_places_are_seen);
    RUN_TEST(test_a_fast_wave_is_seen_from_places_many_periods_apart);
    RUN_TEST(test_a_ripple_on_a_crossing_makes_it_come_sooner);
    RUN_TEST(test_a_look_reads_no_more_than_it_must);
    RUN_TEST(test_the_clocks_of_a_plan_are_checked);
    RUN_TEST(test_the_solvers_time_is_the_runs_until_it_restarts);
    RUN_TEST(test_the_solver_counts_from_where_it_restarts);
    RUN_TEST(test_a_crossing_between_two_times_of_the_run_is_kept);
    RUN_TEST(test_a_time_of_the_run_is_the_first_of_the_solvers_not_before_it);
    std::cout << "\n" << tests_passed << "/" << tests_run << " tests passed\n";
    return tests_passed == tests_run ? 0 : 1;
}
