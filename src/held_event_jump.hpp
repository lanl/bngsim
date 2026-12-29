// The columns' jump over the events of an instant, with the switches that flip there (contract G5,
// G7 step 6, D12; docs/development/sensitivity-terms.md §3 and §4).

#pragma once

#include "crossing_record.hpp"
#include "held_engine.hpp"

#include <cstddef>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class ColumnsBatch;

// What a fire was differentiated with (ColumnsHost::build_event_fire_jacobian).
struct FireInputs {
    std::vector<char> assigned_before;
    std::vector<char> species_moves;
};

// The partials of each fire of `records` at `t`, in their order. `species_moves` are the species a
// column moves before them, and `any_tau_moves` whether one moves when a first event fires. Keeps
// in `inputs`, where given, what each was differentiated with.
std::vector<crossing::Fire> differentiate(ColumnsHost &cols, double t,
                                          const std::vector<HeldEventFireInfo> &records,
                                          std::vector<char> species_moves, bool any_tau_moves,
                                          std::vector<FireInputs> *inputs = nullptr);

// The jump of each column over a ColumnsBatch with events. Members of the batch whose τ differ in a
// column do not happen together under it: they are jumped one τ at a time, in both orders, and the
// column has no derivative where the two differ (D12), or a one-sided one (D20; see Jump).
class EventJump {
  public:
    explicit EventJump(ColumnsBatch &batch);

    // Writes the columns after into the batch, and lists those with no derivative there.
    void apply();
    // Column `j` after the events, were their time one that it does not move.
    std::vector<double> at_a_fixed_time(int j) const { return jumped(j, 0.0); }
    // Whether the events only set flags (ColumnsHost::flags_of), and
    // leave every rate of the state and of column `j` as it was, but for what the solver's error in
    // them makes: when they fire is then in neither.
    bool sets_only_flags(int j) const;

  private:
    // Whether each of `flags` is one value on one side of the level that the state is on and
    // another on the other, by all the events that write it. `beside` is the state moved by its
    // error.
    bool turn_back_here(const ColumnsHost::Flags &flags, const std::vector<double> &beside) const;
    // The members that share one τ in a column.
    struct Group {
        double tau = 0.0;
        std::vector<std::size_t> flips; // of batch.all
        std::vector<std::size_t> fires;
    };
    // What one order of the groups leaves.
    struct End {
        std::vector<double> x;
        std::vector<double> s;
        std::vector<int> rose; // Replay::rose, of every group
    };
    // The size of the terms a column was summed from, for its rounding, and of those a difference
    // of the model's functions enters.
    struct Terms {
        std::vector<double> scale;
        std::vector<double> jump;
        std::vector<std::size_t> count;
    };

    // The τ in column `j` of all that happens here.
    std::vector<double> taus_in(int j);
    // Column `j` after all that happens here, at one τ.
    std::vector<double> jumped(int j, double tau) const;
    void jump_apart(int j);
    std::vector<Group> groups_in(int j);
    // Jumps column `j` over `groups` in the order given; false where a flow between them is not
    // finite.
    bool jump_in_order(int j, const std::vector<Group> &groups, Terms &terms, End &end);
    // Takes `end.x` past group `g`.
    void go_past(const Group &g, End &end);
    // Whether the events taken one after another, which leave `apart`, do what they did together.
    bool as_fired(const std::vector<Group> &groups, const End &apart);
    bool same_end(int j, const End &a, const End &b, const Terms &terms) const;
    // Fire `fi` for column `j` alone.
    crossing::Fire fire_in(int j, std::size_t fi) const;
    std::vector<crossing::Fire> fires_in(int j, const Group &g) const;
    void write(int j, const std::vector<double> &s);

    ColumnsBatch &b_;
    const std::size_t n_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
