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
// column has no derivative where the two differ (D12).
class EventJump {
  public:
    explicit EventJump(ColumnsBatch &batch);

    // Writes the columns after into the batch, and lists those with no derivative there.
    void apply();

  private:
    // The members that share one τ in a column.
    struct Group {
        double tau = 0.0;
        std::vector<std::size_t> flips; // of batch.all
        std::vector<std::size_t> fires;
        std::vector<int> first_events; // those of them no other fired
    };
    // What one order of the groups leaves.
    struct End {
        std::vector<double> x;
        std::vector<double> s;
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
    void jump_together(int j, double tau);
    void jump_apart(int j);
    std::vector<Group> groups_in(int j);
    // Whether the first events write the same state in both orders of the groups.
    bool events_commute(const std::vector<Group> &groups) const;
    // Jumps column `j` over `groups` in the order given; false where a flow between them is not
    // finite.
    bool jump_in_order(int j, const std::vector<Group> &groups, Terms &terms, End &end);
    std::vector<double> state_after(const Group &g, const std::vector<double> &x);
    // Whether the events taken one after another, which leave `x`, leave what they did together.
    bool as_fired(const std::vector<Group> &groups, const std::vector<double> &x) const;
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
