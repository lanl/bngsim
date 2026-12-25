// The comparisons of the state in the events' triggers, and a trigger read with some of them given
// (contract G8, issue #2057).

#pragma once

#include "bngsim/held.hpp"
#include "cvode_impl.hpp"
#include "held_normal.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace bngsim {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Where the state is on the surface of a comparison, or beside it by no more than rounding or its
// tolerance, what the comparison gives there is not read off the state: the parts of the run that
// know the side give it (SlidTriggers, held::CrossingSides). The rest of the trigger is read as
// ever.
class HeldComparisons {
  public:
    using Compile = std::function<int(const std::string &)>;

    // The comparisons of one trigger whose values are given, a bit for each, and those that hold.
    struct Given {
        std::uint64_t which = 0;
        std::uint64_t holds = 0;

        bool any() const { return which != 0; }
        bool has(std::size_t comparison) const { return (which >> comparison & 1U) != 0; }
        void add(std::size_t comparison, bool value) {
            which |= std::uint64_t{1} << comparison;
            holds |= std::uint64_t{value} << comparison;
        }
        bool operator<(const Given &o) const {
            return which != o.which ? which < o.which : holds < o.holds;
        }
    };

    HeldComparisons(NetworkModel &model, const HeldPlan &plan, Compile compile);

    // Whether any trigger has one.
    bool any() const { return any_; }
    // The root of event `ei` in HeldPlan::event_roots, -1 where its trigger has none.
    int root_of(int ei) const { return root_of_[static_cast<std::size_t>(ei)]; }
    int event_of(std::size_t root) const { return roots_[root].event_idx; }
    // How many there are of the trigger of root `root`: no more than Given has bits for.
    std::size_t count(std::size_t root) const;
    const HeldComparison &planned(std::size_t root, std::size_t comparison) const {
        return roots_[root].comparisons[comparison];
    }
    // Whether the trigger of root `root` is one comparison, and its root function that one's
    // residual.
    bool is_whole(std::size_t root) const { return is_whole_[root] != 0; }
    // What it gives on `side` of its surface: 1 above it, 0 on it and -1 below it.
    bool holds(std::size_t root, std::size_t comparison, int side) const;

    // Its residual where the model stands, and that with its partials.
    double residual(std::size_t root, std::size_t comparison) const;
    HeldNormal read(std::size_t root, std::size_t comparison) const;
    // The expression to read for the trigger of root `root` with those `given`.
    int expression(std::size_t root, const Given &given);

  private:
    struct Compiled {
        int residual_id = -1;
        int gt_id = -1;
        std::vector<int> gx_ids;
    };
    const Compiled &compiled(std::size_t root, std::size_t comparison) const;

    static constexpr std::size_t most = std::numeric_limits<std::uint64_t>::digits;

    NetworkModel &model_;
    const std::vector<HeldEventRoot> &roots_;
    const Compile compile_;
    std::vector<int> root_of_;
    std::vector<char> is_whole_; // by root
    bool any_ = false;
    mutable std::vector<std::vector<Compiled>> compiled_; // by root, once one is read
    std::map<std::pair<std::size_t, Given>, int> triggers_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
