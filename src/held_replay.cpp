// The events of an instant, fired again. See held_replay.hpp.

#include "held_replay.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <numeric>
#include <optional>
#include <vector>

namespace bngsim::held {

const std::vector<double> &read_by(bool from_trigger_time, const std::optional<std::size_t> &after,
                                   const std::map<std::size_t, std::vector<double>> &left,
                                   const std::vector<double> &now,
                                   const std::vector<double> &start) {
    if (!from_trigger_time)
        return now;
    if (after.has_value())
        if (const auto it = left.find(*after); it != left.end())
            return it->second;
    return start;
}

Replay fire_again(Host &host, double t, const std::vector<HeldEventFireInfo> &records,
                  const std::vector<std::size_t> &fires, const std::vector<double> &x,
                  const std::vector<double> &at_trigger) {
    ColumnsHost &cols = host.columns();
    Replay out;
    out.x = x;
    out.rose.assign(static_cast<std::size_t>(host.n_events()), 0);
    const bool may_rise = cols.events_move_triggers();
    std::vector<char> last;
    if (may_rise)
        cols.eval_event_triggers(t, x, last);
    const bool one_waits = std::any_of(fires.begin(), fires.end(), [&](std::size_t fi) {
        return records[fi].read_after.has_value();
    });
    std::map<std::size_t, std::vector<double>> left;
    std::vector<char> now;
    for (const std::size_t fi : fires) {
        const HeldEventFireInfo &of = records[fi];
        // One whose values wait on a fire not among these reads the state these begin from.
        const std::vector<double> &read = read_by(of.from_trigger_time, of.read_after, left, out.x,
                                                  of.read_after.has_value() ? x : at_trigger);
        cols.eval_event_apply(t, read, of.event_idx, out.x);
        if (one_waits)
            left[fi] = out.x;
        if (!may_rise)
            continue;
        bool dep_rhs = false;
        host.update_dependents(t, out.x.data(), dep_rhs);
        cols.eval_event_triggers(t, out.x, now);
        for (std::size_t ei = 0; ei < now.size(); ++ei)
            if (last[ei] == 0 && now[ei] != 0)
                ++out.rose[ei];
        last = now;
    }
    return out;
}

std::vector<std::size_t> all_of(const std::vector<HeldEventFireInfo> &records) {
    std::vector<std::size_t> fires(records.size());
    std::iota(fires.begin(), fires.end(), std::size_t{0});
    return fires;
}

void add_rises(std::vector<int> &rose, const std::vector<int> &more) {
    for (std::size_t ei = 0; ei < rose.size(); ++ei)
        rose[ei] += more[ei];
}

void drop_first_events(const std::vector<HeldEventFireInfo> &records, std::vector<int> &a,
                       std::vector<int> &b) {
    for (const HeldEventFireInfo &fire : records)
        if (!fire.is_cascade)
            a[static_cast<std::size_t>(fire.event_idx)] =
                b[static_cast<std::size_t>(fire.event_idx)] = 0;
}

} // namespace bngsim::held
