// The events that only set flags. See held_flags.hpp.

#include "held_flags.hpp"

#include "bngsim/model.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <vector>

namespace bngsim::held {

Flags find_flags(const NetworkModel &model, int event) {
    const auto &events = model.events();
    const auto read_by = [&](int expr) {
        std::vector<int> species;
        if (expr >= 0)
            model.expression_support(expr, &species, nullptr);
        return species;
    };
    // The species event `ei` waits for to cross a level, -1 where it waits for anything else.
    const auto waits_for = [&](std::size_t ei) {
        const std::vector<int> reads = read_by(events[ei].trigger_expr_idx);
        const bool one = reads.size() == 1 && !model.event_trigger_reads_time(static_cast<int>(ei));
        return one ? reads.front() : -1;
    };
    const int level_of = waits_for(static_cast<std::size_t>(event));
    if (level_of < 0)
        return {};
    // The events that write each species, where they all wait for that one.
    std::map<int, std::vector<int>> writers;
    std::set<int> written_elsewhere;
    for (std::size_t ei = 0; ei < events.size(); ++ei) {
        const bool of_its_kind = waits_for(ei) == level_of;
        for (const auto &[species, value] : events[ei].assignments)
            if (of_its_kind)
                writers[species].push_back(static_cast<int>(ei));
            else
                written_elsewhere.insert(species);
    }
    const auto is_flag = [&](int i) {
        return writers.count(i) != 0 && written_elsewhere.count(i) == 0;
    };
    const auto reads_a_flag = [&](int expr) {
        const std::vector<int> reads = read_by(expr);
        return std::any_of(reads.begin(), reads.end(), is_flag);
    };
    Flags flags;
    for (const auto &[species, value] : events[static_cast<std::size_t>(event)].assignments) {
        if (!is_flag(species))
            return {};
        flags.writers.push_back(writers[species]);
    }
    for (const Event &ev : events)
        if (reads_a_flag(ev.trigger_expr_idx) || reads_a_flag(ev.delay_expr_idx) ||
            reads_a_flag(ev.priority_expr_idx) ||
            std::any_of(ev.assignments.begin(), ev.assignments.end(),
                        [&](const auto &writes) { return reads_a_flag(writes.second); }))
            return {};
    for (int r = 0; r < model.n_reactions(); ++r) {
        std::vector<int> reads;
        bool time = false;
        if (!model.ode_rate_support(r, reads, time))
            return {};
        if (std::any_of(reads.begin(), reads.end(), is_flag) &&
            (time || !std::all_of(reads.begin(), reads.end(),
                                  [&](int i) { return i == level_of || is_flag(i); })))
            return {};
    }
    flags.species = level_of;
    return flags;
}

} // namespace bngsim::held
