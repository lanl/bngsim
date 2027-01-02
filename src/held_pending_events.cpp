// The events of a held run that have triggered and wait out their delay. See
// held_pending_events.hpp.

#include "held_pending_events.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim::held {

double PendingEvents::earliest() const {
    if (changed_) {
        earliest_ = std::numeric_limits<double>::infinity();
        for (const PendingEvent &pe : all_)
            if (pe.apply_time < earliest_)
                earliest_ = pe.apply_time;
        changed_ = false;
    }
    return earliest_;
}

void PendingEvents::add(PendingEvent pe) {
    changed_ = true;
    all_.push_back(std::move(pe));
}

std::vector<PendingEvent> PendingEvents::take_due(double t) {
    changed_ = true;
    const auto due = std::stable_partition(
        all_.begin(), all_.end(), [&](const PendingEvent &pe) { return !(t >= pe.apply_time); });
    std::vector<PendingEvent> out(std::make_move_iterator(due),
                                  std::make_move_iterator(all_.end()));
    all_.erase(due, all_.end());
    return out;
}

void PendingEvents::drop_of(int ei) {
    changed_ = true;
    all_.erase(std::remove_if(all_.begin(), all_.end(),
                              [ei](const PendingEvent &pe) { return pe.event_idx == ei; }),
               all_.end());
}

bool PendingEvents::has(int ei) const {
    return std::any_of(all_.begin(), all_.end(),
                       [ei](const PendingEvent &pe) { return pe.event_idx == ei; });
}

void PendingEvents::drop_lapsed(const EventModel &model, const Triggers &triggers) {
    changed_ = true;
    all_.erase(std::remove_if(all_.begin(), all_.end(),
                              [&](const PendingEvent &pe) {
                                  return !triggers.holds(pe.event_idx) &&
                                         !model.event(pe.event_idx).persistent;
                              }),
               all_.end());
}

} // namespace bngsim::held
