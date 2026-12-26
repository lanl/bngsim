// One event of a held run that is to execute at an instant.

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace bngsim::held {

struct Execution {
    int event_idx = -1;
    // What its assignments read at its trigger, where the event asks for that; and for a
    // compartment's size jump that others follow, what the species held there.
    std::vector<double> values;
    std::vector<double> bases;
    // The state and the branches at its trigger, for the record of the fire.
    std::vector<double> x_at_trigger;
    std::vector<double> b_at_trigger;
    // The fire that armed it, and the last one before its values were read: indices into the
    // record.
    std::optional<std::size_t> armed_by;
    std::optional<std::size_t> read_after;
    double delay = 0.0;
    bool done = false;
    bool from_delay = false;   // it has waited out its delay
    bool awaits_jumps = false; // its values are read once the size jumps of the instant are done
    bool stood_down = false;   // another jump of the same compartment does its work
    bool is_cascade = false;   // an earlier fire of the instant armed it
    // It, or the fire that armed it, turned true a hair past a strict threshold.
    bool hair_past = false;
};

} // namespace bngsim::held
