// What a held run does at an instant where something changes (contract G7). See held_loop.hpp.

#include "held_loop.hpp"

#include "crossing_record.hpp"
#include "held_column_jump.hpp"
#include "held_schedule.hpp"
#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace bngsim::held {

using crossing::sparse_dot_plus;
using crossing::sparse_dot_plus_scaled;

namespace {

// Where the flows `f` at instant `in` are not finite on the branches just set:
// moves each clock the instant lists to where the plan has it (contract D7),
// where the run integrated it within one instant of there and not on it, and
// reads the flows again.
void land_clocks(Integrator &integ, const Host &host, const HeldInstant &in, double t,
                 std::vector<double> &f) {
    double *x = integ.state();
    bool moved = false;
    for (std::size_t k = 0; k < in.clocks.size(); ++k) {
        const auto i = static_cast<std::size_t>(in.clocks[k]);
        const double v = in.clock_values[k];
        if (x[i] == v || !std::isfinite(v) || !host.one_instant(x[i], v))
            continue;
        x[i] = v;
        moved = true;
    }
    if (moved)
        integ.flows(t, x, f.data());
}

} // namespace

// Unified G7 steps 1-7 sensitivity batch for models with events (issue #2056 Part 2).
void Loop::apply_event_columns_batch(double t_evt, const Stop *sched_stop,
                                     const std::vector<RootHit> &all_hits, double root_tol,
                                     const Stop *next_sched_stop) {
    ColumnsHost &cols = host.columns();
    const bool steps_on = t_evt < t_last;
    const bool has_sched_flips = sched_stop != nullptr && sched_stop->instant != nullptr &&
                                 !sched_stop->instant->flips.empty();
    bool restart = (sched_stop != nullptr && sched_stop->pulse);

    std::vector<RootHit> switch_hits;
    std::vector<RootHit> event_hits;
    for (const RootHit &h : all_hits) {
        if (h.surface >= 0)
            switch_hits.push_back(h);
        if (h.event_idx >= 0)
            event_hits.push_back(h);
    }

    // 1. Capture pre-batch state: x⁻, s⁻, f⁻ (with scale/terms).
    const std::vector<double> x_before(integ.state(), integ.state() + n);
    const std::vector<double> s_before(integ.sensitivities(),
                                       integ.sensitivities() + static_cast<std::size_t>(n) *
                                                                   static_cast<std::size_t>(nc));
    std::vector<double> f_before(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_before_scale(static_cast<std::size_t>(n), 0.0);
    std::vector<std::size_t> f_before_terms(static_cast<std::size_t>(n), 0);
    integ.flows_with_scale(t_evt, x_before.data(), f_before.data(), f_before_scale.data(),
                           f_before_terms.data());

    if (has_sched_flips)
        host.check_departing_instant_refusals(t_evt, x_before.data(), *sched_stop->instant);
    std::vector<double> u_arrived;
    if (has_roots && has_sched_flips)
        host.eval_roots(t_evt, x_before.data(), u_arrived);
    if (!switch_hits.empty())
        host.check_departing_refusals(t_evt, x_before.data(), switch_hits);

    std::vector<int> extra_no_tau;
    std::vector<int> extra_at_a_tie;
    auto add_unique = [](std::vector<int> &v, int j) {
        if (std::find(v.begin(), v.end(), j) == v.end())
            v.push_back(j);
    };

    // Compute τ for switch root hits (before any flip or event write).
    std::map<int, RootTauInfo> hit_taus;
    double max_sw_sigma_t = 0.0;
    bool has_real_sw_hit = false;
    for (const RootHit &h : switch_hits) {
        if (h.surface < 0 || h.surface >= host.n_roots())
            continue;
        if (hit_taus.find(h.surface) != hit_taus.end())
            continue;
        RootTauInfo rti =
            compute_root_tau(integ, host, plan, h.surface, h.grazing_near_miss, t_evt, t_span,
                             x_before.data(), s_before, f_before, f_before_scale, f_before_terms);
        if (!h.grazing_near_miss) {
            has_real_sw_hit = true;
            if (rti.reads_state && rti.sigma_t > max_sw_sigma_t)
                max_sw_sigma_t = rti.sigma_t;
        }
        if (rti.has_rhs_jump && rti.grazing) {
            for (int j = 0; j < nc; ++j) {
                if (!std::isfinite(rti.tau[static_cast<std::size_t>(j)]))
                    add_unique(extra_no_tau, j);
            }
        }
        hit_taus.emplace(h.surface, std::move(rti));
    }

    // Compute τ for located event root hits (before any flip or event write).
    std::map<int, HeldEventRootTau> ev_root_taus;
    double max_ev_sigma_t = 0.0;
    for (const RootHit &h : event_hits) {
        if (h.event_idx < 0 || ev_root_taus.find(h.event_idx) != ev_root_taus.end())
            continue;
        HeldEventRootTau ert =
            cols.eval_event_root_tau(h.event_idx, t_evt, t_span, x_before.data(), s_before.data(),
                                     f_before, f_before_scale, f_before_terms);
        if (ert.reads_state && ert.sigma_t > max_ev_sigma_t)
            max_ev_sigma_t = ert.sigma_t;
        ev_root_taus.emplace(h.event_idx, std::move(ert));
    }

    if (!has_sched_flips && has_real_sw_hit)
        host.check_rest(t_evt, t_prev_row, t_last, x_before.data(), true);

    // 2. G7 step 2: scheduled switch flips + switch root settling.
    std::vector<HeldFlip> sched_orig;
    std::vector<HeldFlip> sched_new;
    bool sched_rhs = false;
    if (has_sched_flips) {
        for (const HeldFlip &fl : sched_stop->instant->flips) {
            HeldFlip of = fl;
            of.value = host.branch(fl.slot);
            sched_orig.push_back(std::move(of));
            sched_new.push_back(fl);
            if (fl.in_rhs)
                sched_rhs = true;
        }
        host.flip(sched_stop->instant->flips);
        bool dep_rhs = false;
        if (host.update_dependents(t_evt, integ.state(), dep_rhs))
            sched_rhs = sched_rhs || dep_rhs;
        integ.parameters_changed();
    }

    bool root_rhs = false;
    bool root_ch = false;
    std::vector<double> lim;
    bool has_lim = false;
    RootSettleInfo settle_info;
    if (has_roots && (!switch_hits.empty() || has_sched_flips)) {
        settle_roots(integ, host, plan, t_evt, integ.state(), switch_hits, root_rhs, root_ch, lim,
                     has_lim, /*allow_second_order_cascade=*/true, &settle_info,
                     u_arrived.empty() ? nullptr : &u_arrived);
    }
    // Coupled-SCC ties on step-2 switch crossings.
    for (const SettledSurface &ss : settle_info.surfaces) {
        if (!ss.was_coupled || ss.scc_surfaces.empty())
            continue;
        auto it_a = hit_taus.find(ss.surface);
        if (it_a == hit_taus.end())
            continue;
        for (int peer : ss.scc_surfaces) {
            if (peer <= ss.surface)
                continue;
            auto it_b = hit_taus.find(peer);
            if (it_b == hit_taus.end())
                continue;
            if (!it_a->second.has_rhs_jump && !it_b->second.has_rhs_jump)
                continue;
            for (int j = 0; j < nc; ++j) {
                const double ta = it_a->second.tau[static_cast<std::size_t>(j)];
                const double tb = it_b->second.tau[static_cast<std::size_t>(j)];
                if (!std::isfinite(ta) || !std::isfinite(tb))
                    add_unique(extra_no_tau, j);
                else if (!taus_agree(ta, tb))
                    add_unique(extra_at_a_tie, j);
            }
        }
    }

    // Build step-2 switch flip list with τ vectors (scheduled + rooted).
    auto driving_sw_tau = [&](int j, bool &ambiguous) -> double {
        ambiguous = false;
        bool have = false;
        double val = 0.0;
        if (has_sched_flips) {
            for (const HeldFlip &fl : sched_new) {
                if (!fl.in_rhs)
                    continue;
                const double t_fl = tau_of(fl, j);
                const double m_fl = moves_of(fl, j);
                const double rate = (t_fl != 0.0 || !std::isfinite(t_fl)) ? t_fl : m_fl;
                if (!have) {
                    val = rate;
                    have = true;
                } else if (!taus_agree(val, rate)) {
                    ambiguous = true;
                }
            }
        }
        for (const auto &[surf, rti] : hit_taus) {
            if (rti.grazing_near_miss)
                continue;
            const double rate = rti.tau[static_cast<std::size_t>(j)];
            if (!have) {
                val = rate;
                have = true;
            } else if (!taus_agree(val, rate)) {
                ambiguous = true;
            }
        }
        return have ? val : 0.0;
    };
    check_moved_surfaces(integ, host, plan, t_evt, t_span, x_before.data(), settle_info, hit_taus,
                         s_before, f_before, f_before_scale, f_before_terms, driving_sw_tau,
                         extra_at_a_tie);
    std::map<int, const SettledSurface *> settled_by_surf;
    for (const SettledSurface &ss : settle_info.surfaces)
        settled_by_surf[ss.surface] = &ss;

    std::vector<HeldFlip> sw_orig_all;
    std::vector<HeldFlip> sw_new_all;
    std::vector<HeldFlip> root_orig_flips;
    std::vector<HeldFlip> root_new_flips;
    std::vector<int> root_hit_surfaces;
    for (const auto &[surf, rti] : hit_taus) {
        if (!rti.grazing_near_miss)
            root_hit_surfaces.push_back(surf);
    }
    if (has_sched_flips) {
        for (std::size_t idx = 0; idx < sched_new.size(); ++idx) {
            sw_orig_all.push_back(sched_orig[idx]);
            sw_new_all.push_back(sched_new[idx]);
        }
    }
    for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
        HeldFlip fl = settle_info.changed_flips[idx];
        const double ov = settle_info.changed_old[idx];
        const int surf = settle_info.changed_surface[idx];
        bool is_jump_slot = true;
        if (surf >= 0 && surf < host.n_roots()) {
            for (const HeldRootSlot &rsl : plan.roots[static_cast<std::size_t>(surf)].slots) {
                if (rsl.slot == fl.slot) {
                    is_jump_slot = rsl.is_jump;
                    break;
                }
            }
        } else {
            for (const HeldRoot &r : plan.roots) {
                for (const HeldRootSlot &rsl : r.slots) {
                    if (rsl.slot == fl.slot) {
                        is_jump_slot = rsl.is_jump;
                        break;
                    }
                }
            }
        }
        const auto s_it = settled_by_surf.find(surf);
        const bool is_cascade =
            (surf < 0) || (s_it != settled_by_surf.end() && s_it->second->from_parked_cascade) ||
            (hit_taus.find(surf) == hit_taus.end());
        std::vector<double> flip_tau(static_cast<std::size_t>(nc), 0.0);
        if (is_cascade) {
            for (int j = 0; j < nc; ++j) {
                bool amb = false;
                const double dt = driving_sw_tau(j, amb);
                if (amb && fl.in_rhs && is_jump_slot)
                    add_unique(extra_at_a_tie, j);
                flip_tau[static_cast<std::size_t>(j)] = dt;
            }
        } else {
            auto ht = hit_taus.find(surf);
            if (ht != hit_taus.end())
                flip_tau = ht->second.tau;
        }
        if (fl.in_rhs) {
            fl.moves = flip_tau;
            if (is_jump_slot)
                fl.tau = flip_tau;
            else
                fl.tau.clear();
        }
        HeldFlip of = fl;
        of.value = ov;
        root_orig_flips.push_back(of);
        root_new_flips.push_back(fl);
        sw_orig_all.push_back(std::move(of));
        sw_new_all.push_back(std::move(fl));
    }

    // Comoving-frame requirements on moving rooted jumps/bends (issues
    // #1003, #958), as apply_rooted_columns_batch checks them.
    for (const HeldFlip &fl : root_new_flips) {
        if (fl.in_rhs && fl.moves.size() == static_cast<std::size_t>(nc))
            cols.check_root_comoving(t_evt, fl.moves);
    }

    // 3. G7 steps 3-5: fire events with step-4 branch re-reads.
    const std::vector<HeldEventStop> empty_ev_stops;
    const std::vector<HeldEventStop> &sched_ev_stops =
        (sched_stop != nullptr && sched_stop->instant != nullptr) ? sched_stop->instant->event_stops
                                                                  : empty_ev_stops;
    std::vector<int> moved_events;
    std::vector<SettledSurface> ev_settled_surfaces;
    std::vector<HeldFlip> ev_step4_orig;
    std::vector<HeldFlip> ev_step4_new;
    bool ev_step4_rhs = false;
    auto on_after_fire = [&](int fired_ei) {
        if (host.event_moves_schedule(fired_ei)) {
            moved_events.push_back(fired_ei);
            HeldRescheduleResult rr = host.reschedule(t_evt, t_last, integ.state(), nullptr,
                                                      {fired_ei}, /*with_future=*/false);
            if (!rr.immediate_flips.empty()) {
                for (const HeldFlip &fl : rr.immediate_flips) {
                    HeldFlip of = fl;
                    of.value = host.branch(fl.slot);
                    ev_step4_orig.push_back(std::move(of));
                    ev_step4_new.push_back(fl);
                }
                host.flip(rr.immediate_flips);
                as_written.replanned(t_evt, rr);
                bool dep_rhs = false;
                host.update_dependents(t_evt, integ.state(), dep_rhs);
                integ.parameters_changed();
                ev_step4_rhs = true;
            }
        }
        if (has_roots) {
            host.note_event_on_surface(t_evt, integ.state(), fired_ei);
            bool rrhs = false;
            bool rch = false;
            std::vector<double> rlim;
            bool has_rlim = false;
            RootSettleInfo ev_si;
            settle_roots(integ, host, plan, t_evt, integ.state(), {}, rrhs, rch, rlim, has_rlim,
                         /*allow_second_order_cascade=*/true, &ev_si);
            for (auto &ss : ev_si.surfaces)
                ev_settled_surfaces.push_back(std::move(ss));
            for (std::size_t idx = 0; idx < ev_si.changed_flips.size(); ++idx) {
                HeldFlip of = ev_si.changed_flips[idx];
                of.value = ev_si.changed_old[idx];
                ev_step4_orig.push_back(std::move(of));
                ev_step4_new.push_back(ev_si.changed_flips[idx]);
            }
            ev_step4_rhs = ev_step4_rhs || rrhs;
            root_ch = root_ch || rch;
            if (has_rlim) {
                lim = std::move(rlim);
                has_lim = true;
            }
        }
    };
    std::vector<int> fired_events;
    std::vector<HeldEventFireInfo> fire_records;
    const bool any_ev_fired =
        as_written.fire(t_evt, sched_ev_stops, event_hits, {}, root_tol,
                        /*on_crossing=*/true, on_after_fire, fired_events, &fire_records);

    const bool any_rhs = sched_rhs || root_rhs || ev_step4_rhs;
    if (!has_sched_flips && !has_real_sw_hit && settle_info.changed_flips.empty() &&
        !any_ev_fired && extra_no_tau.empty() && extra_at_a_tie.empty()) {
        host.sync_event_roots();
        if (restart)
            integ.restart(t_evt, integ.state(), s_before.data());
        return;
    }

    // 4. Resolve each primary event's τ vector (length nc).
    std::map<int, std::vector<double>> ev_tau_map;
    auto tau_for_event = [&](int ei) -> const std::vector<double> & {
        auto it = ev_tau_map.find(ei);
        if (it != ev_tau_map.end())
            return it->second;
        std::vector<double> tv(static_cast<std::size_t>(nc), 0.0);
        bool found_tau = false;
        for (const HeldEventStop &st : sched_ev_stops) {
            if (st.event_idx == ei && !st.tau.empty()) {
                if (st.tau.size() == static_cast<std::size_t>(nc))
                    tv = st.tau;
                found_tau = true;
                break;
            }
        }
        if (!found_tau) {
            auto rit = ev_root_taus.find(ei);
            if (rit != ev_root_taus.end() &&
                rit->second.tau.size() == static_cast<std::size_t>(nc)) {
                tv = rit->second.tau;
                found_tau = true;
            }
        }
        if (!found_tau && next_sched_stop != nullptr && next_sched_stop->instant != nullptr &&
            host.one_instant(t_evt, next_sched_stop->t)) {
            for (const HeldEventStop &st : next_sched_stop->instant->event_stops) {
                if (st.event_idx == ei && st.tau.size() == static_cast<std::size_t>(nc)) {
                    tv = st.tau;
                    break;
                }
            }
        }
        return ev_tau_map.emplace(ei, std::move(tv)).first->second;
    };

    bool any_ev_tau_moves = false;
    for (const HeldEventFireInfo &fr : fire_records) {
        if (fr.is_cascade)
            continue;
        const auto &tv = tau_for_event(fr.event_idx);
        for (double v : tv) {
            if (v != 0.0 || !std::isfinite(v)) {
                any_ev_tau_moves = true;
                break;
            }
        }
    }

    // Build crossing::Fire Jacobians for every executed immediate fire.
    std::vector<crossing::Fire> fires(fire_records.size());
    std::vector<std::vector<char>> step4_assigned_before(fire_records.size());
    std::vector<std::vector<char>> step4_species_moves(fire_records.size());
    {
        std::vector<char> assigned_before(static_cast<std::size_t>(n), 0);
        std::vector<char> species_moves(static_cast<std::size_t>(n), 0);
        for (int si = 0; si < n; ++si) {
            const auto usi = static_cast<std::size_t>(si);
            if (any_ev_tau_moves && f_before[usi] != 0.0) {
                species_moves[usi] = 1;
                continue;
            }
            for (int j = 0; j < nc; ++j) {
                if (s_before[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + usi] !=
                    0.0) {
                    species_moves[usi] = 1;
                    break;
                }
            }
        }
        for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
            step4_assigned_before[fi] = assigned_before;
            step4_species_moves[fi] = species_moves;
            cols.build_event_fire_jacobian(t_evt, fire_records[fi], assigned_before, species_moves,
                                           any_ev_tau_moves, fires[fi]);
            fires[fi].place = fi;
            for (std::size_t row : fires[fi].rows) {
                assigned_before[row] = 1;
                species_moves[row] = 1;
            }
        }
    }

    // Compute f⁺ on post-batch state x⁺ and post-batch branches b⁺.
    const std::vector<double> x_after(integ.state(), integ.state() + n);
    std::vector<double> f_after(static_cast<std::size_t>(n), 0.0);
    if (has_lim) {
        f_after = lim;
    } else {
        integ.flows(t_evt, x_after.data(), f_after.data());
        if (has_sched_flips && !all_finite(f_after)) {
            land_clocks(integ, host, *sched_stop->instant, t_evt, f_after);
        }
    }
    // At the run's last output nothing steps on f⁺, and only a column whose
    // crossing moves reads it (f⁺·τ), as apply_stop reads it there: the
    // others have their row though a branch is not finite past it.
    const auto a_tau_moves = [](const HeldFlip &fl) {
        return fl.in_rhs &&
               std::any_of(fl.tau.begin(), fl.tau.end(), [](double tau) { return tau != 0.0; });
    };
    if ((steps_on && (any_rhs || root_ch || any_ev_fired)) || any_ev_tau_moves ||
        std::any_of(sw_new_all.begin(), sw_new_all.end(), a_tau_moves))
        host.require_finite(t_evt, x_after.data(), f_after.data(), nullptr);
    else if (!all_finite(f_after))
        std::fill(f_after.begin(), f_after.end(), 0.0);

    // Save current post-batch branch values for order-commutation probes.
    std::vector<HeldFlip> sw_all_after;
    std::vector<HeldFlip> sw_all_before;
    {
        std::map<int, double> orig_by_slot;
        std::map<int, double> after_by_slot;
        for (const HeldFlip &of : sw_orig_all)
            orig_by_slot.emplace(of.slot, of.value);
        for (const HeldFlip &of : ev_step4_orig)
            orig_by_slot.emplace(of.slot, of.value);
        for (const auto &[slot, ov] : orig_by_slot) {
            sw_all_before.push_back(HeldFlip{slot, ov, true, {}, {}});
            sw_all_after.push_back(HeldFlip{slot, host.branch(slot), true, {}, {}});
        }
    }
    auto restore_post_branches = [&]() {
        if (!sw_all_after.empty()) {
            host.flip(sw_all_after);
            bool dep_rhs = false;
            host.update_dependents(t_evt, x_after.data(), dep_rhs);
            integ.parameters_changed();
        }
    };

    // 5. Same-instant switch+switch coupling checks (same as apply_rooted_columns_batch).
    if (has_sched_flips && sched_rhs && has_real_sw_hit && root_rhs && !root_new_flips.empty()) {
        check_d15_pair(integ, host, plan, t_evt, x_before.data(), root_orig_flips, root_new_flips,
                       root_hit_surfaces, sched_orig, sched_new, {}, extra_at_a_tie);
        restore_post_branches();
    }
    if (has_real_sw_hit && root_rhs && root_hit_surfaces.size() >= 2) {
        std::map<int, std::pair<std::vector<HeldFlip>, std::vector<HeldFlip>>> by_surf;
        for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
            const int surf = settle_info.changed_surface[idx];
            if (surf < 0 || hit_taus.find(surf) == hit_taus.end())
                continue;
            by_surf[surf].first.push_back(root_orig_flips[idx]);
            by_surf[surf].second.push_back(root_new_flips[idx]);
        }
        std::vector<int> surfs;
        for (const auto &kv : by_surf)
            surfs.push_back(kv.first);
        for (std::size_t a = 0; a < surfs.size(); ++a) {
            for (std::size_t b = a + 1; b < surfs.size(); ++b) {
                check_d15_pair(integ, host, plan, t_evt, x_before.data(), by_surf[surfs[a]].first,
                               by_surf[surfs[a]].second, {surfs[a]}, by_surf[surfs[b]].first,
                               by_surf[surfs[b]].second, {surfs[b]}, extra_at_a_tie);
            }
        }
        restore_post_branches();
    }

    // Helper: check D15 switch vs event near-tie commutation.
    auto check_d15_sw_ev = [&](const std::vector<HeldFlip> &sw_o, const std::vector<HeldFlip> &sw_n,
                               const std::vector<int> &sw_surfs, const std::vector<double> &ev_x0,
                               const std::vector<double> &ev_x1,
                               const std::vector<double> &ev_t_vec,
                               const std::vector<crossing::Fire> &ev_fires) {
        if (sw_o.empty() || ev_t_vec.size() != static_cast<std::size_t>(nc))
            return;
        std::vector<int> sep_cols;
        for (int j = 0; j < nc; ++j) {
            bool differs = false;
            for (const HeldFlip &fl : sw_n) {
                if (!fl.in_rhs)
                    continue;
                const double ts = tau_of(fl, j) != 0.0 || !std::isfinite(tau_of(fl, j))
                                      ? tau_of(fl, j)
                                      : moves_of(fl, j);
                if (!std::isfinite(ts) || !std::isfinite(ev_t_vec[static_cast<std::size_t>(j)]) ||
                    !taus_agree(ts, ev_t_vec[static_cast<std::size_t>(j)])) {
                    differs = true;
                    break;
                }
            }
            if (differs)
                sep_cols.push_back(j);
        }
        if (sep_cols.empty())
            return;
        bool non_commuting = false;
        // Does the event write a species read by any of sw_surfs?
        for (int r : sw_surfs) {
            if (r < 0 || r >= host.n_roots())
                continue;
            for (const HeldPartial &gp : plan.roots[static_cast<std::size_t>(r)].gx) {
                const auto u = static_cast<std::size_t>(gp.species);
                if (ev_x0[u] != ev_x1[u]) {
                    non_commuting = true;
                    break;
                }
            }
            if (non_commuting)
                break;
        }
        if (!non_commuting) {
            // Check flow commutation across (sw_o, sw_n) x (ev_x0, ev_x1)
            // and whether any event fire has h_x != I on a species whose flow jumps.
            std::vector<double> f00(static_cast<std::size_t>(n), 0.0);
            std::vector<double> f10(static_cast<std::size_t>(n), 0.0);
            std::vector<double> f01(static_cast<std::size_t>(n), 0.0);
            std::vector<double> f11(static_cast<std::size_t>(n), 0.0);
            auto eval_on = [&](const std::vector<HeldFlip> &fls, const std::vector<double> &xv,
                               std::vector<double> &out_f) {
                host.flip(fls);
                bool dep_rhs = false;
                host.update_dependents(t_evt, xv.data(), dep_rhs);
                integ.parameters_changed();
                integ.flows(t_evt, xv.data(), out_f.data());
            };
            eval_on(sw_o, ev_x0, f00);
            eval_on(sw_n, ev_x0, f10);
            eval_on(sw_o, ev_x1, f01);
            eval_on(sw_n, ev_x1, f11);
            restore_post_branches();
            for (int i = 0; i < n && !non_commuting; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                if (!std::isfinite(f00[ui]) || !std::isfinite(f10[ui]) || !std::isfinite(f01[ui]) ||
                    !std::isfinite(f11[ui])) {
                    non_commuting = true;
                    break;
                }
                crossing::Sum c;
                c.value = (f00[ui] - f10[ui]) - (f01[ui] - f11[ui]);
                c.scale = std::fabs(f00[ui]) + std::fabs(f10[ui]) + std::fabs(f01[ui]) +
                          std::fabs(f11[ui]);
                c.terms = (f00[ui] != 0.0 ? 1 : 0) + (f10[ui] != 0.0 ? 1 : 0) +
                          (f01[ui] != 0.0 ? 1 : 0) + (f11[ui] != 0.0 ? 1 : 0);
                if (!crossing::zero_to_within_rounding(c))
                    non_commuting = true;
            }
            if (!non_commuting) {
                for (const crossing::Fire &fire : ev_fires) {
                    for (std::size_t r = 0; r < fire.rows.size() && !non_commuting; ++r) {
                        const std::size_t krow = fire.rows[r];
                        double h_df = 0.0;
                        for (int j = 0; j < n; ++j) {
                            const auto uj = static_cast<std::size_t>(j);
                            h_df += fire.h_x[r * static_cast<std::size_t>(n) + uj] *
                                    (f00[uj] - f10[uj]);
                        }
                        const double df_k = f01[krow] - f11[krow];
                        crossing::Sum diff;
                        diff.value = h_df - df_k;
                        diff.scale = std::fabs(h_df) + std::fabs(df_k);
                        diff.terms = (h_df != 0.0 ? 1 : 0) + (df_k != 0.0 ? 1 : 0);
                        const double rel_tol = cols.event_jump_rel_tol();
                        const bool within_fd =
                            rel_tol > 0.0 &&
                            std::fabs(diff.value) <=
                                rel_tol * std::max(std::fabs(h_df), std::fabs(df_k));
                        if (!crossing::zero_to_within_rounding(diff) && !within_fd)
                            non_commuting = true;
                    }
                }
            }
        }
        if (non_commuting) {
            for (int j : sep_cols)
                add_unique(extra_at_a_tie, j);
        }
    };

    // 6. D15 near-tie checks (state switches <-> events, and state switches <-> scheduled).
    const double sw_band = std::max(root_tol, held::kHeldOrderBand * max_sw_sigma_t);
    const double ev_band = std::max(root_tol, held::kHeldOrderBand * max_ev_sigma_t);
    if (has_real_sw_hit && root_rhs && !root_new_flips.empty()) {
        if (last_sched.valid && t_evt > last_sched.t && t_evt - last_sched.t <= sw_band) {
            check_d15_pair(integ, host, plan, t_evt, x_after.data(), root_orig_flips,
                           root_new_flips, root_hit_surfaces, last_sched.orig_flips,
                           last_sched.new_flips, {}, extra_at_a_tie);
            restore_post_branches();
        }
        if (last_root.valid && t_evt > last_root.t &&
            t_evt - last_root.t <= std::max(sw_band, last_root.band)) {
            bool same_surf = false;
            for (int r : root_hit_surfaces)
                if (std::find(last_root.surfaces.begin(), last_root.surfaces.end(), r) !=
                    last_root.surfaces.end())
                    same_surf = true;
            if (!same_surf) {
                check_d15_pair(integ, host, plan, t_evt, x_after.data(), root_orig_flips,
                               root_new_flips, root_hit_surfaces, last_root.orig_flips,
                               last_root.new_flips, last_root.surfaces, extra_at_a_tie);
                restore_post_branches();
            }
        }
        if (last_event.valid && t_evt > last_event.t &&
            t_evt - last_event.t <= std::max(sw_band, last_event.band)) {
            check_d15_sw_ev(root_orig_flips, root_new_flips, root_hit_surfaces, last_event.x_before,
                            last_event.x_after, last_event.tau, last_event.fires);
        }
        if (next_sched_stop != nullptr && next_sched_stop->instant != nullptr &&
            next_sched_stop->t > t_evt && next_sched_stop->t - t_evt <= sw_band) {
            if (!next_sched_stop->instant->flips.empty()) {
                std::vector<HeldFlip> ns_orig, ns_new;
                for (const HeldFlip &fl : next_sched_stop->instant->flips) {
                    HeldFlip of = fl;
                    of.value = host.branch(fl.slot);
                    ns_orig.push_back(std::move(of));
                    ns_new.push_back(fl);
                }
                check_d15_pair(integ, host, plan, t_evt, x_after.data(), root_orig_flips,
                               root_new_flips, root_hit_surfaces, ns_orig, ns_new, {},
                               extra_at_a_tie);
                restore_post_branches();
            }
            if (!next_sched_stop->instant->event_stops.empty()) {
                for (const HeldEventStop &es : next_sched_stop->instant->event_stops) {
                    std::vector<double> tv(static_cast<std::size_t>(nc), 0.0);
                    if (es.tau.size() == static_cast<std::size_t>(nc))
                        tv = es.tau;
                    std::vector<double> x_sim;
                    cols.eval_events_map(next_sched_stop->t, x_after, {es.event_idx}, x_sim);
                    check_d15_sw_ev(root_orig_flips, root_new_flips, root_hit_surfaces, x_after,
                                    x_sim, tv, {});
                }
            }
        }
    }
    if (any_ev_fired && !fire_records.empty() && last_root.valid && t_evt > last_root.t &&
        t_evt - last_root.t <= std::max(ev_band, last_root.band)) {
        std::vector<double> ev_tv(static_cast<std::size_t>(nc), 0.0);
        for (const HeldEventFireInfo &fr : fire_records) {
            if (!fr.is_cascade) {
                ev_tv = tau_for_event(fr.event_idx);
                break;
            }
        }
        check_d15_sw_ev(last_root.orig_flips, last_root.new_flips, last_root.surfaces, x_before,
                        x_after, ev_tv, fires);
    }
    // A scheduled stop arriving within a recent state crossing's D15 band,
    // as apply_rooted_columns_batch's step 6d checks it: an intervening
    // stop (an event's, a non-RHS switch's or a smooth pulse's) sat between
    // them, so the crossing's own look at the next stop did not see this one.
    if (has_sched_flips && sched_rhs && last_root.valid && t_evt > last_root.t &&
        t_evt - last_root.t <= last_root.band) {
        check_d15_pair(integ, host, plan, t_evt, x_before.data(), sched_orig, sched_new, {},
                       last_root.orig_flips, last_root.new_flips, last_root.surfaces,
                       extra_at_a_tie);
        restore_post_branches();
    }
    // Map each fire to its primary root fire index (so cascades stay grouped with their
    // primary). Shared by the #2376 moved-fire commutation check and Step 7.
    std::vector<std::size_t> fire_primary(fire_records.size(), 0);
    for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
        if (!fire_records[fi].is_cascade || !fire_records[fi].armed_by.has_value())
            fire_primary[fi] = fi;
        else
            fire_primary[fi] = fire_primary[*fire_records[fi].armed_by];
    }

    // Issue #2376: a strict event fire moved 1 ulp past its crossing checks
    // commutation against any scheduled switch flips 1 ulp earlier, grouped
    // per column by crossing speed (flows/step-4 switches, assigned values,
    // assignment Jacobians, cascade/primary triggers, and event priorities).
    if (any_ev_fired && !fire_records.empty() && last_sched_any.valid &&
        std::nextafter(last_sched_any.t, std::numeric_limits<double>::infinity()) == t_evt) {
        std::set<int> moved_ev_ids;
        for (const HeldEventStop &es : sched_ev_stops) {
            if (es.moved_from_crossing)
                moved_ev_ids.insert(es.event_idx);
        }
        if (!moved_ev_ids.empty()) {
            std::set<int> ev_step4_slots;
            for (const HeldFlip &fl : ev_step4_new)
                ev_step4_slots.insert(fl.slot);

            auto restore_all_post = [&](const std::vector<HeldFlip> &g_new) {
                if (!g_new.empty())
                    host.flip(g_new);
                if (!sw_all_after.empty())
                    host.flip(sw_all_after);
                bool dep_rhs = false;
                host.update_dependents(t_evt, x_after.data(), dep_rhs);
                integ.parameters_changed();
            };

            auto sw_ev_flows_commute =
                [&](const std::vector<HeldFlip> &g_rhs_orig, const std::vector<HeldFlip> &g_rhs_new,
                    const std::vector<double> &x_ev_before, const std::vector<double> &x_ev_after,
                    const std::vector<std::size_t> &m_fire_indices) -> bool {
                std::vector<double> f00(static_cast<std::size_t>(n), 0.0);
                std::vector<double> f10(static_cast<std::size_t>(n), 0.0);
                std::vector<double> f01(static_cast<std::size_t>(n), 0.0);
                std::vector<double> f11(static_cast<std::size_t>(n), 0.0);
                auto eval_on = [&](const std::vector<HeldFlip> &base_sw,
                                   const std::vector<HeldFlip> &g_sw, const std::vector<double> &xv,
                                   std::vector<double> &out_f) {
                    if (!base_sw.empty())
                        host.flip(base_sw);
                    host.flip(g_sw);
                    bool dep_rhs = false;
                    host.update_dependents(t_evt, xv.data(), dep_rhs);
                    integ.parameters_changed();
                    integ.flows(t_evt, xv.data(), out_f.data());
                };
                eval_on(sw_all_before, g_rhs_orig, x_ev_before, f00);
                eval_on(sw_all_before, g_rhs_new, x_ev_before, f10);
                eval_on(sw_all_after, g_rhs_orig, x_ev_after, f01);
                eval_on(sw_all_after, g_rhs_new, x_ev_after, f11);
                restore_all_post(g_rhs_new);

                std::vector<double> v0(static_cast<std::size_t>(n), 0.0);
                for (int i = 0; i < n; ++i) {
                    const auto ui = static_cast<std::size_t>(i);
                    if (!std::isfinite(f00[ui]) || !std::isfinite(f10[ui]) ||
                        !std::isfinite(f01[ui]) || !std::isfinite(f11[ui]))
                        return false;
                    v0[ui] = f00[ui] - f10[ui];
                }
                std::vector<double> v = v0;
                std::map<std::size_t, std::vector<double>> v_after_fi;
                std::vector<char> assigned(static_cast<std::size_t>(n), 0);
                for (std::size_t fi : m_fire_indices) {
                    const crossing::Fire &fire = fires[fi];
                    const std::vector<double> *src_ptr = &v;
                    if (fire.reads_trigger_time) {
                        if (fire.armed_by.has_value()) {
                            auto it = v_after_fi.find(*fire.armed_by);
                            src_ptr = (it != v_after_fi.end()) ? &it->second : &v0;
                        } else {
                            src_ptr = &v0;
                        }
                    }
                    const std::vector<double> &src = *src_ptr;
                    std::vector<double> v_next = v;
                    for (std::size_t r = 0; r < fire.rows.size(); ++r) {
                        const std::size_t krow = fire.rows[r];
                        double h_df = 0.0;
                        for (int c = 0; c < n; ++c) {
                            const auto uc = static_cast<std::size_t>(c);
                            h_df += fire.h_x[r * static_cast<std::size_t>(n) + uc] * src[uc];
                        }
                        v_next[krow] = h_df;
                        assigned[krow] = 1;
                    }
                    v = std::move(v_next);
                    v_after_fi[fi] = v;
                }
                const double rel_tol = cols.event_jump_rel_tol();
                for (int i = 0; i < n; ++i) {
                    const auto ui = static_cast<std::size_t>(i);
                    const double df_after = f01[ui] - f11[ui];
                    if (!std::isfinite(v[ui]))
                        return false;
                    crossing::Sum diff;
                    diff.value = v[ui] - df_after;
                    if (!assigned[ui]) {
                        diff.scale = std::fabs(f00[ui]) + std::fabs(f10[ui]) + std::fabs(f01[ui]) +
                                     std::fabs(f11[ui]);
                        diff.terms = (f00[ui] != 0.0 ? 1 : 0) + (f10[ui] != 0.0 ? 1 : 0) +
                                     (f01[ui] != 0.0 ? 1 : 0) + (f11[ui] != 0.0 ? 1 : 0);
                        if (!crossing::zero_to_within_rounding(diff))
                            return false;
                    } else {
                        diff.scale = std::fabs(v[ui]) + std::fabs(df_after);
                        diff.terms = (v[ui] != 0.0 ? 1 : 0) + (df_after != 0.0 ? 1 : 0);
                        const bool within_fd =
                            rel_tol > 0.0 &&
                            std::fabs(diff.value) <=
                                rel_tol * std::max(std::fabs(v[ui]), std::fabs(df_after));
                        if (!crossing::zero_to_within_rounding(diff) && !within_fd)
                            return false;
                    }
                }
                return true;
            };

            auto vals_match = [](double a, double b, double rel_tol) -> bool {
                if (!std::isfinite(a) || !std::isfinite(b))
                    return false;
                crossing::Sum diff;
                diff.value = a - b;
                diff.scale = std::fabs(a) + std::fabs(b);
                diff.terms = (a != 0.0 ? 1 : 0) + (b != 0.0 ? 1 : 0);
                if (crossing::zero_to_within_rounding(diff))
                    return true;
                return rel_tol > 0.0 &&
                       std::fabs(diff.value) <= rel_tol * std::max(std::fabs(a), std::fabs(b));
            };

            // Collect primary moved fires that actually executed.
            std::vector<std::size_t> moved_primaries;
            for (std::size_t pfi = 0; pfi < fire_records.size(); ++pfi) {
                if (fire_records[pfi].is_cascade)
                    continue;
                const int pei = fire_records[pfi].event_idx;
                if (moved_ev_ids.count(pei) == 0)
                    continue;
                if (tau_for_event(pei).size() == static_cast<std::size_t>(nc))
                    moved_primaries.push_back(pfi);
            }

            for (int j = 0; j < nc; ++j) {
                if (std::find(extra_at_a_tie.begin(), extra_at_a_tie.end(), j) !=
                    extra_at_a_tie.end())
                    continue;

                // Partition moved primary fires by their crossing speed tv_j in column j.
                struct MovedGroup {
                    double tv = 0.0;
                    std::set<std::size_t> primaries;
                };
                std::vector<MovedGroup> m_groups;
                for (std::size_t pfi : moved_primaries) {
                    const double tv_j =
                        tau_for_event(fire_records[pfi].event_idx)[static_cast<std::size_t>(j)];
                    bool placed = false;
                    if (std::isfinite(tv_j)) {
                        for (MovedGroup &mg : m_groups) {
                            if (std::isfinite(mg.tv) && taus_agree(mg.tv, tv_j)) {
                                mg.primaries.insert(pfi);
                                placed = true;
                                break;
                            }
                        }
                    }
                    if (!placed) {
                        MovedGroup mg;
                        mg.tv = tv_j;
                        mg.primaries.insert(pfi);
                        m_groups.push_back(std::move(mg));
                    }
                }

                bool refused_j = false;
                for (const MovedGroup &mg : m_groups) {
                    if (refused_j)
                        break;
                    const double tv_j = mg.tv;
                    std::vector<std::size_t> m_fire_indices;
                    std::set<int> m_moved_slots;
                    for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
                        if (mg.primaries.count(fire_primary[fi]) > 0) {
                            m_fire_indices.push_back(fi);
                            const int ei = fire_records[fi].event_idx;
                            if (ei >= 0 && static_cast<std::size_t>(ei) < plan.event_meta.size()) {
                                for (int sl :
                                     plan.event_meta[static_cast<std::size_t>(ei)].moved_slots)
                                    m_moved_slots.insert(sl);
                            }
                        }
                    }
                    if (m_fire_indices.empty())
                        continue;

                    // Reconstruct M's pre- and post-state when non-M fires also ran at t_evt.
                    std::vector<double> x_ev_before = x_before;
                    std::vector<double> x_ev_after = x_after;
                    if (m_fire_indices.size() != fire_records.size()) {
                        std::vector<double> x_cur = x_before;
                        std::map<std::size_t, std::vector<double>> x_after_fi;
                        auto read_state_for = [&](std::size_t fi) -> const std::vector<double> & {
                            if (!fire_records[fi].from_trigger_time)
                                return x_cur;
                            if (fire_records[fi].read_after.has_value()) {
                                auto it = x_after_fi.find(*fire_records[fi].read_after);
                                if (it != x_after_fi.end())
                                    return it->second;
                            }
                            return x_before;
                        };
                        const std::size_t first_m = m_fire_indices.front();
                        for (std::size_t fi = 0; fi < first_m; ++fi) {
                            cols.eval_event_apply(t_evt, read_state_for(fi),
                                                  fire_records[fi].event_idx, x_cur);
                            x_after_fi[fi] = x_cur;
                        }
                        x_ev_before = x_cur;
                        for (std::size_t fi : m_fire_indices) {
                            cols.eval_event_apply(t_evt, read_state_for(fi),
                                                  fire_records[fi].event_idx, x_cur);
                            x_after_fi[fi] = x_cur;
                        }
                        x_ev_after = x_cur;
                    }

                    // Partition separating flips from last_sched_any by crossing speed ts.
                    struct SwGroup {
                        double ts = 0.0;
                        std::vector<std::size_t> indices;
                    };
                    std::vector<SwGroup> sw_groups;
                    for (std::size_t k = 0; k < last_sched_any.new_flips.size(); ++k) {
                        const HeldFlip &fl = last_sched_any.new_flips[k];
                        const double t_fl = tau_of(fl, j);
                        const double m_fl = moves_of(fl, j);
                        const double ts = (t_fl != 0.0 || !std::isfinite(t_fl)) ? t_fl : m_fl;
                        if (!std::isfinite(ts) || !std::isfinite(tv_j) || !taus_agree(ts, tv_j)) {
                            bool placed = false;
                            if (std::isfinite(ts)) {
                                for (SwGroup &sg : sw_groups) {
                                    if (std::isfinite(sg.ts) && taus_agree(sg.ts, ts)) {
                                        sg.indices.push_back(k);
                                        placed = true;
                                        break;
                                    }
                                }
                            }
                            if (!placed) {
                                SwGroup sg;
                                sg.ts = ts;
                                sg.indices.push_back(k);
                                sw_groups.push_back(std::move(sg));
                            }
                        }
                    }

                    const bool need_ht = (tv_j != 0.0 || !std::isfinite(tv_j));
                    const double rel_tol = cols.event_jump_rel_tol();

                    for (const SwGroup &sg : sw_groups) {
                        std::vector<HeldFlip> g_orig, g_new;
                        std::vector<HeldFlip> g_rhs_orig, g_rhs_new;
                        for (std::size_t k : sg.indices) {
                            const HeldFlip &of = last_sched_any.orig_flips[k];
                            const HeldFlip &nf = last_sched_any.new_flips[k];
                            g_orig.push_back(of);
                            g_new.push_back(nf);
                            if (nf.in_rhs) {
                                g_rhs_orig.push_back(of);
                                g_rhs_new.push_back(nf);
                            }
                        }

                        bool commutes = true;
                        // 1. RHS slot-move & flow/Jacobian commutation.
                        if (!g_rhs_orig.empty()) {
                            for (const HeldFlip &fl : g_rhs_new) {
                                if (m_moved_slots.count(fl.slot) > 0 ||
                                    ev_step4_slots.count(fl.slot) > 0) {
                                    commutes = false;
                                    break;
                                }
                            }
                            if (commutes && !sw_ev_flows_commute(g_rhs_orig, g_rhs_new, x_ev_before,
                                                                 x_ev_after, m_fire_indices)) {
                                commutes = false;
                            }
                        }

                        // 2. Assigned-value, trigger/cascade, priority, and Jacobian
                        // commutation (catches non-RHS switches, cascades, priorities, bends).
                        if (commutes) {
                            auto replay_on = [&](const std::vector<HeldFlip> &g_sw,
                                                 std::vector<double> &x_out,
                                                 std::vector<char> &trig_before,
                                                 std::vector<char> &rose_any) {
                                if (!sw_all_before.empty())
                                    host.flip(sw_all_before);
                                host.flip(g_sw);
                                bool dep_rhs = false;
                                host.update_dependents(t_evt, x_ev_before.data(), dep_rhs);
                                integ.parameters_changed();
                                cols.eval_event_triggers(t_evt, x_before, trig_before);
                                std::vector<char> trig_prev;
                                cols.eval_event_triggers(t_evt, x_ev_before, trig_prev);
                                rose_any.assign(trig_prev.size(), 0);
                                x_out = x_ev_before;
                                std::map<std::size_t, std::vector<double>> x_after_fi;
                                std::vector<char> trig_cur;
                                for (std::size_t fi : m_fire_indices) {
                                    const std::vector<double> *xr_ptr = &x_out;
                                    if (fire_records[fi].from_trigger_time) {
                                        if (fire_records[fi].read_after.has_value()) {
                                            auto it = x_after_fi.find(*fire_records[fi].read_after);
                                            xr_ptr = (it != x_after_fi.end()) ? &it->second
                                                                              : &x_ev_before;
                                        } else {
                                            xr_ptr = &x_before;
                                        }
                                    }
                                    cols.eval_event_apply(t_evt, *xr_ptr,
                                                          fire_records[fi].event_idx, x_out);
                                    x_after_fi[fi] = x_out;
                                    bool dep_rhs = false;
                                    host.update_dependents(t_evt, x_out.data(), dep_rhs);
                                    cols.eval_event_triggers(t_evt, x_out, trig_cur);
                                    for (std::size_t ei = 0; ei < trig_cur.size(); ++ei) {
                                        if (!trig_prev[ei] && trig_cur[ei])
                                            rose_any[ei] = 1;
                                    }
                                    trig_prev = trig_cur;
                                }
                            };

                            std::vector<double> x_old, x_new;
                            std::vector<char> trig_before_old, trig_before_new;
                            std::vector<char> rose_old, rose_new;
                            replay_on(g_orig, x_old, trig_before_old, rose_old);
                            replay_on(g_new, x_new, trig_before_new, rose_new);

                            // 2a-i: assigned values.
                            for (int i = 0; i < n && commutes; ++i) {
                                const auto ui = static_cast<std::size_t>(i);
                                if (!std::isfinite(x_old[ui]) || !std::isfinite(x_new[ui])) {
                                    commutes = false;
                                    break;
                                }
                                crossing::Sum xdiff;
                                xdiff.value = x_old[ui] - x_new[ui];
                                xdiff.scale = std::fabs(x_old[ui]) + std::fabs(x_new[ui]) +
                                              std::fabs(x_ev_before[ui]);
                                xdiff.terms = 3;
                                if (!crossing::zero_to_within_rounding(xdiff))
                                    commutes = false;
                            }

                            // 2a-ii: cascade rising edges and primary trigger truth.
                            if (commutes) {
                                if (rose_old != rose_new) {
                                    commutes = false;
                                } else {
                                    for (std::size_t fi : m_fire_indices) {
                                        if (fire_records[fi].is_cascade)
                                            continue;
                                        const int pei = fire_records[fi].event_idx;
                                        if (pei >= 0 &&
                                            static_cast<std::size_t>(pei) <
                                                trig_before_old.size() &&
                                            static_cast<std::size_t>(pei) <
                                                trig_before_new.size() &&
                                            trig_before_old[static_cast<std::size_t>(pei)] !=
                                                trig_before_new[static_cast<std::size_t>(pei)]) {
                                            commutes = false;
                                            break;
                                        }
                                    }
                                }
                            }

                            // 2b: event priority invariance when multiple events fire.
                            if (commutes && fire_records.size() >= 2) {
                                for (std::size_t fi = 0; fi < fire_records.size() && commutes;
                                     ++fi) {
                                    if (!sw_all_before.empty())
                                        host.flip(sw_all_before);
                                    host.flip(g_orig);
                                    bool dep_rhs = false;
                                    host.update_dependents(t_evt, fire_records[fi].x_at_read.data(),
                                                           dep_rhs);
                                    const double p_old =
                                        cols.eval_event_priority(t_evt, fire_records[fi].x_at_read,
                                                                 fire_records[fi].event_idx);
                                    host.flip(g_new);
                                    host.update_dependents(t_evt, fire_records[fi].x_at_read.data(),
                                                           dep_rhs);
                                    const double p_new =
                                        cols.eval_event_priority(t_evt, fire_records[fi].x_at_read,
                                                                 fire_records[fi].event_idx);
                                    if (!vals_match(p_old, p_new, 0.0))
                                        commutes = false;
                                }
                            }

                            // Restore post-event branches & dependents at x_after before 2c.
                            restore_all_post(g_new);

                            // 2c: event assignment Jacobian continuity (catches continuous
                            // bend/kink switches such as piecewise(time - c, time >= c, 0)).
                            if (commutes) {
                                std::vector<double> s_j0(static_cast<std::size_t>(n), 0.0);
                                for (int sp = 0; sp < n; ++sp) {
                                    const auto usp = static_cast<std::size_t>(sp);
                                    s_j0[usp] =
                                        s_before[static_cast<std::size_t>(j) *
                                                     static_cast<std::size_t>(n) +
                                                 usp] +
                                        (need_ht && std::isfinite(tv_j) ? f_before[usp] * tv_j
                                                                        : 0.0);
                                }
                                std::vector<double> s_j = s_j0;
                                std::map<std::size_t, std::vector<double>> s_j_after_fi;
                                for (std::size_t fi : m_fire_indices) {
                                    if (!commutes)
                                        break;
                                    const std::vector<double> *s_read_ptr = &s_j;
                                    if (fire_records[fi].from_trigger_time) {
                                        if (fire_records[fi].read_after.has_value()) {
                                            auto it =
                                                s_j_after_fi.find(*fire_records[fi].read_after);
                                            s_read_ptr =
                                                (it != s_j_after_fi.end()) ? &it->second : &s_j0;
                                        } else {
                                            s_read_ptr = &s_j0;
                                        }
                                    }
                                    const std::vector<double> &s_read = *s_read_ptr;
                                    HeldEventFireInfo info_old = fire_records[fi];
                                    if (!info_old.b_at_read.empty()) {
                                        for (const HeldFlip &fl : g_orig) {
                                            if (fl.slot >= 0 && static_cast<std::size_t>(fl.slot) <
                                                                    info_old.b_at_read.size())
                                                info_old
                                                    .b_at_read[static_cast<std::size_t>(fl.slot)] =
                                                    fl.value;
                                        }
                                        if (!plan.dependents.empty()) {
                                            std::vector<HeldFlip> b_flips;
                                            b_flips.reserve(info_old.b_at_read.size());
                                            for (std::size_t sl = 0; sl < info_old.b_at_read.size();
                                                 ++sl) {
                                                b_flips.push_back(HeldFlip{static_cast<int>(sl),
                                                                           info_old.b_at_read[sl],
                                                                           true,
                                                                           {},
                                                                           {}});
                                            }
                                            host.flip(b_flips);
                                            bool dep_rhs = false;
                                            host.update_dependents(t_evt, info_old.x_at_read.data(),
                                                                   dep_rhs);
                                            for (const HeldDependent &dep : plan.dependents) {
                                                if (dep.slot >= 0 &&
                                                    static_cast<std::size_t>(dep.slot) <
                                                        info_old.b_at_read.size()) {
                                                    info_old.b_at_read[static_cast<std::size_t>(
                                                        dep.slot)] = host.branch(dep.slot);
                                                }
                                            }
                                            restore_all_post(g_new);
                                        }
                                    }
                                    crossing::Fire fire_old;
                                    try {
                                        cols.build_event_fire_jacobian(
                                            t_evt, info_old, step4_assigned_before[fi],
                                            step4_species_moves[fi], need_ht, fire_old);
                                    } catch (const std::exception &) {
                                        commutes = false;
                                        break;
                                    }
                                    const crossing::Fire &fire_new = fires[fi];
                                    if (fire_old.rows.size() != fire_new.rows.size()) {
                                        commutes = false;
                                        break;
                                    }
                                    std::vector<double> s_j_next = s_j;
                                    for (std::size_t r = 0; r < fire_new.rows.size() && commutes;
                                         ++r) {
                                        // Compare h_p[:, j].
                                        const std::size_t hp_idx =
                                            r * static_cast<std::size_t>(nc) +
                                            static_cast<std::size_t>(j);
                                        if (!vals_match(fire_old.h_p[hp_idx], fire_new.h_p[hp_idx],
                                                        rel_tol)) {
                                            commutes = false;
                                            break;
                                        }
                                        // Compare h_t when tv_j moves.
                                        if (need_ht && !vals_match(fire_old.h_t[r], fire_new.h_t[r],
                                                                   rel_tol)) {
                                            commutes = false;
                                            break;
                                        }
                                        // Compare h_x on species moving in column j at read.
                                        double sj_row =
                                            fire_new.h_p[hp_idx] + (need_ht && std::isfinite(tv_j)
                                                                        ? fire_new.h_t[r] * tv_j
                                                                        : 0.0);
                                        for (int sp = 0; sp < n; ++sp) {
                                            const auto usp = static_cast<std::size_t>(sp);
                                            const std::size_t hx_idx =
                                                r * static_cast<std::size_t>(n) + usp;
                                            sj_row += fire_new.h_x[hx_idx] * s_read[usp];
                                            const bool sp_moves_j =
                                                s_read[usp] != 0.0 ||
                                                (!std::isfinite(tv_j) && f_before[usp] != 0.0);
                                            if (!sp_moves_j)
                                                continue;
                                            if (!vals_match(fire_old.h_x[hx_idx],
                                                            fire_new.h_x[hx_idx], rel_tol)) {
                                                commutes = false;
                                                break;
                                            }
                                        }
                                        s_j_next[fire_new.rows[r]] = sj_row;
                                    }
                                    s_j = std::move(s_j_next);
                                    s_j_after_fi[fi] = s_j;
                                }
                                restore_all_post(g_new);
                            }
                        }

                        if (!commutes) {
                            add_unique(extra_at_a_tie, j);
                            refused_j = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    // 7. G7 step 6: compute s⁺ column by column via crossing::batch_jump.
    std::vector<double> s_after = s_before;
    std::vector<int> at_a_tie = extra_at_a_tie;
    std::vector<int> no_tau = extra_no_tau;
    auto in_vec = [](const std::vector<int> &v, int j) {
        return std::find(v.begin(), v.end(), j) != v.end();
    };

    std::vector<double> primary_ev_tau_col(static_cast<std::size_t>(nc), 0.0);

    for (int j = 0; j < nc; ++j) {
        if (in_vec(no_tau, j) || in_vec(at_a_tie, j))
            continue;

        // Collect all distinct τ values among step-2 in-RHS jump flips and primary fires.
        bool finite = true;
        bool have_tau = false;
        bool multi_tau = false;
        double common_tau = 0.0;
        bool have_ev_tau = false;
        double ev_tau_j = 0.0;

        auto note_tau = [&](double v) {
            if (!std::isfinite(v)) {
                finite = false;
                return;
            }
            if (!have_tau) {
                common_tau = v;
                have_tau = true;
            } else if (!taus_agree(common_tau, v)) {
                multi_tau = true;
            }
        };

        for (const HeldFlip &fl : sw_new_all) {
            if (!fl.in_rhs && fire_records.empty())
                continue;
            note_tau(fl.tau.empty() ? 0.0 : tau_of(fl, j));
        }
        for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
            if (fire_records[fi].is_cascade)
                continue;
            const double tv =
                tau_for_event(fire_records[fi].event_idx)[static_cast<std::size_t>(j)];
            note_tau(tv);
            if (!have_ev_tau) {
                ev_tau_j = tv;
                have_ev_tau = true;
            }
        }
        if (have_ev_tau && std::isfinite(ev_tau_j))
            primary_ev_tau_col[static_cast<std::size_t>(j)] = ev_tau_j;

        if (!finite) {
            add_unique(no_tau, j);
            continue;
        }

        const double *sj = s_before.data() + static_cast<std::size_t>(j) * n;

        if (!multi_tau) {
            crossing::Batch b;
            b.n = static_cast<std::size_t>(n);
            b.np = 1;
            b.s_before.assign(sj, sj + n);
            b.f_before = f_before;
            b.f_after = f_after;
            b.tau = {have_tau ? common_tau : 0.0};
            b.fires.reserve(fires.size());
            for (const crossing::Fire &fr : fires) {
                crossing::Fire cf = fr;
                cf.h_p.resize(fr.rows.size());
                for (std::size_t r = 0; r < fr.rows.size(); ++r)
                    cf.h_p[r] =
                        fr.h_p[r * static_cast<std::size_t>(nc) + static_cast<std::size_t>(j)];
                b.fires.push_back(std::move(cf));
            }
            std::vector<double> got = crossing::batch_jump(b);
            std::copy(got.begin(), got.end(), s_after.begin() + static_cast<std::ptrdiff_t>(j * n));
            continue;
        }

        // Multiple distinct τ in column j (D12 tie: switch+event or multi-event).
        // First check if a step-2 state switch surface is written by an event.
        bool sw_written = false;
        for (int r : root_hit_surfaces) {
            if (r < 0 || r >= host.n_roots())
                continue;
            for (const HeldPartial &gp : plan.roots[static_cast<std::size_t>(r)].gx) {
                const auto u = static_cast<std::size_t>(gp.species);
                if (x_before[u] != x_after[u]) {
                    sw_written = true;
                    break;
                }
            }
        }
        if (sw_written) {
            add_unique(at_a_tie, j);
            continue;
        }

        // Group step-2 switch flips and primary fires by τ value.
        struct TauGroup {
            double tau = 0.0;
            std::vector<std::size_t> sw_indices;
            std::vector<std::size_t> fire_indices;
            std::vector<int> primary_events;
        };
        std::vector<TauGroup> groups;
        auto find_or_add_group = [&](double tv) -> TauGroup & {
            for (TauGroup &g : groups) {
                if (taus_agree(g.tau, tv))
                    return g;
            }
            groups.push_back(TauGroup{tv, {}, {}, {}});
            return groups.back();
        };
        for (std::size_t k = 0; k < sw_new_all.size(); ++k) {
            if (!sw_new_all[k].in_rhs && fire_records.empty())
                continue;
            const double tv = sw_new_all[k].tau.empty() ? 0.0 : tau_of(sw_new_all[k], j);
            find_or_add_group(tv).sw_indices.push_back(k);
        }
        for (std::size_t fi = 0; fi < fire_records.size(); ++fi) {
            const std::size_t pfi = fire_primary[fi];
            const double tv =
                tau_for_event(fire_records[pfi].event_idx)[static_cast<std::size_t>(j)];
            TauGroup &g = find_or_add_group(tv);
            g.fire_indices.push_back(fi);
            if (!fire_records[fi].is_cascade)
                g.primary_events.push_back(fire_records[fi].event_idx);
        }
        std::sort(groups.begin(), groups.end(),
                  [](const TauGroup &a, const TauGroup &b) { return a.tau < b.tau; });

        // Multi-event value-commutation check (catches e.g. event_touch_tie[tau=2.5]).
        std::vector<int> order_up, order_down;
        for (const TauGroup &g : groups)
            order_up.insert(order_up.end(), g.primary_events.begin(), g.primary_events.end());
        for (auto it = groups.rbegin(); it != groups.rend(); ++it)
            order_down.insert(order_down.end(), it->primary_events.begin(),
                              it->primary_events.end());
        if (order_up.size() >= 2 && order_up != order_down &&
            !cols.eval_event_orders_commute(t_evt, x_before, order_up, order_down)) {
            add_unique(at_a_tie, j);
            continue;
        }

        // Sensitivity & value commutation check: compose ascending vs descending τ groups.
        std::vector<double> scale(static_cast<std::size_t>(n), 0.0);
        std::vector<double> jump_scale(static_cast<std::size_t>(n), 0.0);
        std::vector<std::size_t> terms(static_cast<std::size_t>(n), 0);
        auto count_flow = [&](const std::vector<double> &fv, double tau) {
            for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
                const double term = std::fabs(fv[i] * tau);
                if (term != 0.0) {
                    scale[i] += term;
                    ++terms[i];
                }
            }
        };
        auto compose_order = [&](bool ascending, std::vector<double> &out_s,
                                 std::vector<double> &out_x) -> bool {
            out_s.assign(sj, sj + n);
            std::vector<double> x_cur = x_before;
            std::vector<double> f_cur = f_before;
            if (!sw_all_before.empty()) {
                host.flip(sw_all_before);
                bool dep_rhs = false;
                host.update_dependents(t_evt, x_cur.data(), dep_rhs);
                integ.parameters_changed();
            }
            const std::size_t m = groups.size();
            for (std::size_t gi = 0; gi < m; ++gi) {
                const TauGroup &g = groups[ascending ? gi : (m - 1 - gi)];
                if (!g.sw_indices.empty()) {
                    std::vector<HeldFlip> gfl;
                    gfl.reserve(g.sw_indices.size());
                    for (std::size_t si : g.sw_indices)
                        gfl.push_back(sw_new_all[si]);
                    host.flip(gfl);
                    bool dep_rhs = false;
                    host.update_dependents(t_evt, x_cur.data(), dep_rhs);
                    integ.parameters_changed();
                }
                std::vector<double> x_next = x_cur;
                if (!g.primary_events.empty()) {
                    cols.eval_events_map(t_evt, x_cur, g.primary_events, x_next);
                    if (!ev_step4_new.empty()) {
                        host.flip(ev_step4_new);
                        bool dep_rhs = false;
                        host.update_dependents(t_evt, x_next.data(), dep_rhs);
                        integ.parameters_changed();
                    }
                }
                std::vector<double> f_next(static_cast<std::size_t>(n), 0.0);
                if (gi + 1 == m) {
                    f_next = f_after;
                } else {
                    integ.flows(t_evt, x_next.data(), f_next.data());
                    if (!all_finite(f_next)) {
                        restore_post_branches();
                        return false;
                    }
                }
                count_flow(f_cur, g.tau);
                count_flow(f_next, g.tau);
                for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i)
                    jump_scale[i] += std::fabs((f_next[i] - f_cur[i]) * g.tau);

                crossing::Batch b;
                b.n = static_cast<std::size_t>(n);
                b.np = 1;
                b.s_before = out_s;
                b.f_before = f_cur;
                b.f_after = f_next;
                b.tau = {g.tau};
                std::map<std::size_t, std::size_t> place_map;
                for (std::size_t idx = 0; idx < g.fire_indices.size(); ++idx)
                    place_map[g.fire_indices[idx]] = idx;
                for (std::size_t idx = 0; idx < g.fire_indices.size(); ++idx) {
                    const crossing::Fire &fr = fires[g.fire_indices[idx]];
                    crossing::Fire cf = fr;
                    cf.place = idx;
                    cf.priority.reset();
                    if (cf.armed_by.has_value()) {
                        auto pm = place_map.find(*cf.armed_by);
                        if (pm != place_map.end())
                            cf.armed_by = pm->second;
                        else
                            cf.armed_by.reset();
                    }
                    cf.h_p.resize(fr.rows.size());
                    for (std::size_t r = 0; r < fr.rows.size(); ++r)
                        cf.h_p[r] =
                            fr.h_p[r * static_cast<std::size_t>(nc) + static_cast<std::size_t>(j)];
                    b.fires.push_back(std::move(cf));
                }
                out_s = crossing::batch_jump(b);
                x_cur = std::move(x_next);
                f_cur = std::move(f_next);
            }
            out_x = std::move(x_cur);
            restore_post_branches();
            return true;
        };

        std::vector<double> s_up, s_down, x_up, x_down;
        if (!compose_order(true, s_up, x_up) || !compose_order(false, s_down, x_down)) {
            add_unique(at_a_tie, j);
            continue;
        }
        bool agrees = true;
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
            crossing::Sum xdiff;
            xdiff.value = x_up[i] - x_down[i];
            xdiff.scale = std::fabs(x_up[i]) + std::fabs(x_down[i]) + std::fabs(x_before[i]);
            xdiff.terms = 3;
            if (!crossing::zero_to_within_rounding(xdiff)) {
                agrees = false;
                break;
            }
        }
        const double rel_tol = fires.empty() ? 0.0 : cols.event_jump_rel_tol();
        for (std::size_t i = 0; agrees && i < static_cast<std::size_t>(n); ++i) {
            crossing::Sum diff;
            diff.value = s_up[i] - s_down[i];
            diff.scale =
                scale[i] + 2.0 * std::fabs(sj[i]) + std::fabs(s_up[i]) + std::fabs(s_down[i]);
            diff.terms = terms[i] + 4;
            const bool within_fd =
                rel_tol > 0.0 &&
                std::fabs(diff.value) <=
                    rel_tol * std::max({std::fabs(s_up[i]), std::fabs(s_down[i]), jump_scale[i]});
            if (!crossing::zero_to_within_rounding(diff) && !within_fd) {
                agrees = false;
                break;
            }
        }
        if (!agrees) {
            add_unique(at_a_tie, j);
            continue;
        }
        std::copy(s_up.begin(), s_up.end(), s_after.begin() + static_cast<std::ptrdiff_t>(j * n));
    }

    // 8. G9 surface-landing sensitivity check after step-4 event landings
    //    (e.g. `surface_event`: refuses `xr`/`th` and borders `a=0`/`b=0`, keeps `te`).
    for (const SettledSurface &ss : ev_settled_surfaces) {
        if (!ss.exact_on || !ss.has_rhs_jump || !ss.flow_jumps_on_surface)
            continue;
        std::vector<double> gp(static_cast<std::size_t>(nc), 0.0);
        cols.eval_root_gp(ss.surface, t_evt, x_after.data(), gp);
        if (static_cast<int>(gp.size()) < nc)
            gp.resize(static_cast<std::size_t>(nc), 0.0);
        for (int j = 0; j < nc; ++j) {
            if (in_vec(no_tau, j) || in_vec(at_a_tie, j))
                continue;
            const double tau_ev = primary_ev_tau_col[static_cast<std::size_t>(j)];
            const double *sj = s_after.data() + static_cast<std::size_t>(j) * n;
            std::vector<double> Dj(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i)
                Dj[static_cast<std::size_t>(i)] =
                    sj[i] + f_after[static_cast<std::size_t>(i)] * tau_ev;
            const double c_term = gp[static_cast<std::size_t>(j)] + ss.gt * tau_ev;
            const crossing::Sum num = sparse_dot_plus(ss.sp, ss.gx, Dj.data(), c_term);
            if (num.terms > 0 && !crossing::zero_to_within_rounding(num))
                add_unique(no_tau, j);
        }
        if (ss.parked) {
            std::vector<int> border_cols;
            cols.eval_gdot_column_moves(ss.surface, t_evt, x_after.data(), s_after.data(),
                                        border_cols);
            for (int j : border_cols)
                add_unique(no_tau, j);
        }
    }

    if (!at_a_tie.empty() || !no_tau.empty())
        cols.refuse_columns(t_evt, at_a_tie, no_tau);

    // 9. G7 step 7: reschedule future with s⁺, sync roots, check flows, restart once.
    if (!moved_events.empty()) {
        HeldRescheduleResult rr = host.reschedule(t_evt, t_last, x_after.data(), s_after.data(),
                                                  moved_events, /*with_future=*/true);
        if (!rr.immediate_flips.empty()) {
            host.flip(rr.immediate_flips);
            as_written.replanned(t_evt, rr);
            bool dep_rhs = false;
            host.update_dependents(t_evt, x_after.data(), dep_rhs);
            integ.parameters_changed();
        }
        for (const HeldInstant &in : rr.instants)
            check_clocks(in, n);
        sched.replace_after(t_evt, std::move(rr.instants), rr.stops);
    }
    host.sync_event_roots();

    if (steps_on && (any_rhs || root_ch || any_ev_fired)) {
        check_flows(t_evt, s_after.data(), has_lim ? &lim : nullptr);
        watch_columns_past_surfaces(integ, host, plan, t_evt, integ.state(), s_after.data(),
                                    settle_info.surfaces);
        restart = true;
    }
    // The columns reach the row only through a restart: one that jumped,
    // or a batch that fired, at the last output too (as apply_stop and
    // apply_rooted_columns_batch hand theirs over), or that row reports
    // the state after the batch beside the columns before it.
    if (!restart && (any_ev_fired || s_after != s_before))
        restart = true;
    if (restart) {
        integ.restart(t_evt, integ.state(), s_after.data());
        if (has_lim)
            integ.set_restart_limit(t_evt, integ.state(), lim.data());
    }

    // 10. Record recent batches for subsequent D15 / moved-fire checks.
    if (has_sched_flips) {
        last_sched_any.valid = true;
        last_sched_any.t = t_evt;
        last_sched_any.band = 0.0;
        last_sched_any.orig_flips = sched_orig;
        last_sched_any.new_flips = sched_new;
        last_sched_any.surfaces.clear();
    }
    if (has_sched_flips && sched_rhs) {
        last_sched.valid = true;
        last_sched.t = t_evt;
        last_sched.band = 0.0;
        last_sched.orig_flips = std::move(sched_orig);
        last_sched.new_flips = std::move(sched_new);
        last_sched.surfaces.clear();
    }
    if (has_real_sw_hit && root_rhs && !root_new_flips.empty()) {
        last_root.valid = true;
        last_root.t = t_evt;
        last_root.band = sw_band;
        last_root.orig_flips = std::move(root_orig_flips);
        last_root.new_flips = std::move(root_new_flips);
        last_root.surfaces = std::move(root_hit_surfaces);
    }
    if (any_ev_fired && !fire_records.empty()) {
        last_event.valid = true;
        last_event.t = t_evt;
        last_event.band = ev_band;
        last_event.x_before = x_before;
        last_event.x_after = x_after;
        last_event.tau = primary_ev_tau_col;
        last_event.fires = std::move(fires);
    }
}

// Unified G7 steps 1-7 plain batch for models with events (issue #2056).
void Loop::apply_plain_event_batch(double t_evt, const Stop *sched_stop,
                                   const std::vector<RootHit> &all_hits, double root_tol) {
    const bool steps_on = t_evt < t_last;
    bool restart = (sched_stop != nullptr && sched_stop->pulse);
    bool any_rhs = false;
    bool root_ch = false;
    std::vector<double> lim;
    bool has_lim = false;

    std::vector<RootHit> switch_hits;
    std::vector<RootHit> event_hits;
    for (const RootHit &h : all_hits) {
        if (h.surface >= 0)
            switch_hits.push_back(h);
        if (h.event_idx >= 0)
            event_hits.push_back(h);
    }

    // G7 step 2: flip scheduled switch slots and settle located switch crossings.
    const bool flipped = sched_stop != nullptr && sched_stop->instant != nullptr &&
                         !sched_stop->instant->flips.empty();
    std::vector<double> u_arrived;
    if (flipped) {
        const std::vector<HeldFlip> &flips = sched_stop->instant->flips;
        if (has_roots)
            host.eval_roots(t_evt, integ.state(), u_arrived);
        host.check_departing_instant_refusals(t_evt, integ.state(), *sched_stop->instant);
        host.flip(flips);
        bool dep_rhs = false;
        host.update_dependents(t_evt, integ.state(), dep_rhs);
        integ.parameters_changed();
        const bool rhs = dep_rhs || std::any_of(flips.begin(), flips.end(),
                                                [](const HeldFlip &fl) { return fl.in_rhs; });
        if (rhs) {
            any_rhs = true;
            if (!sched_stop->instant->clocks.empty()) {
                integ.flows(t_evt, integ.state(), f.data());
                if (!all_finite(f))
                    land_clocks(integ, host, *sched_stop->instant, t_evt, f);
            }
        }
    }
    // A flip only the outputs read still moves the rooted slots that read
    // it (`X > thr` beside `thr := piecewise(0.5, time >= 2, 5)`), as
    // apply_stop settles them after every flip.
    if (has_roots && (!switch_hits.empty() || flipped)) {
        if (!switch_hits.empty()) {
            host.check_departing_refusals(t_evt, integ.state(), switch_hits);
            if (sched_stop == nullptr)
                host.check_rest(t_evt, t_prev_row, t_last, integ.state(), true);
        }
        bool rrhs = false;
        bool rch = false;
        settle_roots(integ, host, plan, t_evt, integ.state(), switch_hits, rrhs, rch, lim, has_lim,
                     /*allow_second_order_cascade=*/true, nullptr,
                     u_arrived.empty() ? nullptr : &u_arrived);
        any_rhs = any_rhs || rrhs;
        root_ch = root_ch || rch;
    }

    // G7 steps 3-5: fire events with step-4 re-reads after each immediate fire.
    const std::vector<HeldEventStop> empty_ev_stops;
    const std::vector<HeldEventStop> &sched_ev_stops =
        (sched_stop != nullptr && sched_stop->instant != nullptr) ? sched_stop->instant->event_stops
                                                                  : empty_ev_stops;
    AfterFires after;
    std::vector<int> fired_events;
    const bool any_ev_fired = as_written.fire(
        t_evt, sched_ev_stops, event_hits, {}, root_tol, /*on_crossing=*/true,
        [&](int ei) { after_fire(t_evt, ei, after); }, fired_events, nullptr);
    any_rhs = any_rhs || after.rhs;
    root_ch = root_ch || after.cells;
    if (after.has_lim) {
        lim = std::move(after.lim);
        has_lim = true;
    }

    // G7 step 7: reschedule moved future stops, sync event root directions,
    // and restart CVODES once if state, branches, or pulse changed.
    if (replan_after(t_evt, after.moved_events, nullptr))
        any_rhs = true;
    host.sync_event_roots();

    if (steps_on && (any_rhs || root_ch || any_ev_fired)) {
        check_flows(t_evt, nullptr, has_lim ? &lim : nullptr);
        restart = true;
    }
    if (restart) {
        integ.restart(t_evt, integ.state(), nullptr);
        if (has_lim)
            integ.set_restart_limit(t_evt, integ.state(), lim.data());
    }
}

// Applies a unified batch (optional scheduled stop `s` + located root hits
// `hits`) at `t_evt` when `has_roots && nc > 0` (contract G5, G7, D12, D15).
void Loop::apply_rooted_columns_batch(double t_evt, const Stop *sched_stop,
                                      const std::vector<RootHit> &hits, double root_tol,
                                      const Stop *next_sched_stop) {
    const bool steps_on = t_evt < t_last;
    const bool has_sched = sched_stop != nullptr && sched_stop->instant != nullptr &&
                           !sched_stop->instant->flips.empty();
    bool restart = (sched_stop != nullptr && sched_stop->pulse);

    // 1. Capture pre-batch state: s⁻, f⁻ (with scale/terms), and old slot values.
    const std::vector<double> s_before(integ.sensitivities(),
                                       integ.sensitivities() + static_cast<std::size_t>(n) *
                                                                   static_cast<std::size_t>(nc));
    std::vector<double> f_before(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_before_scale(static_cast<std::size_t>(n), 0.0);
    std::vector<std::size_t> f_before_terms(static_cast<std::size_t>(n), 0);
    integ.flows_with_scale(t_evt, integ.state(), f_before.data(), f_before_scale.data(),
                           f_before_terms.data());

    // Check departing D8 refusals before flipping.
    if (has_sched)
        host.check_departing_instant_refusals(t_evt, integ.state(), *sched_stop->instant);
    std::vector<double> u_arrived;
    if (has_sched)
        host.eval_roots(t_evt, integ.state(), u_arrived);
    if (!hits.empty())
        host.check_departing_refusals(t_evt, integ.state(), hits);

    // 2. Compute τ for every located root hit (before any branch flips!).
    std::map<int, RootTauInfo> hit_taus;
    std::vector<int> extra_no_tau;
    std::vector<int> extra_at_a_tie;
    auto add_unique = [](std::vector<int> &v, int j) {
        if (std::find(v.begin(), v.end(), j) == v.end())
            v.push_back(j);
    };
    double max_sigma_t = 0.0;
    bool has_real_hit = false;
    for (const RootHit &h : hits) {
        if (h.surface < 0 || h.surface >= host.n_roots())
            continue;
        if (hit_taus.find(h.surface) != hit_taus.end())
            continue;
        RootTauInfo rti =
            compute_root_tau(integ, host, plan, h.surface, h.grazing_near_miss, t_evt, t_span,
                             integ.state(), s_before, f_before, f_before_scale, f_before_terms);
        if (!h.grazing_near_miss) {
            has_real_hit = true;
            if (rti.reads_state && rti.sigma_t > max_sigma_t)
                max_sigma_t = rti.sigma_t;
        }
        // Refuse grazing jump columns even if the state bounces off the
        // surface without flipping (e.g. `graze_exact`).
        if (rti.has_rhs_jump && rti.grazing) {
            for (int j = 0; j < nc; ++j) {
                if (!std::isfinite(rti.tau[static_cast<std::size_t>(j)]))
                    add_unique(extra_no_tau, j);
            }
        }
        hit_taus.emplace(h.surface, std::move(rti));
    }
    if (!has_sched && !has_real_hit) {
        // Only grazing_near_miss hits arrived: refuse moving columns if any,
        // otherwise continue without flipping or restarting.
        if (!extra_no_tau.empty())
            host.columns().refuse_columns(t_evt, {}, extra_no_tau);
        return;
    }
    if (!has_sched && has_real_hit)
        host.check_rest(t_evt, t_prev_row, t_last, integ.state(), true);

    // Snapshot scheduled flips' old values before flipping.
    std::vector<HeldFlip> sched_orig;
    std::vector<HeldFlip> sched_new;
    bool sched_rhs = false;
    if (has_sched) {
        for (const HeldFlip &fl : sched_stop->instant->flips) {
            HeldFlip of = fl;
            of.value = host.branch(fl.slot);
            sched_orig.push_back(std::move(of));
            sched_new.push_back(fl);
            if (fl.in_rhs)
                sched_rhs = true;
        }
        host.flip(sched_stop->instant->flips);
        bool dep_rhs = false;
        if (host.update_dependents(t_evt, integ.state(), dep_rhs))
            sched_rhs = sched_rhs || dep_rhs;
        integ.parameters_changed();
    }

    // 3. Classify & flip rooted surfaces (allowing second-order parked
    //    cascades when a scheduled stop or primary root hit drove the batch).
    bool root_rhs = false;
    bool root_ch = false;
    std::vector<double> lim;
    bool has_lim = false;
    RootSettleInfo settle_info;
    const bool allow_cascade = has_sched || has_real_hit;
    settle_roots(integ, host, plan, t_evt, integ.state(), hits, root_rhs, root_ch, lim, has_lim,
                 allow_cascade, &settle_info, u_arrived.empty() ? nullptr : &u_arrived);

    // 4. Check coupled-SCC ties (G7/G9/D12, e.g. `joint_pair` and `coincident_state`):
    //    even if one surface of a coupled SCC stayed on its old branch in
    //    the joint G9 solution (`joint_pair` Row 1), separating their τ
    //    changes which crosses first and thus the trajectory.
    for (const SettledSurface &ss : settle_info.surfaces) {
        if (!ss.was_coupled || ss.scc_surfaces.empty())
            continue;
        auto it_a = hit_taus.find(ss.surface);
        if (it_a == hit_taus.end())
            continue;
        for (int peer : ss.scc_surfaces) {
            if (peer <= ss.surface)
                continue;
            auto it_b = hit_taus.find(peer);
            if (it_b == hit_taus.end())
                continue;
            if (!it_a->second.has_rhs_jump && !it_b->second.has_rhs_jump)
                continue;
            for (int j = 0; j < nc; ++j) {
                const double ta = it_a->second.tau[static_cast<std::size_t>(j)];
                const double tb = it_b->second.tau[static_cast<std::size_t>(j)];
                if (!std::isfinite(ta) || !std::isfinite(tb)) {
                    add_unique(extra_no_tau, j);
                } else if (!taus_agree(ta, tb)) {
                    add_unique(extra_at_a_tie, j);
                }
            }
        }
    }

    // Determine the driving crossing's τ for any cascaded flip (parked
    // cascade like `parked_on_surface` / `parked_zero_window`, or direct
    // off-surface update like `mod_state`'s inner comparison).
    auto driving_tau_for_col = [&](int j, bool &ambiguous) -> double {
        ambiguous = false;
        bool have = false;
        double val = 0.0;
        if (has_sched) {
            for (const HeldFlip &fl : sched_new) {
                if (!fl.in_rhs)
                    continue;
                const double t_fl = tau_of(fl, j);
                const double m_fl = moves_of(fl, j);
                const double rate = (t_fl != 0.0 || !std::isfinite(t_fl)) ? t_fl : m_fl;
                if (!have) {
                    val = rate;
                    have = true;
                } else if (!taus_agree(val, rate)) {
                    ambiguous = true;
                }
            }
        }
        for (const auto &[surf, rti] : hit_taus) {
            if (rti.grazing_near_miss)
                continue;
            const double rate = rti.tau[static_cast<std::size_t>(j)];
            if (!have) {
                val = rate;
                have = true;
            } else if (!taus_agree(val, rate)) {
                ambiguous = true;
            }
        }
        return have ? val : 0.0;
    };

    check_moved_surfaces(integ, host, plan, t_evt, t_span, integ.state(), settle_info, hit_taus,
                         s_before, f_before, f_before_scale, f_before_terms, driving_tau_for_col,
                         extra_at_a_tie);

    // Map surface -> SettledSurface for quick lookup of cascade status.
    std::map<int, const SettledSurface *> settled_by_surf;
    for (const SettledSurface &ss : settle_info.surfaces)
        settled_by_surf[ss.surface] = &ss;

    // 5. Build the unified batch flip list (scheduled + changed rooted flips).
    HeldInstant batch;
    batch.t = t_evt;
    std::vector<double> batch_old;
    if (has_sched) {
        for (std::size_t idx = 0; idx < sched_new.size(); ++idx) {
            batch.flips.push_back(sched_new[idx]);
            batch_old.push_back(sched_orig[idx].value);
        }
    }
    std::vector<HeldFlip> root_orig_flips;
    std::vector<HeldFlip> root_new_flips;
    std::vector<int> root_hit_surfaces;
    for (const auto &[surf, rti] : hit_taus) {
        if (!rti.grazing_near_miss)
            root_hit_surfaces.push_back(surf);
    }
    for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
        HeldFlip fl = settle_info.changed_flips[idx];
        const double ov = settle_info.changed_old[idx];
        const int surf = settle_info.changed_surface[idx];
        // Determine whether this slot is a jump or a bend.
        bool is_jump_slot = true;
        if (surf >= 0 && surf < host.n_roots()) {
            for (const HeldRootSlot &rsl : plan.roots[static_cast<std::size_t>(surf)].slots) {
                if (rsl.slot == fl.slot) {
                    is_jump_slot = rsl.is_jump;
                    break;
                }
            }
        } else {
            // Direct off-surface cascade (e.g. `mod_state` inner switch):
            // find its slot metadata.
            for (const HeldRoot &r : plan.roots) {
                for (const HeldRootSlot &rsl : r.slots) {
                    if (rsl.slot == fl.slot) {
                        is_jump_slot = rsl.is_jump;
                        break;
                    }
                }
            }
        }
        const auto s_it = settled_by_surf.find(surf);
        const bool is_cascade =
            (surf < 0) || (s_it != settled_by_surf.end() && s_it->second->from_parked_cascade) ||
            (hit_taus.find(surf) == hit_taus.end());
        std::vector<double> flip_tau(static_cast<std::size_t>(nc), 0.0);
        if (is_cascade) {
            for (int j = 0; j < nc; ++j) {
                bool amb = false;
                const double dt = driving_tau_for_col(j, amb);
                if (amb && fl.in_rhs && is_jump_slot)
                    add_unique(extra_at_a_tie, j);
                flip_tau[static_cast<std::size_t>(j)] = dt;
            }
        } else {
            auto ht = hit_taus.find(surf);
            if (ht != hit_taus.end())
                flip_tau = ht->second.tau;
        }
        if (fl.in_rhs) {
            fl.moves = flip_tau;
            if (is_jump_slot)
                fl.tau = flip_tau;
            else
                fl.tau.clear(); // Bend: s⁺ = s⁻ (G5)
        }
        HeldFlip of = fl;
        of.value = ov;
        root_orig_flips.push_back(std::move(of));
        root_new_flips.push_back(fl);
        batch.flips.push_back(std::move(fl));
        batch_old.push_back(ov);
    }

    // Check comoving-frame requirements on moving rooted jumps/bends.
    for (const HeldFlip &fl : root_new_flips) {
        if (fl.in_rhs && fl.moves.size() == static_cast<std::size_t>(nc))
            host.columns().check_root_comoving(t_evt, fl.moves);
    }

    // 6. Same-instant one-way coupling & D15 near-tie checks.
    // 6a. Same-instant scheduled + rooted pair: catches one-way coupling
    //     where flipping the scheduled switch changes a state surface's ġ
    //     even when f(t, x) itself commutes across the 4 corners.
    if (has_sched && sched_rhs && has_real_hit && root_rhs && !root_new_flips.empty()) {
        check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips, root_new_flips,
                       root_hit_surfaces, sched_orig, sched_new, {}, extra_at_a_tie);
    }
    // 6b. Same-instant distinct rooted surfaces (even in separate size-1
    //     Tarjan SCCs, i.e. one-way state-switch coupling).
    if (has_real_hit && root_rhs && root_hit_surfaces.size() >= 2) {
        std::map<int, std::pair<std::vector<HeldFlip>, std::vector<HeldFlip>>> by_surf;
        for (std::size_t idx = 0; idx < settle_info.changed_flips.size(); ++idx) {
            const int surf = settle_info.changed_surface[idx];
            if (surf < 0 || hit_taus.find(surf) == hit_taus.end())
                continue;
            by_surf[surf].first.push_back(root_orig_flips[idx]);
            by_surf[surf].second.push_back(root_new_flips[idx]);
        }
        std::vector<int> surfs;
        for (const auto &kv : by_surf)
            surfs.push_back(kv.first);
        for (std::size_t a = 0; a < surfs.size(); ++a) {
            for (std::size_t b = a + 1; b < surfs.size(); ++b) {
                const int ra = surfs[a];
                const int rb = surfs[b];
                check_d15_pair(integ, host, plan, t_evt, integ.state(), by_surf[ra].first,
                               by_surf[ra].second, {ra}, by_surf[rb].first, by_surf[rb].second,
                               {rb}, extra_at_a_tie);
            }
        }
    }
    // 6c. D15 near-tie checks against adjacent scheduled stops and recent
    //     different-surface root crossings (including root_on_t).
    const double root_band = std::max(root_tol, held::kHeldOrderBand * max_sigma_t);
    if (has_real_hit && root_rhs && !root_new_flips.empty()) {
        // Check against previous scheduled instant.
        if (last_sched.valid && t_evt > last_sched.t && t_evt - last_sched.t <= root_band) {
            check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips, root_new_flips,
                           root_hit_surfaces, last_sched.orig_flips, last_sched.new_flips, {},
                           extra_at_a_tie);
        }
        // Check against next scheduled instant ahead.
        if (next_sched_stop != nullptr && next_sched_stop->instant != nullptr &&
            !next_sched_stop->instant->flips.empty() && next_sched_stop->t > t_evt &&
            next_sched_stop->t - t_evt <= root_band) {
            std::vector<HeldFlip> ns_orig, ns_new;
            for (const HeldFlip &fl : next_sched_stop->instant->flips) {
                HeldFlip of = fl;
                of.value = host.branch(fl.slot);
                ns_orig.push_back(std::move(of));
                ns_new.push_back(fl);
            }
            check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips, root_new_flips,
                           root_hit_surfaces, ns_orig, ns_new, {}, extra_at_a_tie);
        }
        // Check against previous different-surface root crossing.
        if (last_root.valid && t_evt > last_root.t &&
            t_evt - last_root.t <= std::max(root_band, last_root.band)) {
            bool same_surface = false;
            for (int r : root_hit_surfaces) {
                if (std::find(last_root.surfaces.begin(), last_root.surfaces.end(), r) !=
                    last_root.surfaces.end()) {
                    same_surface = true;
                    break;
                }
            }
            if (!same_surface) {
                check_d15_pair(integ, host, plan, t_evt, integ.state(), root_orig_flips,
                               root_new_flips, root_hit_surfaces, last_root.orig_flips,
                               last_root.new_flips, last_root.surfaces, extra_at_a_tie);
            }
        }
    }
    // 6d. Scheduled stop arriving within a recent state crossing's D15 band
    //     (catches cases where an intervening non-RHS or smooth-pulse stop
    //     sat between the state crossing and this scheduled instant).
    if (has_sched && sched_rhs && last_root.valid && t_evt > last_root.t &&
        t_evt - last_root.t <= last_root.band) {
        check_d15_pair(integ, host, plan, t_evt, integ.state(), sched_orig, sched_new, {},
                       last_root.orig_flips, last_root.new_flips, last_root.surfaces,
                       extra_at_a_tie);
    }

    // 7. Compute f⁺ and jump the columns once for the whole batch (G5, G7).
    const bool any_rhs = sched_rhs || root_rhs;
    Jump jump(integ, host, batch);
    const bool jumps = jump.any() || !extra_at_a_tie.empty() || !extra_no_tau.empty();

    if (!batch.flips.empty() && jumps) {
        std::vector<HeldFlip> leaves = batch.flips;
        for (std::size_t idx = 0; idx < leaves.size(); ++idx)
            leaves[idx].value = batch_old[idx];
        host.require_finite_before(t_evt, integ.state(), f_before.data(), leaves);
        jump.seed(s_before, f_before, batch_old);
    }

    std::vector<double> s_after;
    if ((steps_on && (any_rhs || root_ch)) || jumps) {
        if (has_lim) {
            f = lim;
        } else {
            integ.flows(t_evt, integ.state(), f.data());
            if (has_sched && !all_finite(f))
                land_clocks(integ, host, *sched_stop->instant, t_evt, f);
        }
        host.require_finite(t_evt, integ.state(), f.data(), nullptr);
        restart = true;
    } else if (has_sched && sched_rhs && !sched_stop->instant->clocks.empty()) {
        integ.flows(t_evt, integ.state(), f.data());
        if (!all_finite(f))
            land_clocks(integ, host, *sched_stop->instant, t_evt, f);
    }

    if (jumps) {
        if (batch.flips.empty()) {
            host.columns().refuse_columns(t_evt, extra_at_a_tie, extra_no_tau);
        }
        s_after = jump.after(t_evt, integ.state(), f, extra_at_a_tie, extra_no_tau);
    }
    if (steps_on && (any_rhs || root_ch)) {
        const double *s_at = jumps ? s_after.data() : integ.sensitivities();
        check_flows(t_evt, s_at, has_lim ? &lim : nullptr);
        watch_columns_past_surfaces(integ, host, plan, t_evt, integ.state(), s_at,
                                    settle_info.surfaces);
    }
    if (restart) {
        if (s_after.empty())
            s_after = s_before;
        integ.restart(t_evt, integ.state(), s_after.data());
        if (has_lim)
            integ.set_restart_limit(t_evt, integ.state(), lim.data());
    }

    // 8. Record recent batches for subsequent D15 checks.
    if (has_sched && sched_rhs) {
        last_sched.valid = true;
        last_sched.t = t_evt;
        last_sched.band = 0.0;
        last_sched.orig_flips = std::move(sched_orig);
        last_sched.new_flips = std::move(sched_new);
        last_sched.surfaces.clear();
    }
    if (has_real_hit && root_rhs && !root_new_flips.empty()) {
        last_root.valid = true;
        last_root.t = t_evt;
        last_root.band = root_band;
        last_root.orig_flips = std::move(root_orig_flips);
        last_root.new_flips = std::move(root_new_flips);
        last_root.surfaces = std::move(root_hit_surfaces);
    }
}

// Applies scheduled stop `s` at `s.t`.
void Loop::apply_stop(const Stop &s, const std::vector<RootHit> &extra_hits) {
    const bool steps_on = s.t < t_last;
    bool restart = s.pulse;
    std::vector<double> s_after;
    std::vector<double> u_arrived;
    if (s.instant != nullptr && !s.instant->flips.empty()) {
        const std::vector<HeldFlip> &flips = s.instant->flips;
        if (has_roots)
            host.eval_roots(s.t, integ.state(), u_arrived);
        host.check_departing_instant_refusals(s.t, integ.state(), *s.instant);
        Jump jump(integ, host, *s.instant);
        const bool jumps = jump.any();
        if (jumps)
            jump.before(s.t, integ.state());
        host.flip(flips);
        bool dep_rhs = false;
        host.update_dependents(s.t, integ.state(), dep_rhs);
        integ.parameters_changed();
        const bool rhs = dep_rhs || std::any_of(flips.begin(), flips.end(),
                                                [](const HeldFlip &fl) { return fl.in_rhs; });
        if ((steps_on && rhs) || jumps) {
            integ.flows(s.t, integ.state(), f.data());
            if (!all_finite(f))
                land_clocks(integ, host, *s.instant, s.t, f);
            host.require_finite(s.t, integ.state(), f.data(), nullptr);
            restart = true;
        } else if (rhs && !s.instant->clocks.empty()) {
            integ.flows(s.t, integ.state(), f.data());
            if (!all_finite(f))
                land_clocks(integ, host, *s.instant, s.t, f);
        }
        if (jumps)
            s_after = jump.after(s.t, integ.state(), f);
        if (steps_on && rhs && nc > 0)
            check_flows(s.t, jumps ? s_after.data() : integ.sensitivities());
    }
    std::vector<double> lim;
    bool has_lim = false;
    if (has_roots) {
        if (!extra_hits.empty())
            host.check_departing_refusals(s.t, integ.state(), extra_hits);
        bool root_rhs = false;
        bool root_ch = false;
        settle_roots(integ, host, plan, s.t, integ.state(), extra_hits, root_rhs, root_ch, lim,
                     has_lim, /*allow_second_order_cascade=*/true, nullptr,
                     u_arrived.empty() ? nullptr : &u_arrived);
        if (steps_on && (root_rhs || root_ch)) {
            check_flows(
                s.t, nc > 0 ? (s_after.empty() ? integ.sensitivities() : s_after.data()) : nullptr,
                has_lim ? &lim : nullptr);
            restart = true;
        }
    }
    if (restart) {
        if (nc > 0 && s_after.empty())
            s_after.assign(integ.sensitivities(),
                           integ.sensitivities() + static_cast<std::size_t>(n) * nc);
        integ.restart(s.t, integ.state(), nc > 0 ? s_after.data() : nullptr);
        if (has_lim)
            integ.set_restart_limit(s.t, integ.state(), lim.data());
    }
}

void Loop::apply_roots(double t_root, const std::vector<RootHit> &hits) {
    // Contract D8: refuse if a departing branch is marked not finite
    // on the surface just reached.
    host.check_departing_refusals(t_root, integ.state(), hits);
    // Check #1548 rest before flipping if a root landed at a receding/rest state.
    host.check_rest(t_root, t_prev_row, t_last, integ.state(), true);
    bool root_rhs = false;
    bool root_ch = false;
    std::vector<double> lim;
    bool has_lim = false;
    settle_roots(integ, host, plan, t_root, integ.state(), hits, root_rhs, root_ch, lim, has_lim,
                 /*allow_second_order_cascade=*/true);
    // When no branch changed (grazing touch or 1-ulp interpolant
    // bounce), the ODE did not change: do not restart CVODES, so it
    // continues smoothly past `t_root` without re-triggering.
    if (t_root < t_last && (root_rhs || root_ch)) {
        check_flows(t_root, nullptr, has_lim ? &lim : nullptr);
        integ.restart(t_root, integ.state(), nullptr);
        if (has_lim)
            integ.set_restart_limit(t_root, integ.state(), lim.data());
    }
}

void Loop::after_fire(double t, int fired, AfterFires &out) {
    if (host.event_moves_schedule(fired)) {
        out.moved_events.push_back(fired);
        if (flip_replanned(t, host.reschedule(t, t_last, integ.state(), nullptr, {fired},
                                              /*with_future=*/false)))
            out.rhs = true;
    }
    if (!has_roots)
        return;
    host.note_event_on_surface(t, integ.state(), fired);
    bool rhs = false;
    bool cells = false;
    std::vector<double> lim;
    bool has_lim = false;
    RootSettleInfo info;
    settle_roots(integ, host, plan, t, integ.state(), {}, rhs, cells, lim, has_lim,
                 /*allow_second_order_cascade=*/true, nc > 0 ? &info : nullptr);
    out.rhs = out.rhs || rhs;
    out.cells = out.cells || cells;
    for (SettledSurface &ss : info.surfaces)
        out.settled.push_back(std::move(ss));
    if (has_lim) {
        out.lim = std::move(lim);
        out.has_lim = true;
    }
}

bool Loop::flip_replanned(double t, const HeldRescheduleResult &rr) {
    if (rr.immediate_flips.empty())
        return false;
    host.flip(rr.immediate_flips);
    as_written.replanned(t, rr);
    bool dep_rhs = false;
    host.update_dependents(t, integ.state(), dep_rhs);
    integ.parameters_changed();
    return true;
}

bool Loop::replan_after(double t, const std::vector<int> &moved_events, const double *s) {
    if (moved_events.empty())
        return false;
    HeldRescheduleResult rr =
        host.reschedule(t, t_last, integ.state(), s, moved_events, /*with_future=*/true);
    const bool moved = flip_replanned(t, rr);
    for (const HeldInstant &in : rr.instants)
        check_clocks(in, n);
    sched.replace_after(t, std::move(rr.instants), rr.stops);
    return moved;
}

void Loop::check_flows(double t, const double *s, const std::vector<double> *lim) {
    if (lim != nullptr) {
        host.require_finite(t, integ.state(), lim->data(), nullptr);
        return;
    }
    const bool cols = integ.flows(t, integ.state(), f.data(), nc > 0 ? s : nullptr,
                                  nc > 0 ? fs.data() : nullptr) &&
                      nc > 0;
    if (cols && !all_finite(fs))
        columns_inside(integ, host, t, integ.state(), f, s, fs);
    host.require_finite(t, integ.state(), f.data(), cols ? fs.data() : nullptr);
}

} // namespace bngsim::held
