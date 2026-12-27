#include "frame_meter_tracker.h"
#include <algorithm>
#include <cmath>

using namespace std;

namespace st6
{

    namespace
    {
        constexpr size_t kHistoryLimit = 400;
    }

    FrameMeterTracker::FrameMeterTracker()
    {
        reset();
    }

    void FrameMeterTracker::reset()
    {
        p1_ = PlayerState{};
        p2_ = PlayerState{};
        history_.clear();
    }

    const FrameMeterTracker::Sample *FrameMeterTracker::find_sample(int frame) const
    {
        for (auto it = history_.rbegin(); it != history_.rend(); ++it)
        {
            if (it->frame == frame)
                return &(*it);
            if (it->frame < frame)
                break;
        }
        return nullptr;
    }

    const FrameMeterTracker::Sample *FrameMeterTracker::sample_before(int frame) const
    {
        for (auto it = history_.rbegin(); it != history_.rend(); ++it)
        {
            if (it->frame < frame)
                return &(*it);
        }
        return nullptr;
    }

    void FrameMeterTracker::finalize_action(int player, PlayerState &ps, int end_frame,
                                            vector<FmActionFact> &out)
    {
        if (!ps.have_action)
            return;
        const bool has_active = (ps.active_len > 0 || ps.active_first_frame >= 0);
        if (has_active || ps.recovery_len > 0)
        {
            FmActionFact fact = judge(player, ps, end_frame);
            if (fact.measured_total > 0)
                out.push_back(fact);
        }
        ps.have_action = false;
        ps.startup_len = ps.active_len = ps.recovery_len = 0;
        ps.phase = 0;
        ps.active_first_frame = -1;
        ps.recovery_first_frame = -1;
    }

    void FrameMeterTracker::on_block_complete(int player, PlayerState &ps, FmState state, int len,
                                              int first_frame, int current_frame,
                                              vector<FmActionFact> &out)
    {
        if (len <= 0)
            return;

        if (state == FmState::Startup)
        {
            // New move: finalize the previous move if it was still pending.
            if (ps.have_action)
                finalize_action(player, ps, current_frame - 1, out);
            ps.have_action = true;
            ps.start_frame = first_frame;
            ps.startup_len = len;
            ps.active_len = 0;
            ps.recovery_len = 0;
            ps.phase = 1;
            ps.active_first_frame = -1;
            ps.recovery_first_frame = -1;
        }
        else if (state == FmState::Active)
        {
            if (!ps.have_action)
                return;
            if (ps.phase == 1)
            {
                ps.active_first_frame = first_frame;
                ps.active_len = len;
                ps.phase = 2;
            }
            else if (ps.phase == 2)
            {
                // Multi-hit active block separated by a gap.
                ps.active_len += len;
            }
        }
        else if (state == FmState::Recovery || state == FmState::OtherRecovery)
        {
            if (!ps.have_action)
                return;
            if (ps.recovery_len == 0)
                ps.recovery_first_frame = first_frame;
            ps.recovery_len += len;
            ps.phase = 3;
        }
        else if (state == FmState::PostDamageBlockRecovery)
        {
            // Being put into post-damage/block recovery (yellow) ends our
            // move (or cancels startup).
            if (ps.have_action)
                finalize_action(player, ps, current_frame - 1, out);
        }
    }

    FmActionFact FrameMeterTracker::judge(int player, const PlayerState &ps, int end_frame) const
    {
        FmActionFact fact;
        fact.player = player;
        fact.start_frame = ps.start_frame;
        fact.end_frame = end_frame;
        fact.measured_startup = ps.startup_len + 1;
        fact.measured_active = ps.active_len;
        fact.measured_recovery = ps.recovery_len;
        fact.measured_total = ps.startup_len + ps.active_len + ps.recovery_len;
        fact.active_start_frame = ps.active_first_frame;
        fact.active_end_frame = ps.recovery_first_frame >= 0
                                    ? ps.recovery_first_frame - 1
                                    : (ps.active_first_frame >= 0 ? ps.active_first_frame + max(ps.active_len, 1) - 1 : -1);
        fact.outcome = "unknown";
        fact.hit_frame = -1;
        fact.opp_state_at_hit = "none";
        fact.confidence = 0.0;

        if (ps.active_first_frame < 0 || ps.active_len <= 0)
        {
            // No active hitbox (projectile / movement) -> cannot judge a hit from HP alone.
            fact.outcome = ps.active_len == 0 ? "unknown" : "whiff";
            return fact;
        }

        const int lo = ps.active_first_frame - 2;
        const int hi = (ps.recovery_first_frame >= 0)
                           ? ps.recovery_first_frame + 3
                           : ps.active_first_frame + ps.active_len + 8;

        auto opp_hp = [&](const Sample &s) { return player == 1 ? s.hp_p2 : s.hp_p1; };
        auto opp_drive = [&](const Sample &s) { return player == 1 ? s.drive_p2 : s.drive_p1; };
        auto opp_state = [&](const Sample &s) { return player == 1 ? s.state_p2 : s.state_p1; };
        auto attacker_panel = [&](const Sample &s) { return player == 1 ? s.panel_p1 : s.panel_p2; };

        auto counter_state_for = [&](int hit_frame, FmState &st)
        {
            st = FmState::Empty;
            for (int back = 1; back <= 4; ++back)
            {
                const Sample *before = find_sample(hit_frame - back);
                if (!before)
                    continue;
                const FmState s = opp_state(*before);
                if (s == FmState::Startup)
                {
                    st = s;
                    return true;
                }
                if (st == FmState::Empty || st == FmState::PostDamageBlockRecovery)
                    st = s;
            }
            return false;
        };

        // Primary judgement: opponent post-damage/block recovery (yellow =
        // cannot act) appearance (contact) + center attack data panel
        // (Damage value of the attacker at contact).
        {
            int contact_frame = -1;
            for (const Sample &s : history_)
            {
                if (s.frame < ps.active_first_frame - 1 || s.frame > hi)
                    continue;
                if (opp_state(s) == FmState::PostDamageBlockRecovery)
                {
                    contact_frame = s.frame;
                    break;
                }
            }
            if (contact_frame >= 0)
            {
                int panel_val = -1;
                for (int delta : {0, 1, 2, -1})
                {
                    const Sample *s = find_sample(contact_frame + delta);
                    if (!s)
                        continue;
                    const int v = attacker_panel(*s);
                    if (v >= 0)
                    {
                        panel_val = v;
                        break;
                    }
                }
                if (panel_val >= 0)
                {
                    if (panel_val > 0)
                    {
                        fact.hit_frame = contact_frame;
                        FmState st = FmState::Empty;
                        if (counter_state_for(contact_frame, st))
                        {
                            fact.outcome = "counter";
                            fact.opp_state_at_hit = "startup";
                        }
                        else
                        {
                            fact.outcome = "hit";
                            fact.opp_state_at_hit = fm_state_name(st);
                        }
                        fact.confidence = 0.95;
                    }
                    else
                    {
                        fact.outcome = "block";
                        fact.opp_state_at_hit = "post_damage_block_recovery";
                        fact.confidence = 0.9;
                    }
                    return fact;
                }
            }
        }

        // Fallback: HP / Drive gauges (used when the attack-data panel is hidden
        // or unreadable, e.g. outside training mode).
        const Sample *baseline = sample_before(lo);
        if (!baseline)
            baseline = sample_before(ps.active_first_frame);
        if (!baseline)
        {
            fact.outcome = "unknown";
            return fact;
        }

        const double base_hp = opp_hp(*baseline);
        const double base_drive = opp_drive(*baseline);
        if (base_hp <= 0.001)
        {
            fact.outcome = "unknown";
            return fact;
        }

        double min_hp = base_hp;
        double min_drive = base_drive;
        int first_hp_drop = -1;
        bool saw_cannot_act = false;
        bool saw_any = false;
        bool saw_valid_hp = false;
        bool saw_valid_drive = false;

        for (const Sample &s : history_)
        {
            if (s.frame < lo || s.frame > hi)
                continue;
            saw_any = true;
            const double h = opp_hp(s);
            const double d = opp_drive(s);
            if (h >= 0.0)
            {
                saw_valid_hp = true;
                if (h < min_hp)
                {
                    if (h < base_hp - 0.005 && first_hp_drop < 0)
                        first_hp_drop = s.frame;
                    min_hp = h;
                }
            }
            if (d >= 0.0)
            {
                saw_valid_drive = true;
                if (d < min_drive)
                    min_drive = d;
            }
            if (opp_state(s) == FmState::PostDamageBlockRecovery)
                saw_cannot_act = true;
        }

        if (!saw_any)
        {
            fact.outcome = "unknown";
            return fact;
        }

        fact.confidence = 0.85;

        if (saw_valid_hp && first_hp_drop >= 0 && base_hp - min_hp > 0.005)
        {
            fact.hit_frame = first_hp_drop;
            // Counter hit: opponent was in startup (green) just before the hit.
            // HP detection can lag by a frame or two, so look back a few frames.
            FmState st = FmState::Empty;
            const bool is_counter = counter_state_for(first_hp_drop, st);
            if (is_counter)
            {
                fact.outcome = "counter";
                fact.opp_state_at_hit = "startup";
            }
            else
            {
                fact.outcome = "hit";
                fact.opp_state_at_hit = fm_state_name(st);
            }
            fact.confidence = 0.95;
            return fact;
        }

        if (saw_valid_hp && base_drive > 0.001 && saw_valid_drive &&
            base_drive - min_drive > 0.02 && saw_cannot_act)
        {
            fact.outcome = "block";
            fact.opp_state_at_hit = "post_damage_block_recovery";
            fact.confidence = 0.9;
            return fact;
        }

        if (!saw_valid_hp)
        {
            fact.outcome = "unknown";
            fact.confidence = 0.3;
            return fact;
        }

        fact.outcome = "whiff";
        fact.confidence = 0.8;
        return fact;
    }

    vector<FmActionFact> FrameMeterTracker::update(int frame, const FrameMeterBars &bars,
                                                   const PanelData &panel,
                                                   double hp_p1, double hp_p2,
                                                   double drive_p1, double drive_p2)
    {
        vector<FmActionFact> out;

        const vector<MeterRun> runs_p1 = fm_extract_runs(bars.p1, true);
        const vector<MeterRun> runs_p2 = fm_extract_runs(bars.p2, true);

        const Sample sample_now{
            frame, hp_p1, hp_p2, drive_p1, drive_p2,
            runs_p1.empty() ? FmState::Empty : runs_p1.back().state,
            runs_p2.empty() ? FmState::Empty : runs_p2.back().state,
            panel.p1_damage, panel.p2_damage};
        history_.push_back(sample_now);
        while (history_.size() > kHistoryLimit)
            history_.pop_front();

        auto process = [&](int player, PlayerState &ps, const vector<MeterRun> &runs)
        {
            if (runs.empty())
            {
                if (ps.has_prev_run)
                {
                    // The bar dimmed / disappeared: the last observed block
                    // ended and the sequence is over.
                    on_block_complete(player, ps, ps.prev_run.state, ps.prev_run.length,
                                      ps.prev_run_first_frame, frame, out);
                    ps.has_prev_run = false;
                }
                if (ps.have_action)
                    finalize_action(player, ps, frame - 1, out);
                return;
            }

            const MeterRun &cur = runs.back();
            if (ps.has_prev_run)
            {
                const bool reset = cur.start < ps.prev_run.start - 2;
                const bool changed = cur.state != ps.prev_run.state || cur.start != ps.prev_run.start || reset;
                if (changed)
                {
                    on_block_complete(player, ps, ps.prev_run.state, ps.prev_run.length,
                                      ps.prev_run_first_frame, frame, out);
                    if (reset && ps.have_action)
                        finalize_action(player, ps, frame - 1, out);
                    ps.prev_run = cur;
                    ps.prev_run_first_frame = frame;
                }
                else
                {
                    ps.prev_run = cur;
                }
            }
            else
            {
                ps.prev_run = cur;
                ps.prev_run_first_frame = frame;
                ps.has_prev_run = true;
            }
        };

        process(1, p1_, runs_p1);
        process(2, p2_, runs_p2);
        return out;
    }

    vector<FmActionFact> FrameMeterTracker::finish()
    {
        vector<FmActionFact> out;
        auto flush = [&](int player, PlayerState &ps)
        {
            if (ps.has_prev_run)
            {
                on_block_complete(player, ps, ps.prev_run.state, ps.prev_run.length,
                                  ps.prev_run_first_frame,
                                  history_.empty() ? 0 : history_.back().frame + 1, out);
                ps.has_prev_run = false;
            }
            if (ps.have_action)
                finalize_action(player, ps, history_.empty() ? 0 : history_.back().frame, out);
        };
        flush(1, p1_);
        flush(2, p2_);
        return out;
    }

} // namespace st6
