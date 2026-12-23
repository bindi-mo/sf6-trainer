#include "round_flow.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace
{
    constexpr size_t kHpMedianWindow = 3;

    double median_of(const std::deque<double> &samples)
    {
        if (samples.empty())
            return 1.0;
        std::vector<double> sorted(samples.begin(), samples.end());
        std::sort(sorted.begin(), sorted.end());
        return sorted[sorted.size() / 2];
    }
} // namespace

void RoundFlowController::HpSmoother::reset(double initial)
{
    samples.clear();
    double v = std::clamp(initial, 0.0, 1.0);
    samples.push_back(v);
    samples.push_back(v);
    samples.push_back(v);
}

double RoundFlowController::HpSmoother::push(double raw)
{
    if (samples.size() < kHpMedianWindow)
        reset(std::clamp(raw, 0.0, 1.0));
    samples.push_back(std::clamp(raw, 0.0, 1.0));
    while (samples.size() > kHpMedianWindow)
        samples.pop_front();
    return median_of(samples);
}

double RoundFlowController::HpSmoother::value() const
{
    return median_of(samples);
}

RoundFlowController::RoundFlowController(const RoundFlowConfig &config)
    : config_(config)
{
    reset(0);
}

void RoundFlowController::reset(int first_round_start_frame)
{
    state_ = State::WaitFight;
    round_index_ = 0;
    round_start_frame_ = first_round_start_frame;
    round_fight_frame_ = first_round_start_frame;
    last_round_end_frame_ = -1000000;
    post_round_start_frame_ = -1000000;
    hp_smoother_p1_.reset(1.0);
    hp_smoother_p2_.reset(1.0);
    hp_p1_value_ = 1.0;
    hp_p2_value_ = 1.0;
    p1_zero_frame_ = -1;
    p2_zero_frame_ = -1;
    round_end_pending_ = false;
    pending_round_result_ = RoundResult{};
    pending_fallback_winner_ = 0;
    p1_wins_ = 0;
    p2_wins_ = 0;
    pending_.clear();

    std::memset(&match_result_, 0, sizeof(match_result_));
    match_result_.match_format = 3;
    reset_streaks();
}

void RoundFlowController::start_first_round(int round_start_frame)
{
    reset(round_start_frame);
    round_index_ = 1;
    round_start_frame_ = round_start_frame;
    round_fight_frame_ = std::max(0, round_start_frame - config_.fight_intro_frames);
    last_round_end_frame_ = round_start_frame;
    state_ = State::RoundActive;
    reset_streaks();
}

void RoundFlowController::reset_streaks()
{
    fight_streak_ = 0;
    ko_streak_ = 0;
    time_over_streak_ = 0;
    round_logo_streak_ = 0;
    wins_streak_ = 0;
}

bool RoundFlowController::logo_confirmed(int streak) const
{
    if (config_.logo_confirm_frames <= 1)
        return streak >= 1;
    return streak >= config_.logo_confirm_frames;
}

bool RoundFlowController::wants_frame_analysis(int frame) const
{
    return state_ == State::RoundActive && frame >= round_start_frame_;
}

bool RoundFlowController::post_round_match_decided() const
{
    return p1_wins_ >= config_.wins_needed ||
           p2_wins_ >= config_.wins_needed ||
           round_index_ >= config_.max_rounds;
}

bool RoundFlowController::wants_round_logo_search(int frame) const
{
    if (state_ != State::PostRound)
        return false;
    if (post_round_match_decided())
        return false;
    int since_end = frame - post_round_start_frame_;
    if (since_end < config_.ko_to_round_logo_delay_frames)
        return false;
    if (round_end_pending_)
        return true;
    return since_end < config_.round_logo_timeout_frames;
}

bool RoundFlowController::wants_wins_search(int frame) const
{
    if (state_ != State::PostRound)
        return false;
    int since_end = frame - post_round_start_frame_;
    // Search the wins logo from the measured fixed offset after KO/TIME OVER.
    // This also covers matches that end without reaching wins_needed.
    return since_end >= config_.ko_to_wins_delay_frames;
}

RoundFlowEvent RoundFlowController::pop_event()
{
    if (pending_.empty())
        return RoundFlowEvent{};
    RoundFlowEvent ev = pending_.front();
    pending_.pop_front();
    return ev;
}

RoundFlowEvent RoundFlowController::start_next_round(int frame, bool skip_intro)
{
    round_index_++;
    round_fight_frame_ = frame;
    round_start_frame_ = skip_intro ? frame : frame + std::max(0, config_.fight_intro_frames);
    hp_smoother_p1_.reset(1.0);
    hp_smoother_p2_.reset(1.0);
    hp_p1_value_ = 1.0;
    hp_p2_value_ = 1.0;
    p1_zero_frame_ = -1;
    p2_zero_frame_ = -1;
    round_end_pending_ = false;
    state_ = State::RoundActive;
    reset_streaks();

    RoundFlowEvent ev;
    ev.type = RoundFlowEventType::RoundStarted;
    ev.round_index = round_index_;
    ev.round_start_frame = round_start_frame_;
    return ev;
}

RoundResult RoundFlowController::build_round_result(int end_frame,
                                                     double hp_p1, double hp_p2,
                                                     double drive_p1, double drive_p2,
                                                     int sa_p1, int sa_p2,
                                                     int remaining_time_sec,
                                                     int end_reason,
                                                     int winner_override)
{
    RoundResult r{};
    r.round_index = round_index_;
    r.final_hp_p1 = hp_p1;
    r.final_hp_p2 = hp_p2;
    r.final_drive_p1 = drive_p1;
    r.final_drive_p2 = drive_p2;
    r.final_sa_p1 = sa_p1;
    r.final_sa_p2 = sa_p2;
    r.end_reason = end_reason;
    r.remaining_time_sec = remaining_time_sec;
    r.round_start_frame = round_start_frame_;
    r.round_end_frame = end_frame;
    r.round_duration_frames = std::max(0, end_frame - round_start_frame_);
    if (winner_override == 1 || winner_override == 2)
        r.winner = winner_override;
    else if (hp_p1 > hp_p2)
        r.winner = 1;
    else if (hp_p2 > hp_p1)
        r.winner = 2;
    else
        r.winner = 0;
    return r;
}

RoundFlowEvent RoundFlowController::record_round(RoundResult r)
{
    // On a KO the defeated player's HP is exactly zero. The gauge is often
    // hidden before it shows 0, so normalize the loser's final HP here.
    if (r.end_reason == 0)
    {
        if (r.winner == 1)
            r.final_hp_p2 = 0.0;
        else if (r.winner == 2)
            r.final_hp_p1 = 0.0;
    }

    last_round_end_frame_ = r.round_end_frame;

    if (r.round_index >= 1 && r.round_index <= config_.max_rounds && r.round_index <= 5)
    {
        match_result_.rounds[r.round_index - 1] = r;
    }

    if (r.winner == 1)
        p1_wins_++;
    else if (r.winner == 2)
        p2_wins_++;

    match_result_.total_rounds = round_index_;
    match_result_.p1_wins = p1_wins_;
    match_result_.p2_wins = p2_wins_;

    RoundFlowEvent ev;
    ev.type = RoundFlowEventType::RoundEnded;
    ev.round_index = r.round_index;
    ev.round_start_frame = r.round_start_frame;
    ev.round = r;
    return ev;
}

RoundFlowEvent RoundFlowController::finish_round(int end_frame,
                                                 double hp_p1, double hp_p2,
                                                 double drive_p1, double drive_p2,
                                                 int sa_p1, int sa_p2,
                                                 int remaining_time_sec,
                                                 int end_reason,
                                                 int winner_override)
{
    RoundResult r = build_round_result(end_frame, hp_p1, hp_p2,
                                       drive_p1, drive_p2, sa_p1, sa_p2,
                                       remaining_time_sec, end_reason, winner_override);
    return record_round(r);
}

RoundFlowEvent RoundFlowController::resolve_pending_round(int winner_override)
{
    if (!round_end_pending_)
        return RoundFlowEvent{};
    RoundResult r = pending_round_result_;
    int winner = winner_override;
    if (winner != 1 && winner != 2)
        winner = pending_fallback_winner_;
    r.winner = winner;
    round_end_pending_ = false;
    return record_round(r);
}

RoundFlowEvent RoundFlowController::begin_next_round(int frame, bool skip_intro, const RoundSignals &s)
{
    if (!round_end_pending_)
        return start_next_round(frame, skip_intro);

    int winner = 0;
    if (s.p1_round_wins >= 0 && s.p2_round_wins >= 0)
    {
        bool p1_gained = s.p1_round_wins > p1_wins_;
        bool p2_gained = s.p2_round_wins > p2_wins_;
        if (p1_gained && !p2_gained)
            winner = 1;
        else if (p2_gained && !p1_gained)
            winner = 2;
    }

    RoundFlowEvent ended = resolve_pending_round(winner);
    RoundFlowEvent started = start_next_round(frame, skip_intro);
    pending_.push_back(started);
    return ended;
}

RoundFlowEvent RoundFlowController::build_match_end_event()
{
    RoundFlowEvent ev;
    // An in-progress round has no RoundResult yet, so it must not be counted in
    // the completed-round total (keeps total_rounds in sync with RoundEnded).
    int completed_rounds = round_index_;
    if (state_ == State::RoundActive && completed_rounds > 0)
        completed_rounds--;

    match_result_.match_format = 3;
    match_result_.total_rounds = completed_rounds;
    match_result_.p1_wins = p1_wins_;
    match_result_.p2_wins = p2_wins_;
    if (p1_wins_ > p2_wins_)
        match_result_.match_winner = 1;
    else if (p2_wins_ > p1_wins_)
        match_result_.match_winner = 2;
    else
        match_result_.match_winner = 0;

    state_ = State::MatchEnded;
    round_end_pending_ = false;
    pending_.clear();
    reset_streaks();

    ev.type = RoundFlowEventType::MatchEnded;
    ev.round_index = round_index_;
    ev.match = match_result_;
    return ev;
}

RoundFlowEvent RoundFlowController::finalize_match(int /*frame*/)
{
    if (state_ == State::MatchEnded)
        return RoundFlowEvent{};

    if (round_end_pending_)
    {
        // Emit the deferred RoundEnded first, then queue MatchEnded so the
        // scanner delivers them in order.
        RoundFlowEvent ended = resolve_pending_round(0);
        RoundFlowEvent match_ev = build_match_end_event();
        pending_.push_back(match_ev);
        return ended;
    }

    return build_match_end_event();
}

RoundFlowEvent RoundFlowController::update(int frame, const RoundSignals &s)
{
    if (!pending_.empty())
    {
        RoundFlowEvent ev = pending_.front();
        pending_.pop_front();
        return ev;
    }

    RoundFlowEvent none;
    if (state_ == State::MatchEnded)
        return none;

    auto update_streak = [&](int &streak, bool detected)
    {
        if (s.black_frame)
        {
            streak = 0;
            return;
        }
        streak = detected ? streak + 1 : 0;
    };

    switch (state_)
    {
    case State::WaitFight:
    {
        // A round/final_round logo has already been seen; wait for FIGHT.
        update_streak(fight_streak_, s.fight_logo);
        if (logo_confirmed(fight_streak_))
        {
            return begin_next_round(frame, false, s);
        }
        break;
    }

    case State::RoundActive:
    {
        bool analyzed = s.analyzed && !s.black_frame;

        // Readings on round-end logo frames are ignored: the HUD can already
        // be fading or glitched by the KO effect, which makes the gauges read
        // false values and would corrupt the winner decision.
        bool round_end_logo = analyzed && (s.ko_logo || s.time_over_logo);

        // Update robust (median-filtered) battle HP readings. HP only
        // decreases during a round; transient downward spikes (e.g. poison
        // overlay on the gauge) and KO-overlay flashes are filtered out.
        if (analyzed && !round_end_logo)
        {
            hp_p1_value_ = hp_smoother_p1_.push(s.hp_p1);
            hp_p2_value_ = hp_smoother_p2_.push(s.hp_p2);
            constexpr double kHpZeroThreshold = 0.001;
            constexpr double kHpZeroRecoverThreshold = 0.05;
            // A real KO never recovers HP. If the filtered HP comes back up
            // after a transient zero (effect/occlusion glitch), discard it.
            if (p1_zero_frame_ >= 0 && hp_p1_value_ > kHpZeroRecoverThreshold)
                p1_zero_frame_ = -1;
            if (p2_zero_frame_ >= 0 && hp_p2_value_ > kHpZeroRecoverThreshold)
                p2_zero_frame_ = -1;
            if (p1_zero_frame_ < 0 && hp_p1_value_ <= kHpZeroThreshold)
                p1_zero_frame_ = frame;
            if (p2_zero_frame_ < 0 && hp_p2_value_ <= kHpZeroThreshold)
                p2_zero_frame_ = frame;
        }

        if (analyzed)
        {
            update_streak(ko_streak_, s.ko_logo);
            update_streak(time_over_streak_, s.time_over_logo);
        }
        else
        {
            ko_streak_ = 0;
            time_over_streak_ = 0;
        }

        // The scanner only searches KO / TIME OVER when HP <= 0.3 or elapsed
        // time >= 95s, so no separate minimum-frame gate is needed here.
        if (logo_confirmed(ko_streak_) || logo_confirmed(time_over_streak_))
        {
            int reason = logo_confirmed(ko_streak_) ? 0 : 1;
            last_round_end_frame_ = frame;

            // Use the median-filtered battle HP readings, not the glitched
            // values on the KO/TIME OVER logo frame.
            if (reason == 0)
            {
                // Winner hint from remaining HP gauge visibility: after a KO
                // the loser's gauge disappears while the winner's remains.
                const bool p1_vis = s.hp_gauge_p1_visible;
                const bool p2_vis = s.hp_gauge_p2_visible;
                int winner_override = 0;
                if (p1_vis && !p2_vis)
                    winner_override = 1;
                else if (p2_vis && !p1_vis)
                    winner_override = 2;
                if (winner_override == 0 && (p1_zero_frame_ >= 0 || p2_zero_frame_ >= 0))
                {
                    // On KO, the player whose HP reached 0 first is the loser.
                    if (p1_zero_frame_ >= 0 && p2_zero_frame_ >= 0)
                    {
                        if (p1_zero_frame_ < p2_zero_frame_)
                            winner_override = 2;
                        else if (p2_zero_frame_ < p1_zero_frame_)
                            winner_override = 1;
                    }
                    else if (p1_zero_frame_ >= 0)
                    {
                        winner_override = 2;
                    }
                    else
                    {
                        winner_override = 1;
                    }
                }
                const bool defer_winner = (winner_override == 0 && !p1_vis && !p2_vis);

                RoundResult r = build_round_result(frame,
                                                   hp_p1_value_, hp_p2_value_,
                                                   s.drive_p1, s.drive_p2,
                                                   s.sa_p1, s.sa_p2,
                                                   s.remaining_time_sec,
                                                   reason, winner_override);
                state_ = State::PostRound;
                post_round_start_frame_ = frame;
                reset_streaks();
                if (defer_winner)
                {
                    // Both gauges hidden (KO cinematic): keep the RoundEnded
                    // event until the next round's win pips resolve the winner.
                    pending_round_result_ = r;
                    pending_fallback_winner_ = r.winner;
                    round_end_pending_ = true;
                    return none;
                }
                return record_round(r);
            }

            RoundFlowEvent ended = finish_round(frame,
                                                hp_p1_value_, hp_p2_value_,
                                                s.drive_p1, s.drive_p2,
                                                s.sa_p1, s.sa_p2,
                                                s.remaining_time_sec,
                                                reason);
            state_ = State::PostRound;
            post_round_start_frame_ = frame;
            reset_streaks();
            return ended;
        }

        // FIGHT is not searched during RoundActive.
        break;
    }

    case State::PostRound:
    {
        int since_end = frame - post_round_start_frame_;
        bool search_wins = wants_wins_search(frame);
        bool search_round = wants_round_logo_search(frame);

        if (search_wins)
            update_streak(wins_streak_, s.wins_logo);
        else
            wins_streak_ = 0;

        if (search_round)
            update_streak(round_logo_streak_, s.round_logo || s.final_round_logo);
        else
            round_logo_streak_ = 0;

        if (search_wins && logo_confirmed(wins_streak_))
        {
            return finalize_match(frame);
        }
        if (search_round && logo_confirmed(round_logo_streak_))
        {
            state_ = State::WaitFight;
            reset_streaks();
            return none;
        }

        if (search_wins)
        {
            const int fallback_start = post_round_match_decided()
                                           ? config_.ko_to_wins_delay_frames
                                           : config_.round_logo_timeout_frames;
            if (since_end >= fallback_start + config_.match_end_fallback_frames)
                return finalize_match(frame);
        }
        break;
    }

    case State::MatchEnded:
        break;
    }

    return none;
}
