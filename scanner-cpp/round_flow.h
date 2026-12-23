#ifndef ROUND_FLOW_H
#define ROUND_FLOW_H

#include "scanner_api.h"
#include <deque>

/// Per-frame signals fed into RoundFlowController.
/// The scanner fills only the signals relevant to the current state.
struct RoundSignals
{
    bool black_frame = false;

    bool fight_logo = false;
    bool round_logo = false;        // round.png
    bool final_round_logo = false;  // final_round.png
    bool wins_logo = false;
    bool ko_logo = false;
    bool time_over_logo = false;

    /// True when the battle frame was analysed successfully.
    /// HP/Drive/SA values are only meaningful when this is true.
    bool analyzed = false;
    double hp_p1 = 1.0;
    double hp_p2 = 1.0;
    double drive_p1 = 6.0;
    double drive_p2 = 6.0;
    int sa_p1 = 0;
    int sa_p2 = 0;
    int remaining_time_sec = 99;

    /// Per-player HP gauge frame visibility on this frame. After a KO, the
    /// loser's gauge disappears / empties while the winner's remaining HP
    /// gauge stays visible; used as the primary winner hint.
    bool hp_gauge_p1_visible = false;
    bool hp_gauge_p2_visible = false;

    /// Round-win pips read from the top HUD on next-round FIGHT frames.
    /// Negative means unknown / not read.
    int p1_round_wins = -1;
    int p2_round_wins = -1;
};

enum class RoundFlowEventType
{
    None,
    RoundStarted,
    RoundEnded,
    MatchEnded
};

struct RoundFlowEvent
{
    RoundFlowEventType type = RoundFlowEventType::None;
    int round_index = 0;
    int round_start_frame = 0;
    RoundResult round{};
    MatchResult match{};
};

struct RoundFlowConfig
{
    int ko_to_round_logo_delay_frames = 450; // fixed delay after round end before next round logo search (measured: ~500)
    int ko_to_wins_delay_frames = 150;       // fixed delay after round end before wins logo search (measured: 160-207)
    int round_logo_timeout_frames = 600;     // no next round logo by this frame => match ended (no more round search)
    int fight_intro_frames = 84;           // fight logo -> actual round start
    int logo_confirm_frames = 2;           // consecutive checks required for a logo
    int max_rounds = 5;
    int wins_needed = 2;                   // BO3
    int match_end_fallback_frames = 600;   // fallback match end if wins logo is missed
};

/// Pure state machine for match progression:
///   WaitFight -> RoundActive -> PostRound -> (WaitFight | MatchEnded)
///   WaitFight is only entered after a round/final_round logo has been seen.
class RoundFlowController
{
public:
    enum class State
    {
        WaitFight,
        RoundActive,
        PostRound,
        MatchEnded
    };

    explicit RoundFlowController(const RoundFlowConfig &config = RoundFlowConfig());

    void reset(int first_round_start_frame);
    void start_first_round(int round_start_frame);

    /// Feed the signals for a frame. May queue additional events
    /// (e.g. HP-reset fallback produces RoundEnded followed by RoundStarted).
    RoundFlowEvent update(int frame, const RoundSignals &signals);

    bool has_pending_event() const { return !pending_.empty(); }
    RoundFlowEvent pop_event();

    /// Finalize the match when the video ends without a wins logo.
    RoundFlowEvent finalize_match(int frame);

    State state() const { return state_; }
    int round_index() const { return round_index_; }
    int round_start_frame() const { return round_start_frame_; }
    int round_fight_frame() const { return round_fight_frame_; }
    bool wants_frame_analysis(int frame) const;
    bool wants_round_logo_search(int frame) const;
    bool wants_wins_search(int frame) const;
    bool match_ended() const { return state_ == State::MatchEnded; }
    const MatchResult &match_result() const { return match_result_; }

private:
    /// Rolling median (window 3) used to reject transient HP gauge glitches
    /// (poison overlays, KO overlay flashes, single-frame misreads).
    struct HpSmoother
    {
        std::deque<double> samples;
        void reset(double initial = 1.0);
        double push(double raw);
        double value() const;
    };

    bool logo_confirmed(int streak) const;
    void reset_streaks();
    bool post_round_match_decided() const;
    RoundResult build_round_result(int end_frame,
                                   double hp_p1, double hp_p2,
                                   double drive_p1, double drive_p2,
                                   int sa_p1, int sa_p2,
                                   int remaining_time_sec,
                                   int end_reason,
                                   int winner_override);
    RoundFlowEvent record_round(RoundResult r);
    RoundFlowEvent start_next_round(int frame, bool skip_intro);
    RoundFlowEvent finish_round(int end_frame,
                                double hp_p1, double hp_p2,
                                double drive_p1, double drive_p2,
                                int sa_p1, int sa_p2,
                                int remaining_time_sec,
                                int end_reason,
                                int winner_override = 0);
    RoundFlowEvent resolve_pending_round(int winner_override);
    RoundFlowEvent begin_next_round(int frame, bool skip_intro, const RoundSignals &s);
    RoundFlowEvent build_match_end_event();

    RoundFlowConfig config_;
    State state_ = State::WaitFight;
    int round_index_ = 0;
    int round_start_frame_ = 0;
    int round_fight_frame_ = 0;
    int last_round_end_frame_ = -1000000;
    int post_round_start_frame_ = -1000000;

    HpSmoother hp_smoother_p1_;
    HpSmoother hp_smoother_p2_;
    double hp_p1_value_ = 1.0;
    double hp_p2_value_ = 1.0;
    // First frame where the filtered HP reached 0. On KO the player whose
    // HP reached 0 first is the loser.
    int p1_zero_frame_ = -1;
    int p2_zero_frame_ = -1;
    // Deferred round end: when the KO happens during a cinematic where both
    // HP gauges are hidden, the winner cannot be decided immediately. The
    // RoundEnded event is emitted once the next round's win pips are read (or
    // at match end using the HP-based fallback).
    bool round_end_pending_ = false;
    RoundResult pending_round_result_{};
    int pending_fallback_winner_ = 0;
    int p1_wins_ = 0;
    int p2_wins_ = 0;

    int fight_streak_ = 0;
    int ko_streak_ = 0;
    int time_over_streak_ = 0;
    int round_logo_streak_ = 0;
    int wins_streak_ = 0;

    MatchResult match_result_{};
    std::deque<RoundFlowEvent> pending_;
};

#endif // ROUND_FLOW_H
