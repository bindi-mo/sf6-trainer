#include "round_flow.h"
#include <cmath>
#include <iostream>
#include <string>

/**
 * test_round_flow.cpp - Pure unit tests for RoundFlowController.
 *
 * No video or OpenCV dependency. Signals are synthesized to verify:
 *   - Round 1 -> Round 2 progression
 *   - KO / TIME OVER round end results
 *   - wins logo match end and accumulated MatchResult
 *   - round / final_round logo required before the next FIGHT logo
 *   - FIGHT alone in PostRound does not start the next round
 *   - KO winner from the first filtered HP reaching 0
 *   - HP glitch immunity (poison overlay dips do not flip winners or reset rounds)
 *   - winner hint from remaining HP gauge visibility after KO
 *   - deferred KO winner resolved by next round's win pips / match end fallback
 *   - logo debounce (single-frame false positives are ignored)
 */

static int g_failures = 0;

static void check(bool condition, const std::string &message)
{
    if (!condition)
    {
        std::cerr << "[FAIL] " << message << std::endl;
        g_failures++;
    }
}

static RoundFlowConfig test_config()
{
    RoundFlowConfig cfg;
    cfg.ko_to_round_logo_delay_frames = 0;
    cfg.ko_to_wins_delay_frames = 0;
    cfg.round_logo_timeout_frames = 1000;
    cfg.fight_intro_frames = 10;
    cfg.logo_confirm_frames = 2;
    cfg.wins_needed = 2;
    cfg.match_end_fallback_frames = 50;
    return cfg;
}

static RoundSignals analyzed_signals(double hp1, double hp2, int remaining = 90)
{
    RoundSignals s;
    s.analyzed = true;
    s.hp_p1 = hp1;
    s.hp_p2 = hp2;
    s.drive_p1 = 4.0;
    s.drive_p2 = 3.5;
    s.sa_p1 = 1;
    s.sa_p2 = 2;
    s.remaining_time_sec = remaining;
    // By default both HP gauges are visible during normal battle frames,
    // which makes KO results resolve immediately from the filtered HP values.
    s.hp_gauge_p1_visible = true;
    s.hp_gauge_p2_visible = true;
    return s;
}

static void test_two_round_match()
{
    RoundFlowConfig cfg = test_config();
    RoundFlowController flow(cfg);
    flow.start_first_round(100);

    check(flow.state() == RoundFlowController::State::RoundActive, "round 1 starts active");
    check(flow.round_index() == 1, "round index starts at 1");
    check(!flow.wants_frame_analysis(99), "analysis disabled before round start");
    check(flow.wants_frame_analysis(100), "analysis enabled at round start");

    // Round 1: P1 wins by KO.
    RoundFlowEvent ev;
    for (int f = 100; f < 197; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.8, 0.8));
        check(ev.type == RoundFlowEventType::None, "no round end during active round");
    }
    // Last clean battle frames before the KO logo appears.
    for (int f = 197; f < 200; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.7, 0.0, 50));
        check(ev.type == RoundFlowEventType::None, "no round end before KO logo");
    }

    RoundSignals ko = analyzed_signals(0.7, 0.0, 50);
    ko.ko_logo = true;
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "single KO frame is debounced");
    ev = flow.update(201, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "second KO frame ends round 1");
    check(ev.round.round_index == 1, "round 1 result index");
    check(ev.round.winner == 1, "round 1 winner is P1");
    check(ev.round.end_reason == 0, "round 1 end reason is KO");
    check(std::fabs(ev.round.final_hp_p1 - 0.7) < 1e-9, "round 1 final HP p1");
    check(std::fabs(ev.round.final_hp_p2 - 0.0) < 1e-9, "round 1 final HP p2");
    check(ev.round.round_start_frame == 100, "round 1 start frame recorded");
    check(flow.state() == RoundFlowController::State::PostRound, "post round state after KO");
    check(!flow.wants_frame_analysis(202), "analysis disabled in post round");

    // Round 2 logo, then FIGHT logo.
    RoundSignals round_logo;
    round_logo.round_logo = true;
    for (int f = 202; f < 211; ++f)
    {
        ev = flow.update(f, RoundSignals{});
        check(ev.type == RoundFlowEventType::None, "waiting during post-round gap");
    }
    ev = flow.update(211, round_logo);
    check(ev.type == RoundFlowEventType::None, "single round logo frame is debounced");
    ev = flow.update(212, round_logo);
    check(flow.state() == RoundFlowController::State::WaitFight, "round logo moves to wait-fight");

    RoundSignals fight;
    fight.fight_logo = true;
    for (int f = 213; f < 221; ++f)
    {
        ev = flow.update(f, RoundSignals{});
        check(ev.type == RoundFlowEventType::None, "waiting for fight gate");
    }
    ev = flow.update(221, fight);
    check(ev.type == RoundFlowEventType::None, "single fight frame is debounced");
    ev = flow.update(222, fight);
    check(ev.type == RoundFlowEventType::RoundStarted, "second fight frame starts round 2");
    check(ev.round_index == 2, "round 2 callback index");
    check(ev.round_start_frame == 232, "round 2 start applies intro offset");
    check(flow.round_index() == 2, "controller round index is 2");
    check(flow.wants_frame_analysis(232), "round 2 analysis starts at offset");

    // Round 2: P1 wins by TIME OVER.
    for (int f = 232; f < 329; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.7, 0.7));
    }
    for (int f = 329; f < 332; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.6, 0.4, 30));
    }
    RoundSignals time_over = analyzed_signals(0.6, 0.4, 30);
    time_over.time_over_logo = true;
    ev = flow.update(332, time_over);
    check(ev.type == RoundFlowEventType::None, "single TIME OVER frame is debounced");
    ev = flow.update(333, time_over);
    check(ev.type == RoundFlowEventType::RoundEnded, "TIME OVER ends round 2");
    check(ev.round.round_index == 2, "round 2 result index");
    check(ev.round.winner == 1, "round 2 winner is P1");
    check(ev.round.end_reason == 1, "round 2 end reason is TIME OVER");
    check(std::fabs(ev.round.final_hp_p1 - 0.6) < 1e-9, "round 2 final HP p1");
    check(std::fabs(ev.round.final_hp_p2 - 0.4) < 1e-9, "round 2 final HP p2");
    check(ev.round.remaining_time_sec == 30, "round 2 remaining time captured");

    // wins.png ends the match.
    RoundSignals wins;
    wins.wins_logo = true;
    for (int f = 334; f < 343; ++f)
    {
        ev = flow.update(f, RoundSignals{});
        check(ev.type == RoundFlowEventType::None, "waiting for wins logo gate");
    }
    ev = flow.update(343, wins);
    check(ev.type == RoundFlowEventType::None, "single wins frame is debounced");
    ev = flow.update(344, wins);
    check(ev.type == RoundFlowEventType::MatchEnded, "second wins frame ends match");
    check(ev.match.total_rounds == 2, "match total rounds");
    check(ev.match.p1_wins == 2, "match p1 wins");
    check(ev.match.p2_wins == 0, "match p2 wins");
    check(ev.match.match_winner == 1, "match winner is P1");
    check(ev.match.match_format == 3, "match format is BO3");
    check(ev.match.rounds[0].round_index == 1, "match stores round 1 result");
    check(ev.match.rounds[1].round_index == 2, "match stores round 2 result");
    check(flow.match_ended(), "controller reports match ended");
}

static void test_round_logo_required_before_fight()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundSignals ko = analyzed_signals(0.0, 0.5, 40);
    ko.ko_logo = true;
    RoundFlowEvent ev;
    for (int f = 100; f < 200; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.6, 0.6));
    }
    flow.update(200, ko);
    ev = flow.update(201, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "round 1 ends before round-logo test");

    // Skip round.png; FIGHT logo appears directly and must not advance the flow.
    RoundSignals fight;
    fight.fight_logo = true;
    for (int f = 202; f < 221; ++f)
        flow.update(f, RoundSignals{});
    ev = flow.update(221, fight);
    check(ev.type == RoundFlowEventType::None, "fight without round logo is ignored (1)");
    ev = flow.update(222, fight);
    check(ev.type == RoundFlowEventType::None, "fight without round logo is ignored (2)");
    check(flow.state() == RoundFlowController::State::PostRound, "still waiting for round logo");

    RoundSignals round_logo;
    round_logo.round_logo = true;
    ev = flow.update(223, round_logo);
    check(ev.type == RoundFlowEventType::None, "round logo debounce");
    ev = flow.update(224, round_logo);
    check(flow.state() == RoundFlowController::State::WaitFight, "round logo moves to WaitFight");

    ev = flow.update(225, fight);
    check(ev.type == RoundFlowEventType::None, "fight logo after round logo debounce");
    ev = flow.update(226, fight);
    check(ev.type == RoundFlowEventType::RoundStarted, "fight after round logo starts next round");
    check(ev.round_index == 2, "round index is 2");
    check(ev.round_start_frame == 236, "next round applies intro offset");
}

static void test_sustained_hp_glitch_does_not_reset_round()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 150; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.8));

    // Simulate a long-lived poison/HUD glitch driving P1 HP low for >10 frames.
    for (int f = 150; f < 175; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.05, 0.8, 40));
        check(ev.type == RoundFlowEventType::None, "sustained HP glitch alone does not end round");
    }
    check(flow.state() == RoundFlowController::State::RoundActive, "still in same round during HP glitch");

    // Gauge recovers to its true value; this must not start a new round.
    for (int f = 175; f < 215; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.8, 0.8, 40));
        check(ev.type == RoundFlowEventType::None, "HP recovery does not start a new round");
    }
    check(flow.state() == RoundFlowController::State::RoundActive, "still in same round after HP recovery");
    check(flow.round_index() == 1, "round index unchanged after HP glitch");

    // A real KO afterwards still ends the round normally.
    RoundSignals ko = analyzed_signals(0.8, 0.8);
    ko.ko_logo = true;
    ev = flow.update(215, ko);
    check(ev.type == RoundFlowEventType::None, "KO after HP glitch is debounced");
    ev = flow.update(216, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "KO after HP glitch ends round");
    check(ev.round.round_index == 1, "KO after HP glitch keeps round index");
}

static void test_hp_transient_dip_ignored()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 198; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.1));

    // Single-frame downward glitch on P1's HP gauge (e.g. poison overlay).
    ev = flow.update(198, analyzed_signals(0.05, 0.1));
    check(ev.type == RoundFlowEventType::None, "HP dip does not end round");
    ev = flow.update(199, analyzed_signals(0.8, 0.1));

    RoundSignals ko = analyzed_signals(0.8, 0.1);
    ko.ko_logo = true;
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "KO debounce");
    ev = flow.update(201, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "KO ends round after transient HP dip");
    check(ev.round.winner == 1, "transient downward HP glitch does not flip winner");
    check(std::fabs(ev.round.final_hp_p1 - 0.8) < 1e-9, "transient dip keeps P1 HP");
    check(std::fabs(ev.round.final_hp_p2 - 0.0) < 1e-9, "KO loser final HP is zero");
}

static void test_ko_winner_from_remaining_gauge()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 199; ++f)
        ev = flow.update(f, analyzed_signals(0.2, 0.3));

    // HP values alone would favor P2, but only P1's gauge remains visible
    // after the KO (P2 was knocked out -> gauge gone).
    RoundSignals ko = analyzed_signals(0.2, 0.3);
    ko.ko_logo = true;
    ko.hp_gauge_p1_visible = true;
    ko.hp_gauge_p2_visible = false;
    ev = flow.update(199, ko);
    check(ev.type == RoundFlowEventType::None, "remaining-gauge KO is debounced");
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "remaining-gauge KO ends round");
    check(ev.round.winner == 1, "winner is the player whose HP gauge remains visible");
}

static void test_post_round_search_windows()
{
    RoundFlowConfig cfg = test_config();
    cfg.ko_to_wins_delay_frames = 10;
    cfg.ko_to_round_logo_delay_frames = 20;
    cfg.round_logo_timeout_frames = 30;
    RoundFlowController flow(cfg);
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 200; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.8));

    RoundSignals ko = analyzed_signals(0.8, 0.8);
    ko.ko_logo = true;
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "KO debounce before search window test");
    ev = flow.update(201, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "KO ends round on confirmation frame");

    check(!flow.wants_wins_search(205), "wins search waits for wins delay");
    check(flow.wants_wins_search(212), "wins search enabled after wins delay");
    check(!flow.wants_round_logo_search(218), "round logo search waits for round delay");
    check(flow.wants_round_logo_search(223), "round logo search enabled after round delay");
    check(!flow.wants_round_logo_search(232), "round logo search stops after timeout");
    check(flow.wants_wins_search(232), "wins search remains enabled after timeout");
}

static void test_ko_zero_glitch_recovery_is_ignored()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 150; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.8));
    // Transient false zero on P1, then the gauge recovers (impossible for real HP).
    for (int f = 150; f < 153; ++f)
        ev = flow.update(f, analyzed_signals(0.0, 0.8));
    for (int f = 153; f < 161; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.5));

    RoundSignals ko = analyzed_signals(0.8, 0.5);
    ko.ko_logo = true;
    ev = flow.update(161, ko);
    check(ev.type == RoundFlowEventType::None, "zero-glitch KO debounce");
    ev = flow.update(162, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "zero-glitch KO ends round");
    check(ev.round.winner == 1, "recovered transient zero does not decide the loser");
}

static void test_ko_first_zero_is_loser()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 150; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.8));
    // P2 reaches 0 first (frames 150-152), then P1 (frames 153+).
    for (int f = 150; f < 153; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.0));
    for (int f = 153; f < 159; ++f)
        ev = flow.update(f, analyzed_signals(0.0, 0.0));

    RoundSignals ko = analyzed_signals(0.0, 0.0);
    ko.ko_logo = true;
    ev = flow.update(159, ko);
    check(ev.type == RoundFlowEventType::None, "first-zero KO debounce");
    ev = flow.update(160, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "first-zero KO ends round");
    check(ev.round.winner == 1, "player whose HP reached 0 first is the loser");
}

static void test_deferred_ko_winner_resolved_by_next_round_pips()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 199; ++f)
        ev = flow.update(f, analyzed_signals(0.2, 0.3));

    // KO cinematic hides both gauges: RoundEnded must wait for confirmation.
    RoundSignals ko = analyzed_signals(0.2, 0.3);
    ko.ko_logo = true;
    ko.hp_gauge_p1_visible = false;
    ko.hp_gauge_p2_visible = false;
    ev = flow.update(199, ko);
    check(ev.type == RoundFlowEventType::None, "hidden-gauge KO debounce");
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "hidden-gauge KO defers RoundEnded");
    check(flow.state() == RoundFlowController::State::PostRound, "deferred KO enters PostRound");

    RoundSignals round_logo;
    round_logo.round_logo = true;
    for (int f = 201; f < 210; ++f)
        ev = flow.update(f, RoundSignals{});
    ev = flow.update(210, round_logo);
    check(ev.type == RoundFlowEventType::None, "round logo debounce after deferred KO");
    ev = flow.update(211, round_logo);
    check(flow.state() == RoundFlowController::State::WaitFight, "round logo -> WaitFight with deferred result");

    for (int f = 212; f < 220; ++f)
        ev = flow.update(f, RoundSignals{});
    RoundSignals fight;
    fight.fight_logo = true;
    fight.p1_round_wins = 1;
    fight.p2_round_wins = 0;
    ev = flow.update(220, fight);
    check(ev.type == RoundFlowEventType::None, "fight debounce with deferred result");
    ev = flow.update(221, fight);
    check(ev.type == RoundFlowEventType::RoundEnded, "fight confirmation emits deferred RoundEnded");
    check(ev.round.round_index == 1, "deferred RoundEnded keeps round index");
    check(ev.round.winner == 1, "deferred winner resolved from round-win pips");
    check(flow.has_pending_event(), "deferred resolution queues next round start");
    RoundFlowEvent started = flow.pop_event();
    check(started.type == RoundFlowEventType::RoundStarted, "deferred resolution starts next round");
    check(started.round_index == 2, "deferred resolution next round index");
    check(started.round_start_frame == 231, "deferred resolution applies intro offset");
    check(flow.round_index() == 2, "controller round index advanced after deferred resolution");
}

static void test_deferred_ko_resolved_at_match_end()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 199; ++f)
        ev = flow.update(f, analyzed_signals(0.1, 0.3));

    RoundSignals ko = analyzed_signals(0.1, 0.3);
    ko.ko_logo = true;
    ko.hp_gauge_p1_visible = false;
    ko.hp_gauge_p2_visible = false;
    ev = flow.update(199, ko);
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "final-round hidden-gauge KO is deferred");

    RoundSignals wins;
    wins.wins_logo = true;
    for (int f = 201; f < 210; ++f)
        ev = flow.update(f, RoundSignals{});
    ev = flow.update(210, wins);
    check(ev.type == RoundFlowEventType::None, "wins logo debounce with deferred result");
    ev = flow.update(211, wins);
    check(ev.type == RoundFlowEventType::RoundEnded, "match end emits deferred RoundEnded first");
    check(ev.round.winner == 2, "deferred final-round winner uses HP fallback");
    check(flow.has_pending_event(), "match end queues MatchEnded after deferred RoundEnded");
    RoundFlowEvent match_ev = flow.pop_event();
    check(match_ev.type == RoundFlowEventType::MatchEnded, "deferred match end follows RoundEnded");
    check(match_ev.match.total_rounds == 1, "deferred match total rounds");
    check(match_ev.match.p2_wins == 1, "deferred match p2 wins");
    check(match_ev.match.match_winner == 2, "deferred match winner");
    check(flow.match_ended(), "controller reports match ended");
}

static void test_black_frame_and_single_frame_rejection()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundSignals ko = analyzed_signals(0.5, 0.0, 60);
    ko.ko_logo = true;
    RoundFlowEvent ev;
    for (int f = 100; f < 200; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.7, 0.7));
    }
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "first KO frame ignored");

    RoundSignals black;
    black.black_frame = true;
    ev = flow.update(201, black);
    check(ev.type == RoundFlowEventType::None, "black frame breaks KO streak");
    ev = flow.update(202, ko);
    check(ev.type == RoundFlowEventType::None, "KO after black frame starts new streak");
    check(flow.state() == RoundFlowController::State::RoundActive, "single KO frames never end round");
}

static void test_ko_hp_glitch_does_not_flip_winner()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 200; ++f)
    {
        ev = flow.update(f, analyzed_signals(0.75, 0.03, 40));
    }

    // KO overlay makes the HP gauge falsely read high on the logo frame.
    // Also simulate the HUD fading out (both bars reading near zero).
    RoundSignals ko = analyzed_signals(0.75, 0.85, 39);
    ko.ko_logo = true;
    ev = flow.update(200, ko);
    check(ev.type == RoundFlowEventType::None, "KO glitch first frame is debounced");
    ko.hp_p1 = 0.0;
    ko.hp_p2 = 0.0;
    ev = flow.update(201, ko);
    check(ev.type == RoundFlowEventType::RoundEnded, "KO glitch still ends round");
    check(ev.round.winner == 1, "glitched HP on KO logo frames does not flip winner");
    check(std::fabs(ev.round.final_hp_p1 - 0.75) < 1e-9, "glitch keeps previous P1 HP");
    check(std::fabs(ev.round.final_hp_p2 - 0.0) < 1e-9, "KO loser final HP is zero");
}

static void test_finalize_excludes_in_progress_round()
{
    RoundFlowController flow(test_config());
    flow.start_first_round(100);

    RoundFlowEvent ev;
    for (int f = 100; f < 150; ++f)
        ev = flow.update(f, analyzed_signals(0.8, 0.8));

    // Video ends while round 1 is still active: it has no result yet.
    ev = flow.finalize_match(150);
    check(ev.type == RoundFlowEventType::MatchEnded, "finalize during active round ends match");
    check(ev.match.total_rounds == 0, "in-progress round is not counted in total_rounds");
    check(ev.match.rounds[0].round_index == 0, "in-progress round leaves no zeroed result slot");
    check(ev.match.match_winner == 0, "no winner when no round completed");
}

int main()
{
    test_two_round_match();
    test_round_logo_required_before_fight();
    test_sustained_hp_glitch_does_not_reset_round();
    test_hp_transient_dip_ignored();
    test_ko_winner_from_remaining_gauge();
    test_ko_zero_glitch_recovery_is_ignored();
    test_ko_first_zero_is_loser();
    test_post_round_search_windows();
    test_deferred_ko_winner_resolved_by_next_round_pips();
    test_deferred_ko_resolved_at_match_end();
    test_black_frame_and_single_frame_rejection();
    test_ko_hp_glitch_does_not_flip_winner();
    test_finalize_excludes_in_progress_round();

    if (g_failures > 0)
    {
        std::cerr << "[Test] " << g_failures << " assertion(s) failed" << std::endl;
        return 1;
    }
    std::cout << "[Test] All round flow tests passed" << std::endl;
    return 0;
}
