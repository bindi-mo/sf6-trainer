#include "scanner_api.h"
#include <iostream>
#include <string>

/**
 * test_match_flow.cpp - End-to-end round/match flow test.
 *
 * Verifies callback invariants over a real video:
 *   - round_index increments 1, 2, 3, ... without gaps
 *   - calibration pointer is never null on round start
 *   - every started round ends exactly once before the match ends
 *   - match end callback fires exactly once
 *   - MatchResult scores agree with the RoundResult callbacks
 *
 * Usage:
 *   test_match_flow <template_pack_path> <video_path> [min_rounds]
 */

static int g_round_starts = 0;
static int g_round_ends = 0;
static int g_match_ends = 0;
static int g_last_start_round = 0;
static int g_last_end_round = 0;
static int g_null_calib_count = 0;
static int g_match_result_mismatch = 0;
static MatchResult g_match_result = {};
static RoundResult g_rounds[5] = {};

static void on_frame_cb(const FrameTelemetryNew *tel, const InputFrameNew *inp, const MoveEventNew *mov, void *ctx) {}

static void on_round_start_cb(int round_index, const CalibrationResult *calib, void *ctx)
{
    if (!calib)
    {
        g_null_calib_count++;
        std::cerr << "[Test Match] ERROR: null calibration for round " << round_index << std::endl;
    }
    if (round_index != g_last_start_round + 1)
    {
        std::cerr << "[Test Match] ERROR: non-sequential round start " << round_index
                  << " after " << g_last_start_round << std::endl;
    }
    g_last_start_round = round_index;
    g_round_starts++;
    std::cout << "[Test Match] Round " << round_index << " start";
    if (calib)
    {
        std::cout << " @ " << calib->round_start_frame << "F"
                  << " (" << calib->detected_char_p1 << " vs " << calib->detected_char_p2 << ")";
    }
    std::cout << std::endl;
}

static void on_round_end_cb(int round_index, const RoundResult *result, void *ctx)
{
    if (!result)
    {
        std::cerr << "[Test Match] ERROR: null round result for round " << round_index << std::endl;
        return;
    }
    if (round_index != g_last_end_round + 1)
    {
        std::cerr << "[Test Match] ERROR: non-sequential round end " << round_index
                  << " after " << g_last_end_round << std::endl;
    }
    g_last_end_round = round_index;
    g_round_ends++;
    if (round_index >= 1 && round_index <= 5)
        g_rounds[round_index - 1] = *result;
    std::cout << "[Test Match] Round " << round_index << " end: winner=P" << result->winner
              << " reason=" << result->end_reason
              << " HP=(" << result->final_hp_p1 << "," << result->final_hp_p2 << ")"
              << " time=" << result->remaining_time_sec << "s"
              << " duration=" << result->round_duration_frames << "F" << std::endl;
}

static void on_match_end_cb(const MatchResult *result, void *ctx)
{
    if (!result)
    {
        std::cerr << "[Test Match] ERROR: null match result" << std::endl;
        return;
    }
    g_match_result = *result;
    g_match_ends++;
    std::cout << "[Test Match] Match end: rounds=" << result->total_rounds
              << " score=" << result->p1_wins << "-" << result->p2_wins
              << " winner=P" << result->match_winner << std::endl;
}

static void on_error_cb(const char *msg, void *ctx)
{
    std::cerr << "[Test Match] Error: " << msg << std::endl;
}

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        std::cerr << "Usage: test_match_flow <template_pack_path> <video_path> [min_rounds]" << std::endl;
        return 1;
    }

    const char *template_pack_path = argv[1];
    const char *video_path = argv[2];
    int min_rounds = argc > 3 ? std::stoi(argv[3]) : 1;

    ScanConfig config = {};
    config.template_pack_path = template_pack_path;
    config.on_calib_failure = CALIB_ASK;
    config.frame_stride = 1;
    config.hud_redetect_interval = 60;
    config.max_frames = 0;
    config.debug_save_roi = 0;

    ScannerHandle handle = scanner_open(video_path, &config);
    if (!handle)
    {
        std::cerr << "[Test Match] Failed to open scanner: " << scanner_get_last_error() << std::endl;
        return 1;
    }

    ScanHandlers handlers = {};
    handlers.on_frame = on_frame_cb;
    handlers.on_round_start = on_round_start_cb;
    handlers.on_round_end = on_round_end_cb;
    handlers.on_match_end = on_match_end_cb;
    handlers.on_error = on_error_cb;

    int ret = scanner_scan(handle, &handlers);
    scanner_close(handle);

    if (ret != 0)
    {
        std::cerr << "[Test Match] scanner_scan failed: " << scanner_get_last_error() << std::endl;
        return 1;
    }

    bool ok = true;
    if (g_null_calib_count != 0)
    {
        std::cerr << "[Test Match] FAIL: null calibration callback count=" << g_null_calib_count << std::endl;
        ok = false;
    }
    if (g_round_starts < min_rounds)
    {
        std::cerr << "[Test Match] FAIL: round starts=" << g_round_starts
                  << " < expected minimum " << min_rounds << std::endl;
        ok = false;
    }
    if (g_round_ends != g_round_starts)
    {
        std::cerr << "[Test Match] FAIL: round ends=" << g_round_ends
                  << " != round starts=" << g_round_starts << std::endl;
        ok = false;
    }
    if (g_match_ends != 1)
    {
        std::cerr << "[Test Match] FAIL: match end callback count=" << g_match_ends << std::endl;
        ok = false;
    }
    if (g_match_result.total_rounds != g_round_starts)
    {
        std::cerr << "[Test Match] FAIL: total_rounds=" << g_match_result.total_rounds
                  << " != round starts=" << g_round_starts << std::endl;
        ok = false;
    }

    int p1_wins = 0;
    int p2_wins = 0;
    for (int i = 0; i < g_round_ends && i < 5; ++i)
    {
        if (g_rounds[i].winner == 1)
            p1_wins++;
        else if (g_rounds[i].winner == 2)
            p2_wins++;
        if (g_rounds[i].round_index != i + 1)
        {
            std::cerr << "[Test Match] FAIL: round result index mismatch at " << i << std::endl;
            ok = false;
        }
        if (g_rounds[i].round_duration_frames <= 0)
        {
            std::cerr << "[Test Match] FAIL: non-positive duration for round " << i + 1 << std::endl;
            ok = false;
        }
        if (g_match_result.rounds[i].winner != g_rounds[i].winner ||
            g_match_result.rounds[i].round_end_frame != g_rounds[i].round_end_frame)
        {
            std::cerr << "[Test Match] FAIL: MatchResult.rounds[" << i << "] mismatch" << std::endl;
            ok = false;
        }
    }
    int expected_winner = p1_wins > p2_wins ? 1 : (p2_wins > p1_wins ? 2 : 0);
    if (g_match_result.p1_wins != p1_wins || g_match_result.p2_wins != p2_wins ||
        g_match_result.match_winner != expected_winner)
    {
        std::cerr << "[Test Match] FAIL: match score/winner mismatch (result "
                  << g_match_result.p1_wins << "-" << g_match_result.p2_wins
                  << " winner=P" << g_match_result.match_winner
                  << ", callbacks " << p1_wins << "-" << p2_wins
                  << " winner=P" << expected_winner << ")" << std::endl;
        ok = false;
    }

    if (!ok)
        return 1;

    std::cout << "[Test Match] Done - PASS (rounds=" << g_round_starts
              << ", round_ends=" << g_round_ends
              << ", score=" << g_match_result.p1_wins << "-" << g_match_result.p2_wins << ")" << std::endl;
    return 0;
}
