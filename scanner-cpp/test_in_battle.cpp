#include "scanner_api.h"
#include <iostream>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <chrono>

/**
 * test_in_battle.cpp - Gauge validation test for the sf6_scanner library.
 *
 * Purpose: Validates gauge values (HP, Drive, SA) during a full video scan.
 * Outputs gauge state every 60 frames (1 second @ 60fps) in a human-readable
 * format. Remaining time comes from the telemetry (tel->remaining_time_sec).
 * block_elapsed_sec is the wall-clock processing time of each 60-frame block.
 *
 * Usage (from scanner-cpp/ directory):
 *   .\build\Release\test_in_battle.exe <template_pack_path> <video_path> [max_frames]
 */

// Global state for callbacks (avoid lambda capture issues with C function pointers)
static int g_frame_count = 0;
static int g_total_frame_count = 0;
static int g_output_frame_count = 0;
static ScannerHandle g_scanner_handle = nullptr;
static int g_round_start_frame = 0;                              // Frame number when the current round starts
static std::chrono::steady_clock::time_point g_block_start_time; // Start time of the current 60-frame block

static void gauge_output(const FrameTelemetryNew *tel, double block_elapsed_sec)
{
    std::printf("[Test] %5dF %2ds: P1[HP=%.2f, SA=%d(%.2f), DG=%.2f(%d)] P2[HP=%.2f, SA=%d(%.2f), DG=%.2f(%d)] %.3fs\n",
                tel->frame_number, tel->remaining_time_sec,
                tel->hp_p1, tel->sa_p1, tel->sa_bar_p1, tel->drive_p1, tel->burnout_p1,
                tel->hp_p2, tel->sa_p2, tel->sa_bar_p2, tel->drive_p2, tel->burnout_p2,
                block_elapsed_sec);
}

static void on_frame_cb(const FrameTelemetryNew *tel, const InputFrameNew *inp, const MoveEventNew *mov, void *ctx)
{
    g_frame_count++;
    g_total_frame_count++;

    if (g_frame_count % 60 == 1)
    {
        g_block_start_time = std::chrono::steady_clock::now();
    }

    // Output every 60 frames (1 second @ 60fps) for per-frame verification.
    if (g_frame_count % 60 == 0)
    {
        auto block_end_time = std::chrono::steady_clock::now();
        double block_elapsed_sec = std::chrono::duration<double>(block_end_time - g_block_start_time).count();

        gauge_output(tel, block_elapsed_sec);

        g_output_frame_count++;
    }
}

static void on_round_start_cb(int round_index, const CalibrationResult *calib, void *ctx)
{
    g_frame_count = 0;
    if (!calib)
    {
        std::cerr << "[Test] Error: on_round_start received null calibration" << std::endl;
        return;
    }
    g_round_start_frame = calib->round_start_frame;
    std::cout << "[Test] Round " << round_index << " started: "
              << g_round_start_frame << " frame" << std::endl;
}

static void on_round_end_cb(int round_index, const RoundResult *result, void *ctx)
{
    int elapsed_frames = result->round_end_frame - g_round_start_frame;
    if (elapsed_frames < 0)
        elapsed_frames = 0;
    int remaining_time = 99 - elapsed_frames / 60;
    if (remaining_time < 0)
        remaining_time = 0;

    std::cout << "[Test] Round " << round_index << " ended at " << result->round_end_frame << "F"
              << " (" << remaining_time << "s remaining, elapsed=" << static_cast<double>(elapsed_frames) / 60.0 << "s)"
              << ": winner=P" << result->winner
              << " reason=" << result->end_reason
              << " HP=(" << result->final_hp_p1 << "," << result->final_hp_p2 << ")"
              << " duration=" << result->round_duration_frames << "F" << std::endl;
}

static void on_match_end_cb(const MatchResult *result, void *ctx)
{
    std::cout << "[Test] Match ended: rounds=" << result->total_rounds
              << " score=" << result->p1_wins << "-" << result->p2_wins
              << " winner=P" << result->match_winner << std::endl;
}

static void on_error_cb(const char *msg, void *ctx)
{
    std::cerr << "[Test] Error: " << msg << std::endl;
}

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        std::cerr << "Usage: test_in_battle <template_pack_path> <video_path>" << std::endl;
        return 1;
    }

    const char *template_pack_path = argv[1];
    const char *video_path = argv[2];
    const int max_frames = argc > 3 ? std::atoi(argv[3]) : 0;

    if (!template_pack_path || template_pack_path[0] == '\0')
    {
        std::cerr << "Error: template_pack_path must not be empty" << std::endl;
        return 1;
    }

    if (!video_path || video_path[0] == '\0')
    {
        std::cerr << "Error: video_path must not be empty" << std::endl;
        return 1;
    }
    if (max_frames < 0)
    {
        std::cerr << "Error: max_frames must not be negative" << std::endl;
        return 1;
    }

    std::cout << "[Test] Template pack path: " << template_pack_path << std::endl;
    std::cout << "[Test] Creating scanner for: " << video_path << std::endl;

    ScanConfig config = {};
    config.template_pack_path = template_pack_path;
    config.on_calib_failure = CALIB_ASK;
    config.frame_stride = 1;
    config.hud_redetect_interval = 60;
    config.max_frames = max_frames; // 0 = full video; otherwise stop at this absolute frame
    config.debug_save_roi = 0; // Enable gauge ROI image saving for debugging

    ScannerHandle handle = scanner_open(video_path, &config);
    if (!handle)
    {
        std::cerr << "[Test] Failed to open scanner: " << scanner_get_last_error() << std::endl;
        return 1;
    }

    g_scanner_handle = handle;

    int total_frames = scanner_get_total_frames(handle);

    ScanHandlers handlers = {};
    handlers.ctx = nullptr;
    handlers.on_frame = on_frame_cb;
    handlers.on_round_start = on_round_start_cb;
    handlers.on_round_end = on_round_end_cb;
    handlers.on_match_end = on_match_end_cb;
    handlers.on_error = on_error_cb;

    int ret = scanner_scan(handle, &handlers);
    if (ret != 0)
    {
        std::cerr << "[Test] scanner_scan failed: " << scanner_get_last_error() << std::endl;
        scanner_close(handle);
        return 1;
    }

    std::cout << "[Test] Scan completed. Frames processed: " << g_total_frame_count << std::endl;
    std::cout << "[Test] Output lines: " << g_output_frame_count << std::endl;

    scanner_close(handle);
    std::cout << "[Test] Done - PASS" << std::endl;
    return 0;
}
