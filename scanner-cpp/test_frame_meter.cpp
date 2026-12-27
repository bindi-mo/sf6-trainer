#include "frame_meter.h"
#include "frame_meter_tracker.h"
#include "attack_panel.h"
#include "input_tracker.h"
#include "hp_gauge.h"
#include "drive_gauge.h"
#include "hud_offset.h"
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

/**
 * test_frame_meter.cpp - Frame meter + action facts probe (range scan).
 *
 * Usage:
 *   test_frame_meter <template_pack> <video> <start_frame> <end_frame> <out.jsonl>
 *                    [p1_control] [p2_control]
 *
 * Writes JSON Lines:
 *   {"type":"frame","f":N,"p1":{"hp":..,"drive":..,"fm":"..","bar":".."},"p2":{...}}
 *   {"type":"input","player":"P1","start":..,"end":..,"hold":..,"directions":[..],"buttons":[..]}
 *   {"type":"action_fact","player":1,"start":..,...,"measured":{...},"outcome":"..",...}
 */

using namespace sf6;

static std::string json_escape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s)
    {
        switch (c)
        {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out += c;
            break;
        }
    }
    return out;
}

static std::string state_of_bar(const FrameMeterBar &bar)
{
    const std::vector<MeterRun> runs = fm_extract_runs(bar, true);
    if (runs.empty())
        return "none";
    return fm_state_name(runs.back().state);
}

static std::string player_fm_json(const FrameMeterBar &bar, double hp, double drive)
{
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\"hp\":" << hp << ",\"drive\":" << drive
       << ",\"fm\":\"" << state_of_bar(bar) << "\""
       << ",\"bar\":\"" << json_escape(fm_runs_to_string(fm_extract_runs(bar, true))) << "\"}";
    return os.str();
}

int main(int argc, char *argv[])
{
    if (argc < 6)
    {
        std::cerr << "Usage: test_frame_meter <template_pack> <video> <start_frame> <end_frame> <out.jsonl> [p1_control] [p2_control]" << std::endl;
        return 1;
    }

    const std::string template_pack = argv[1];
    const std::string video_path = argv[2];
    const int start_frame = std::atoi(argv[3]);
    const int end_frame = std::atoi(argv[4]);
    const std::string out_path = argv[5];
    const std::string p1_control = (argc > 6 && argv[6][0]) ? argv[6] : "classic";
    const std::string p2_control = (argc > 7 && argv[7][0]) ? argv[7] : "classic";

    if (start_frame < 0 || end_frame < start_frame)
    {
        std::cerr << "Invalid frame range: " << start_frame << ".." << end_frame << std::endl;
        return 1;
    }

    std::error_code ec;
    const std::filesystem::path out_p(out_path);
    if (out_p.has_parent_path())
        std::filesystem::create_directories(out_p.parent_path(), ec);

    std::ofstream out(out_path, std::ios::binary);
    if (!out)
    {
        std::cerr << "Failed to open output: " << out_path << std::endl;
        return 1;
    }

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened())
    {
        std::cerr << "Failed to open video: " << video_path << std::endl;
        return 1;
    }
    if (!cap.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(start_frame)))
    {
        std::cerr << "Failed to seek to frame " << start_frame << std::endl;
        return 1;
    }

    FrameMeterDetector meter;
    AttackPanelReader panel_reader;
    panel_reader.set_template_pack_path(template_pack);
    panel_reader.init_templates();
    FrameMeterTracker tracker;

    InputTracker inputs;
    inputs.set_template_pack_path(template_pack);
    inputs.set_control_type("P1", p1_control);
    inputs.set_control_type("P2", p2_control);
    inputs.init_templates();

    HpGaugeDetector hp;
    HpGaugeConfig hp_cfg;
    hp_cfg.bar_threshold = 100;
    hp_cfg.min_confidence = 0.3;
    hp.set_config(hp_cfg);
    const bool hp_ok = hp.initialize(template_pack);
    hp.reset();

    DriveGaugeDetector dg;
    DriveGaugeConfig dg_cfg;
    dg_cfg.gauge_hsv_min = cv::Scalar(30, 60, 60);
    dg_cfg.gauge_hsv_max = cv::Scalar(75, 255, 255);
    dg_cfg.drive_hsv_min_orange = cv::Scalar(10, 100, 100);
    dg_cfg.drive_hsv_max_orange = cv::Scalar(25, 255, 255);
    dg_cfg.burnout_frame_threshold = 50.0;
    dg_cfg.min_confidence = 0.3;
    dg_cfg.smoothing_frames = 3;
    dg_cfg.gauge_width = 337;
    dg_cfg.gauge_height = 22;
    dg_cfg.binarize_threshold = 100;
    dg_cfg.frame_thickness = 2;
    dg_cfg.min_contour_area = 50.0;
    dg_cfg.occluded_threshold = 10;
    dg_cfg.low_drive_threshold_blocks = 2;
    dg_cfg.blink_detect_frames = 5;
    dg_cfg.blink_brightness_threshold = 30.0;
    dg_cfg.burnout_template_threshold = 0.30;
    dg.set_config(dg_cfg);
    const bool dg_ok = dg.initialize(template_pack);
    dg.reset();

    if (!hp_ok || !dg_ok)
    {
        std::cerr << "Warning: gauge detector init failed (hp=" << hp_ok << ", drive=" << dg_ok << ")" << std::endl;
    }

    std::cout << "[FrameMeterProbe] range=" << start_frame << ".." << end_frame
              << " P1=" << p1_control << " P2=" << p2_control
              << " hp=" << hp_ok << " drive=" << dg_ok << std::endl;

    cv::Mat frame, norm;
    std::vector<InputEventRecord> completed;
    int processed = 0;
    int action_count = 0;
    auto t0 = std::chrono::steady_clock::now();

    auto emit_actions = [&](const std::vector<FmActionFact> &facts)
    {
        for (const auto &f : facts)
        {
            action_count++;
            out << "{\"type\":\"action_fact\""
                << ",\"player\":" << f.player
                << ",\"start\":" << f.start_frame
                << ",\"end\":" << f.end_frame
                << ",\"active_start\":" << f.active_start_frame
                << ",\"active_end\":" << f.active_end_frame
                << ",\"measured\":{\"startup\":" << f.measured_startup
                << ",\"active\":" << f.measured_active
                << ",\"recovery\":" << f.measured_recovery
                << ",\"total\":" << f.measured_total << "}"
                << ",\"outcome\":\"" << f.outcome << "\""
                << ",\"hit_frame\":" << f.hit_frame
                << ",\"opp_state_at_hit\":\"" << json_escape(f.opp_state_at_hit) << "\""
                << ",\"confidence\":" << std::fixed << std::setprecision(2) << f.confidence << "}\n";
        }
    };

    for (int fi = start_frame; fi <= end_frame; ++fi)
    {
        if (!cap.read(frame) || frame.empty())
        {
            std::cout << "[FrameMeterProbe] End of video at frame " << fi << std::endl;
            break;
        }
        if (frame.cols != 1920 || frame.rows != 1080)
            cv::resize(frame, norm, cv::Size(1920, 1080), 0, 0, cv::INTER_AREA);
        else
            norm = frame;
        ++processed;

        FrameMeterBars bars;
        const bool bars_ok = meter.read_bars(norm, bars);
        PanelData panel;
        panel_reader.read(norm, panel);

        // Gauge detectors expect the absolute timer top edge (calibration
        // result for standard 1080p footage).
        const int gauge_top_y = hud_offset::TIMER_TOP_Y;

        double hp_p1 = 1.0, hp_p2 = 1.0, dr_p1 = 6.0, dr_p2 = 6.0;
        if (hp_ok)
        {
            HpGaugeReading h1, h2;
            hp.detect(norm, gauge_top_y, h1, h2);
            hp_p1 = h1.value;
            hp_p2 = h2.value;
        }
        if (dg_ok)
        {
            DriveGaugeReading d1, d2;
            dg.detect(norm, fi, gauge_top_y, d1, d2);
            dr_p1 = d1.total_value;
            dr_p2 = d2.total_value;
        }

        out << "{\"type\":\"frame\",\"f\":" << fi
            << ",\"p1\":" << player_fm_json(bars.p1, hp_p1, dr_p1)
            << ",\"p2\":" << player_fm_json(bars.p2, hp_p2, dr_p2)
            << ",\"panel\":{\"p1\":" << panel.p1_damage
            << ",\"p2\":" << panel.p2_damage
            << ",\"p1c\":" << panel.p1_combo
            << ",\"p2c\":" << panel.p2_combo << "}}\n";

        if (bars_ok)
            emit_actions(tracker.update(fi, bars, panel, hp_p1, hp_p2, dr_p1, dr_p2));

        completed.clear();
        inputs.update_input_events(norm, fi, completed);
        for (const auto &ev : completed)
        {
            out << "{\"type\":\"input\",\"player\":\"" << json_escape(ev.player)
                << "\",\"start\":" << ev.frame_start
                << ",\"end\":" << ev.frame_end
                << ",\"hold\":" << ev.hold_frames
                << ",\"directions\":[";
            for (size_t i = 0; i < ev.directions.size(); ++i)
                out << (i ? "," : "") << "\"" << json_escape(ev.directions[i]) << "\"";
            out << "],\"buttons\":[";
            for (size_t i = 0; i < ev.buttons.size(); ++i)
                out << (i ? "," : "") << "\"" << json_escape(ev.buttons[i]) << "\"";
            out << "]}\n";
        }

        if ((fi - start_frame) % 60 == 0)
            std::cout << "[FrameMeterProbe] frame " << fi << " bars=" << bars_ok << std::endl;
    }

    // Flush actions still pending at the end of the range.
    emit_actions(tracker.finish());

    // Emit still-open input events as a convenience.
    for (const std::string player : {std::string("P1"), std::string("P2")})
    {
        const InputEventRecord *cur = inputs.current_event(player);
        if (!cur)
            continue;
        out << "{\"type\":\"input\",\"player\":\"" << json_escape(cur->player)
            << "\",\"start\":" << cur->frame_start
            << ",\"end\":" << end_frame
            << ",\"hold\":" << cur->hold_frames
            << ",\"directions\":[";
        for (size_t i = 0; i < cur->directions.size(); ++i)
            out << (i ? "," : "") << "\"" << json_escape(cur->directions[i]) << "\"";
        out << "],\"buttons\":[";
        for (size_t i = 0; i < cur->buttons.size(); ++i)
            out << (i ? "," : "") << "\"" << json_escape(cur->buttons[i]) << "\"";
        out << "]}\n";
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[FrameMeterProbe] done frames=" << processed << " actions=" << action_count
              << " elapsed=" << elapsed << "s out=" << out_path << std::endl;
    return 0;
}
