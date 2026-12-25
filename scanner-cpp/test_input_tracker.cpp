#include "input_tracker.h"
#include "hud_offset.h"
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <vector>

/**
 * test_input_tracker.cpp - Verification probe for on-screen input history reading.
 *
 * Reads the newest input-history row (row 0) for P1 and P2 on every frame of a
 * video range, builds input events, and writes:
 *   events.csv : player, frame_start, frame_end, hold_frames, counter, directions, buttons
 *   frames.csv : per-frame latest row state per player
 *   roi/       : row 0 crops saved when a new event starts
 *
 * Usage:
 *   test_input_tracker <template_pack> <video> <start_frame> <end_frame> <out_dir> [p1_control] [p2_control]
 *   p1_control / p2_control: classic | modern   (default: classic)
 */

using namespace st6;

static std::string join_labels(const std::vector<std::string> &labels)
{
    std::string out;
    for (const auto &l : labels)
    {
        if (!out.empty())
            out += "+";
        out += l;
    }
    return out;
}

static std::string direction_text(const std::vector<std::string> &dirs)
{
    static const std::map<std::string, std::string> kSymbols = {
        {"1", "SW"}, {"2", "D"}, {"3", "SE"}, {"4", "L"}, {"5", "N"},
        {"6", "R"}, {"7", "NW"}, {"8", "U"}, {"9", "NE"}};
    if (dirs.empty())
        return "-";
    std::string out;
    for (const auto &d : dirs)
    {
        auto it = kSymbols.find(d);
        if (!out.empty())
            out += "+";
        out += d;
        if (it != kSymbols.end())
            out += "(" + it->second + ")";
    }
    return out;
}

int main(int argc, char *argv[])
{
    if (argc < 6)
    {
        std::cerr << "Usage: test_input_tracker <template_pack> <video> <start_frame> <end_frame> <out_dir> [p1_control] [p2_control]" << std::endl;
        return 1;
    }

    const std::string template_pack = argv[1];
    const std::string video_path = argv[2];
    const int start_frame = std::atoi(argv[3]);
    const int end_frame = std::atoi(argv[4]);
    const std::string out_dir = argv[5];
    const std::string p1_control = (argc > 6 && argv[6][0]) ? argv[6] : "classic";
    const std::string p2_control = (argc > 7 && argv[7][0]) ? argv[7] : "classic";

    if (start_frame < 0 || end_frame < start_frame)
    {
        std::cerr << "Invalid frame range: " << start_frame << ".." << end_frame << std::endl;
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    std::filesystem::create_directories(out_dir + "/roi", ec);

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

    const int src_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int src_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "[InputTrackerProbe] video=" << src_w << "x" << src_h
              << " range=" << start_frame << ".." << end_frame
              << " P1=" << p1_control << " P2=" << p2_control << std::endl;

    std::unique_ptr<InputTracker> tracker(new InputTracker());
    tracker->set_template_pack_path(template_pack);
    tracker->set_control_type("P1", p1_control);
    tracker->set_control_type("P2", p2_control);
    tracker->init_templates();

    std::ofstream events_csv(out_dir + "/events.csv");
    std::ofstream frames_csv(out_dir + "/frames.csv");
    events_csv << "player,frame_start,frame_end,hold_frames,counter,directions,buttons\n";
    frames_csv << "frame,player,directions,buttons,counter,valid\n";

    std::vector<InputEventRecord> completed;
    std::vector<InputEventRecord> all_finished;
    cv::Mat frame;
    auto t0 = std::chrono::steady_clock::now();

    for (int fi = start_frame; fi <= end_frame; ++fi)
    {
        if (!cap.read(frame) || frame.empty())
        {
            std::cout << "[InputTrackerProbe] End of video at frame " << fi << std::endl;
            break;
        }

        cv::Mat norm;
        if (frame.cols != 1920 || frame.rows != 1080)
            cv::resize(frame, norm, cv::Size(1920, 1080), 0, 0, cv::INTER_AREA);
        else
            norm = frame;

        completed.clear();
        tracker->update_input_events(norm, fi, completed);
        for (const auto &ev : completed)
            all_finished.push_back(ev);

        for (const std::string &player : {std::string("P1"), std::string("P2")})
        {
            // Report the current (possibly new) event state for this frame
            const InputEventRecord *cur = tracker->current_event(player);
            if (!cur)
            {
                frames_csv << fi << "," << player << ",,,,0\n";
                continue;
            }

            frames_csv << fi << "," << player << ","
                       << join_labels(cur->directions) << ","
                       << join_labels(cur->buttons) << ","
                       << cur->counter_value << "," << (cur->frame_start == fi ? 1 : 0) << "\n";

            if (cur->frame_start == fi)
            {
                // Save the full row strip for visual verification
                const int y = hud_offset::INPUT_ROW_TOP_Y;
                const int h = hud_offset::INPUT_ROW_PITCH;
                const int x0 = (player == "P1") ? 20 : 1690;
                const int x1 = (player == "P1") ? 190 : 1905;
                cv::Mat strip = norm(cv::Rect(x0, y, x1 - x0, h)).clone();
                std::ostringstream name;
                name << out_dir << "/roi/" << player << "_" << std::setw(5) << std::setfill('0') << fi << ".png";
                cv::imwrite(name.str(), strip);
            }
        }

        if ((fi - start_frame) % 300 == 0)
        {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[InputTrackerProbe] frame " << fi << " (" << elapsed << "s)" << std::endl;
        }
    }

    // Close ongoing events at the last processed frame
    int last_frame = end_frame;
    for (const std::string &player : {std::string("P1"), std::string("P2")})
    {
        const InputEventRecord *cur = tracker->current_event(player);
        if (cur)
        {
            InputEventRecord ev = *cur;
            if (ev.frame_end < ev.frame_start)
                ev.frame_end = last_frame;
            all_finished.push_back(ev);
        }
    }

    // Sort by frame for human-readable log output
    std::sort(all_finished.begin(), all_finished.end(),
              [](const InputEventRecord &a, const InputEventRecord &b)
              {
                  if (a.frame_start != b.frame_start)
                      return a.frame_start < b.frame_start;
                  return a.player < b.player;
              });

    std::ofstream log_txt(out_dir + "/events.txt");
    log_txt << "Input events: " << video_path << "\n";
    log_txt << "Range: " << start_frame << "F.." << end_frame << "F  P1=" << p1_control << "  P2=" << p2_control << "\n";
    log_txt << "Format: player startF-endF (span) counter=N dir=<n>(<symbol>) btn=<label+label|->   [*]=partial at range edge or counter clipped\n\n";

    for (const auto &ev : all_finished)
    {
        events_csv << ev.player << "," << ev.frame_start << "," << ev.frame_end << ","
                   << ev.hold_frames << "," << ev.counter_value << ","
                   << join_labels(ev.directions) << "," << join_labels(ev.buttons) << "\n";

        const int span = ev.frame_end - ev.frame_start + 1;
        const bool partial_start = (ev.frame_start <= start_frame && ev.hold_frames > span);
        const bool partial_end = (ev.frame_end >= end_frame);
        const bool clipped = (ev.counter_value == 99 && span > 99);

        std::ostringstream line;
        line << std::left << std::setw(3) << ev.player << " "
             << std::setw(5) << ev.frame_start << "F-" << std::setw(5) << ev.frame_end << "F "
             << "(" << std::setw(3) << span << "F) "
             << "counter=" << std::setw(2) << ev.counter_value << "  "
             << "dir=" << std::setw(8) << direction_text(ev.directions) << " "
             << "btn=" << (ev.buttons.empty() ? std::string("-") : join_labels(ev.buttons));
        if (partial_start || partial_end || clipped)
            line << "  *";
        if (partial_start)
            line << " (started before range)";
        if (partial_end)
            line << " (active at range end)";
        if (clipped)
            line << " (counter clipped at 99)";
        log_txt << line.str() << "\n";
    }
    log_txt.close();
    events_csv.close();
    frames_csv.close();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[InputTrackerProbe] Done. events=" << all_finished.size()
              << " elapsed=" << elapsed << "s output=" << out_dir
              << " (events.txt / events.csv / frames.csv / roi/)" << std::endl;
    return 0;
}
