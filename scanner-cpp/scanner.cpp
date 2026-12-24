#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "scanner_api.h"
#include "round_flow.h"
#include "calibration.h"
#include "char_names.h"
#include "raster_normalizer.h"
#include "input_tracker.h"
#include "gauge.h"
#include "frame_meter.h"
#include "hud_offset.h"
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <cstring>
#include <ctime>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <sstream>
#include <memory>
#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <objbase.h>
#endif
#ifdef SCANNER_PROFILE
#include <chrono>
#include <iomanip>
#endif

using namespace cv;
using namespace std;
using namespace st6;

// Stage-level profiling, enabled only when the build defines SCANNER_PROFILE
// (e.g. -DSCANNER_PROFILE). Without it, the instrumentation macros below
// expand to no-ops and scanner behavior is unchanged.
#ifdef SCANNER_PROFILE
namespace scanner_profile
{
enum Stage : size_t
{
    Total = 0,
    OpenFindFight,
    ScanRead,
    ScanSeek,
    ScanDiscard,
    ScanSkipBlack,
    ScanAnalyzeFrame,
    AnalyzeNormalize,
    AnalyzeHpDetect,
    AnalyzeDriveDetect,
    AnalyzeSaDetect,
    ScanOnFrameCallback,
    ScanRoundFlowUpdate,
    ScanDetectRoundEndLogo,
    ScanDetectFightLogoFast,
    ScanDetectMatchEndLogo,
    ScanDetectRoundStartLogo,
    StageCount
};

struct StageStats
{
    long long ns = 0;
    long long calls = 0;
};

class Profiler
{
public:
    static Profiler &instance()
    {
        static Profiler p;
        return p;
    }

    void reset()
    {
        for (size_t i = 0; i < StageCount; ++i)
            stages_[i] = StageStats{};
    }

    void add(Stage stage, long long elapsed_ns)
    {
        stages_[stage].ns += elapsed_ns;
        stages_[stage].calls += 1;
    }

    void record(Stage stage, std::chrono::steady_clock::time_point start)
    {
        const auto now = std::chrono::steady_clock::now();
        add(stage, std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count());
    }

    void print() const
    {
        static const char *const kNames[StageCount] = {
            "total (scanner_scan)",
            "open.find_fight_frame",
            "scan.cap.read",
            "scan.cap.set (seek)",
            "scan.discard (skip)",
            "scan.skip_black_frame",
            "scan.analyze_battle_frame (incl. below)",
            "  analyze.normalize",
            "  analyze.hp_detect",
            "  analyze.drive_detect",
            "  analyze.sa_detect",
            "scan.on_frame_callback",
            "scan.round_flow.update",
            "scan.detect_round_end_logo",
            "scan.detect_fight_logo_fast",
            "scan.detect_match_end_logo",
            "scan.detect_round_start_logo",
        };

        const double total_ms = static_cast<double>(stages_[Total].ns) / 1e6;
        cout << "[Profile] Stage timing summary (SCANNER_PROFILE build)" << endl;
        cout << "[Profile] " << left << setw(40) << "stage" << right
             << setw(14) << "total ms" << setw(10) << "calls"
             << setw(14) << "avg us/call" << setw(10) << "of total" << endl;
        for (size_t i = 0; i < StageCount; ++i)
        {
            const StageStats &s = stages_[i];
            const double ms = static_cast<double>(s.ns) / 1e6;
            const double avg_us = s.calls > 0 ? (static_cast<double>(s.ns) / 1000.0 / static_cast<double>(s.calls)) : 0.0;
            const double pct = total_ms > 0.0 ? (ms / total_ms * 100.0) : 0.0;
            cout << "[Profile] " << left << setw(40) << kNames[i] << right << fixed << setprecision(2)
                 << setw(14) << ms << setw(10) << s.calls << setw(14) << avg_us
                 << setw(9) << pct << "%" << endl;
        }
        cout << defaultfloat << setprecision(6);
        cout << "[Profile] Note: analyze.* stages are nested inside analyze_battle_frame; other stages are disjoint." << endl;
    }

private:
    Profiler() { reset(); }
    StageStats stages_[StageCount];
};

struct ScopeTimer
{
    Stage stage;
    std::chrono::steady_clock::time_point start;

    explicit ScopeTimer(Stage st)
        : stage(st), start(std::chrono::steady_clock::now()) {}

    ~ScopeTimer()
    {
        Profiler::instance().record(stage, start);
    }
};

// Records the total duration of scanner_scan and prints the summary on every
// exit path (normal return or thrown exceptions).
struct SummaryGuard
{
    std::chrono::steady_clock::time_point start;

    SummaryGuard() : start(std::chrono::steady_clock::now()) {}

    ~SummaryGuard()
    {
        Profiler::instance().record(Total, start);
        Profiler::instance().print();
    }
};
} // namespace scanner_profile

#define SCANNER_PROF_CONCAT_(a, b) a##b
#define SCANNER_PROF_CONCAT(a, b) SCANNER_PROF_CONCAT_(a, b)
#define SCANNER_PROF_RESET() scanner_profile::Profiler::instance().reset()
#define SCANNER_PROF_BEGIN(var) const auto var = std::chrono::steady_clock::now()
#define SCANNER_PROF_END(stage, var) scanner_profile::Profiler::instance().record((stage), (var))
#define SCANNER_PROF_SCOPE(stage) scanner_profile::ScopeTimer SCANNER_PROF_CONCAT(_scanner_profile_scope_, __LINE__)((stage))
#define SCANNER_PROF_GUARD() scanner_profile::SummaryGuard _scanner_profile_summary
#else
#define SCANNER_PROF_RESET() ((void)0)
#define SCANNER_PROF_BEGIN(var) ((void)0)
#define SCANNER_PROF_END(stage, var) ((void)0)
#define SCANNER_PROF_SCOPE(stage) ((void)0)
#define SCANNER_PROF_GUARD() ((void)0)
#endif

// Fixed round-logo template identifiers (array index order matches the
// template files loaded from templates/round_logos/). "win.png" matches both
// WIN and WINS match-end banners (WINS contains WIN as its prefix).
enum class RoundLogo : size_t
{
    Fight = 0,
    Round,
    FinalRound,
    Ko,
    TimeOver,
    Win,
    Count
};

constexpr size_t kRoundLogoCount = static_cast<size_t>(RoundLogo::Count);

constexpr const char *kRoundLogoNames[kRoundLogoCount] = {
    "fight", "round", "final_round", "ko", "time_over", "win"};

constexpr const char *kRoundLogoFiles[kRoundLogoCount] = {
    "fight.png", "round.png", "final_round.png", "ko.png", "time_over.png", "win.png"};

static constexpr size_t round_logo_index(RoundLogo logo)
{
    return static_cast<size_t>(logo);
}

// Thread-local error buffer
static thread_local string g_last_error;

// Simple JSON parser for scanner_config.json
struct ScannerConfig
{
    int canonical_width = 1920;
    int canonical_height = 1080;
    double fps = 60.0;
    int rows_visible = 19;
    int fm_latch_frames = 3;
    int gauge_occluded_threshold = 10;

    // Calibration
    CalibrationConfig calib_config = {
        0.5,  // upper_band_y_end
        0.5,  // lower_band_y_end
        32,   // search_x_tolerance_px
        0.60, // confidence_threshold (lowered from 0.90 for better template matching)
        0.10, // prominence_threshold
        2,    // max_dx_px
        0.80, // consensus_survival_min
        2     // consensus_vote_window_px
    };

    // Template thresholds
    double threshold_display = 0.85;
    double threshold_calibration = 0.90;
    double threshold_frame_meter = 0.90;
    double threshold_input_glyph = 0.90;
    double threshold_attack_property = 0.90;

    // Round detection thresholds
    int round_timer_gap_frames = 300; // ラウンド間の最小フレーム間隔
    int round_duration_frames = 5940; // 1ラウンドの想定フレーム数（99秒 @60fps）

    // Round flow controller settings
    int min_round_frames = 300;
    int min_post_round_frames = 60;
    int min_fight_frames = 120;
    int ko_to_round_logo_delay_frames = 450;
    int ko_to_wins_delay_frames = 150;
    int round_logo_timeout_frames = 600;
    int fight_intro_frames = 84;
    int logo_confirm_frames = 2;
    int wins_needed = 2;
    int match_end_fallback_frames = 600;

    // Max frames for scanning (0 = all frames)
    int max_frames = 0;

    // === Quality Gates (Independent Settings) ===
    // Anchor gates
    double anchor_confidence_threshold = 0.60; // TM_CCOEFF_NORMED confidence
    double anchor_prominence_threshold = 0.90; // Peak prominence
    int anchor_max_dx_px = 2;                  // Horizontal deviation tolerance (px)

    // Character name gate
    double char_name_confidence_threshold = 0.80; // Template match confidence

    // Control type gate
    double control_type_confidence_threshold = 0.60; // InputTracker confidence

    // match_format auto-detected from video (no config needed)

    // Metadata
    string config_version = "cfg-1.0";
    string template_pack_version = "sf6-ui-2026.11";
    string extractor_version = "0.1.0";
};

// Sequential video capture wrapper with a dedicated worker thread.
// Media Foundation capture is created and accessed only on the worker thread.
// During the main scan loop, prefetch keeps up to kPrefetchSlots frames
// decoded ahead so cap.read() overlaps frame processing in the scan loop.
class VideoReader
{
public:
    VideoReader()
    {
        worker_ = std::thread(&VideoReader::workerMain, this);
    }

    ~VideoReader()
    {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            exit_ = true;
            cmd_ = Cmd::Stop;
        }
        req_cv_.notify_all();
        if (worker_.joinable())
            worker_.join();
    }

    VideoReader(const VideoReader &) = delete;
    VideoReader &operator=(const VideoReader &) = delete;

    bool open(const cv::String &filename)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        waitCommandReady(lk);
        open_path_ = filename;
        cmd_ = Cmd::Open;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        opened_ = result_bool_;
        return result_bool_;
    }

    bool open(const cv::String &filename, int apiPreference, const std::vector<int> &params)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        waitCommandReady(lk);
        open_path_ = filename;
        open_api_ = apiPreference;
        open_params_ = params;
        cmd_ = Cmd::OpenWithParams;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        opened_ = result_bool_;
        return result_bool_;
    }

    bool isOpened() const { return opened_; }

    cv::String getBackendName()
    {
        std::unique_lock<std::mutex> lk(mtx_);
        waitCommandReady(lk);
        cmd_ = Cmd::GetBackendName;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        return result_string_;
    }

    double get(int property_id)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        waitCommandReady(lk);
        arg_prop_ = property_id;
        cmd_ = Cmd::GetProperty;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        return result_double_;
    }

    bool set(int property_id, double value)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        waitCommandReady(lk);
        arg_prop_ = property_id;
        arg_value_ = value;
        cmd_ = Cmd::SetProperty;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        return result_bool_;
    }

    void release()
    {
        std::unique_lock<std::mutex> lk(mtx_);
        waitCommandReady(lk);
        cmd_ = Cmd::Release;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        opened_ = false;
    }

    bool read(cv::Mat &frame)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        if (prefetch_enabled_ || prefetch_active_ || read_in_progress_)
        {
            if (consumer_slot_ >= 0)
            {
                frame.release();
                consumer_slot_ = -1;
                req_cv_.notify_all();
            }
            done_cv_.wait(lk, [&] {
                return !ready_slots_.empty() || prefetch_failed_ || !prefetch_enabled_;
            });
            if (ready_slots_.empty())
                return false;
            const int idx = ready_slots_.front();
            ready_slots_.pop_front();
            consumer_slot_ = idx;
            slot_ready_[idx] = false;
            frame = slots_[idx];
            return !frame.empty();
        }

        lk.unlock();
        frame.release();
        lk.lock();
        waitCommandReady(lk);
        cmd_ = Cmd::ReadSync;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None; });
        if (!result_bool_)
            return false;
        frame = sync_frame_;
        return !frame.empty();
    }

    void start_prefetch()
    {
        std::unique_lock<std::mutex> lk(mtx_);
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None && !read_in_progress_; });
        for (auto &m : slots_)
            m.release();
        slot_ready_.fill(false);
        ready_slots_.clear();
        consumer_slot_ = -1;
        prefetch_failed_ = false;
        prefetch_enabled_ = true;
        prefetch_active_ = true;
        req_cv_.notify_all();
    }

    void stop_prefetch()
    {
        std::unique_lock<std::mutex> lk(mtx_);
        prefetch_enabled_ = false;
        req_cv_.notify_all();
        done_cv_.wait(lk, [&] { return !prefetch_active_ && !read_in_progress_; });
        ready_slots_.clear();
        slot_ready_.fill(false);
        for (auto &m : slots_)
            m.release();
        consumer_slot_ = -1;
        prefetch_failed_ = false;
    }

private:
    enum class Cmd
    {
        None,
        Open,
        OpenWithParams,
        GetBackendName,
        GetProperty,
        SetProperty,
        ReadSync,
        Release,
        Stop
    };

    static constexpr int kPrefetchSlots = 3;

    void waitCommandReady(std::unique_lock<std::mutex> &lk)
    {
        done_cv_.wait(lk, [&] { return cmd_ == Cmd::None && !read_in_progress_; });
    }

    int findFreeSlotLocked() const
    {
        for (int i = 0; i < kPrefetchSlots; ++i)
        {
            if (!slot_ready_[i] && i != consumer_slot_)
                return i;
        }
        return -1;
    }

    void workerMain()
    {
#ifdef _WIN32
        const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
#endif
        std::unique_lock<std::mutex> lk(mtx_);
        for (;;)
        {
            if (cmd_ == Cmd::None && prefetch_enabled_ && !prefetch_failed_)
            {
                const int idx = findFreeSlotLocked();
                if (idx >= 0)
                {
                    read_in_progress_ = true;
                    lk.unlock();
                    const bool ok = cap_.read(slots_[idx]);
                    lk.lock();
                    read_in_progress_ = false;
                    if (prefetch_enabled_ && ok && !slots_[idx].empty())
                    {
                        slot_ready_[idx] = true;
                        ready_slots_.push_back(idx);
                    }
                    else if (prefetch_enabled_)
                    {
                        prefetch_failed_ = true;
                    }
                    done_cv_.notify_all();
                    continue;
                }
                req_cv_.wait(lk, [&] {
                    return cmd_ != Cmd::None || !prefetch_enabled_ || prefetch_failed_ ||
                           findFreeSlotLocked() >= 0;
                });
                continue;
            }

            if (cmd_ == Cmd::None)
            {
                if (prefetch_active_)
                {
                    prefetch_active_ = false;
                    done_cv_.notify_all();
                }
                req_cv_.wait(lk, [&] {
                    return cmd_ != Cmd::None || (prefetch_enabled_ && !prefetch_failed_);
                });
                continue;
            }

            const Cmd c = cmd_;
            lk.unlock();
            switch (c)
            {
            case Cmd::Open:
                result_bool_ = cap_.open(open_path_);
                break;
            case Cmd::OpenWithParams:
                result_bool_ = cap_.open(open_path_, open_api_, open_params_);
                break;
            case Cmd::GetBackendName:
                result_string_ = cap_.getBackendName();
                break;
            case Cmd::GetProperty:
                result_double_ = cap_.get(arg_prop_);
                break;
            case Cmd::SetProperty:
                result_bool_ = cap_.set(arg_prop_, arg_value_);
                break;
            case Cmd::ReadSync:
                result_bool_ = cap_.read(sync_frame_);
                break;
            case Cmd::Release:
                cap_.release();
                result_bool_ = true;
                break;
            case Cmd::Stop:
                cap_.release();
                result_bool_ = true;
                break;
            default:
                break;
            }
            lk.lock();
            cmd_ = Cmd::None;
            done_cv_.notify_all();
            if (c == Cmd::Stop)
                break;
        }
        lk.unlock();
#ifdef _WIN32
        if (SUCCEEDED(co_hr))
            CoUninitialize();
#endif
    }

    std::mutex mtx_;
    std::condition_variable req_cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    cv::VideoCapture cap_;

    Cmd cmd_ = Cmd::None;
    bool exit_ = false;
    bool opened_ = false;

    cv::String open_path_;
    int open_api_ = cv::CAP_ANY;
    std::vector<int> open_params_;
    int arg_prop_ = 0;
    double arg_value_ = 0.0;

    bool result_bool_ = false;
    double result_double_ = 0.0;
    cv::String result_string_;
    cv::Mat sync_frame_;

    bool prefetch_enabled_ = false;
    bool prefetch_active_ = false;
    bool prefetch_failed_ = false;
    bool read_in_progress_ = false;
    std::array<cv::Mat, kPrefetchSlots> slots_;
    std::array<bool, kPrefetchSlots> slot_ready_{};
    std::deque<int> ready_slots_;
    int consumer_slot_ = -1;
};

// Internal scanner state
struct ScannerImpl
{
    VideoReader cap;
    double fps;
    int total_frames;
    int current_frame;

    string template_pack_path;
    ScannerConfig config;

    // Debug: Save gauge ROI images when enabled
    bool debug_save_roi;

    // Calibration
    unique_ptr<Calibration> calibration;
    bool calibration_done;
    int top_y;
    int bottom_y;
    double upper_confidence;
    double lower_confidence;

    // Raster normalizer
    unique_ptr<RasterNormalizer> normalizer;

    // Input tracker (Phase 3)
    unique_ptr<InputTracker> input_tracker;
    bool input_tracker_initialized;
    int input_frame_counter; // 入力イベント用フレームカウンタ

    // Gauge detectors (Phase 4/5/6 - SA, HP, Drive)
    unique_ptr<SaGaugeDetector> sa_gauge_detector;
    unique_ptr<HpGaugeDetector> hp_gauge_detector;
    unique_ptr<DriveGaugeDetector> drive_gauge_detector;
    bool gauge_detectors_initialized;

    // Frame meter detector (Phase 4)
    unique_ptr<FrameMeterDetector> frame_meter_detector;
    bool frame_meter_detector_initialized;

    // Frame buffer for calibration
    Mat first_frame;
    bool has_first_frame;
    int round_start_frame; // Frame number when fight.png was detected (round start)
    // Scratch buffer for band-wise grayscale black-frame detection
    mutable Mat black_check_band;

    // Character name detector (Phase 5)
    unique_ptr<CharNames> char_names;

    // Round logo templates (fixed enum/array; loaded from templates/round_logos/)
    std::array<TemplateEntry, kRoundLogoCount> round_logos;
    bool round_logos_loaded;
    // Half-resolution win.png template cached for match-end detection
    Mat match_end_half_template;

    // Round flow state machine (see round_flow.h)
    unique_ptr<RoundFlowController> round_flow;

    // キャリブレーション中のログ (完了時にまとめて出力)
    std::vector<std::string> calib_notes;

    int round_index;
    int last_telemetry_round; // for hp_reset flag on the first frame of a round

    // Character name detection state
    bool character_names_detected;
    string detected_char_p1;
    string detected_char_p2;

    // Control type icon locations (for character name ROI calculation)
    cv::Point ctrl_icon_loc_p1;
    cv::Point ctrl_icon_loc_p2;

    // Calibration state (100 frames after fight.png)
    int calibration_frames;
    string pending_char_p1;
    string pending_char_p2;
    string pending_control_type_p1;
    string pending_control_type_p2;
    double best_char_conf_p1;
    double best_char_conf_p2;
    double best_ctrl_conf_p1;
    double best_ctrl_conf_p2;

    // Callback handlers (for scanner_scan)
    ScanHandlers *scan_handlers;
    void *scan_ctx;

    // Round/Match results for callbacks
    RoundResult current_round_result;
    MatchResult current_match_result;
    CalibrationResult current_calibration_result;

    ScannerImpl() : fps(0), total_frames(0), current_frame(0),
                    debug_save_roi(false),
                    calibration_done(false), top_y(0), bottom_y(0),
                    upper_confidence(0.0), lower_confidence(0.0),
                    has_first_frame(false),
                    input_tracker_initialized(false), input_frame_counter(0),
                    gauge_detectors_initialized(false),
                    frame_meter_detector_initialized(false),
                    round_logos_loaded(false),
                    char_names(make_unique<CharNames>()),
                    round_flow(nullptr),
                    round_index(0),
                    last_telemetry_round(0),
                    character_names_detected(false),
                    detected_char_p1(""),
                    detected_char_p2(""),
                    round_start_frame(0),
                    calibration_frames(0),
                    pending_char_p1(""),
                    pending_char_p2(""),
                    pending_control_type_p1(""),
                    pending_control_type_p2(""),
                    best_char_conf_p1(0.0),
                    best_char_conf_p2(0.0),
                    best_ctrl_conf_p1(0.0),
                    best_ctrl_conf_p2(0.0),
                    scan_handlers(nullptr),
                    scan_ctx(nullptr) {}

    ~ScannerImpl()
    {
        if (cap.isOpened())
        {
            cap.release();
        }
    }

    bool open_video(const char *path, const ScanConfig *cfg)
    {
        // Hardware (D3D11) decoding via MSMF. Its output differs from software
        // decoding, and template scores were measured on this path.
        std::vector<int> open_params = {
            cv::CAP_PROP_HW_ACCELERATION,
            cv::VIDEO_ACCELERATION_ANY};
        cap.open(cv::String(path), cv::CAP_MSMF, open_params);
        if (!cap.isOpened())
        {
            cap.open(path);
            if (!cap.isOpened())
            {
                last_error = "Failed to open video: " + string(path);
                return false;
            }
        }

        string backend = cap.getBackendName();
        std::cerr << "[Scanner] Opened with " << backend << " backend" << std::endl;

        double hw = cap.get(cv::CAP_PROP_HW_ACCELERATION);
        if (hw == cv::VIDEO_ACCELERATION_NONE)
            std::cout << "[Scanner] Currently running with CPU (software) decoding" << std::endl;
        else
            std::cout << "[Scanner] Hardware Decoding Enabled(ID: " << hw << ")" << std::endl;

        fps = cap.get(CAP_PROP_FPS);
        if (fps <= 0)
            fps = 60.0;
        total_frames = (int)cap.get(CAP_PROP_FRAME_COUNT);
        current_frame = 0;

        // Validate video is color (BGR 3ch)
        Mat probe_frame;
        if (cap.read(probe_frame) && !probe_frame.empty())
        {
            if (probe_frame.channels() != 3)
            {
                last_error = "E_VIDEO_NOT_COLOR: Video must be color (BGR 3ch), got " +
                             to_string(probe_frame.channels()) + " channels";
                cout << "[Scanner] Error: " << last_error << endl;
                return false;
            }
            // Reset capture position to the beginning
            cap.set(CAP_PROP_POS_FRAMES, 0);
            current_frame = 0;
        }
        else
        {
            last_error = "E_VIDEO_READ_FAILED: Could not read first frame from video";
            cout << "[Scanner] Error: " << last_error << endl;
            return false;
        }

        // Store template pack path from config
        if (cfg && cfg->template_pack_path)
        {
            template_pack_path = cfg->template_pack_path;
        }

        // Store debug flag
        if (cfg)
        {
            debug_save_roi = (cfg->debug_save_roi != 0);
        }

        // Initialize normalizer
        normalizer = make_unique<RasterNormalizer>(config.canonical_width, config.canonical_height);

        return true;
    }

    // Parse simple JSON config (extract numeric values)
    void parse_config_json(const char *json_str)
    {
        if (!json_str)
            return;

        string json(json_str);

        // Simple extraction of key values (not full JSON parser)
        // In production, use a proper JSON library like nlohmann/json

        // Extract calibration parameters
        auto extract_double = [&](const string &key, double &out)
        {
            size_t pos = json.find("\"" + key + "\"");
            if (pos != string::npos)
            {
                pos = json.find(":", pos);
                if (pos != string::npos)
                {
                    pos++;
                    while (pos < json.length() && isspace(json[pos]))
                        pos++;
                    size_t end = json.find_first_of(",}", pos);
                    if (end != string::npos)
                    {
                        try
                        {
                            out = stod(json.substr(pos, end - pos));
                        }
                        catch (...)
                        {
                            // Ignore parse errors
                        }
                    }
                }
            }
        };

        auto extract_int = [&](const string &key, int &out)
        {
            size_t pos = json.find("\"" + key + "\"");
            if (pos != string::npos)
            {
                pos = json.find(":", pos);
                if (pos != string::npos)
                {
                    pos++;
                    while (pos < json.length() && isspace(json[pos]))
                        pos++;
                    size_t end = json.find_first_of(",}", pos);
                    if (end != string::npos)
                    {
                        try
                        {
                            out = stoi(json.substr(pos, end - pos));
                        }
                        catch (...)
                        {
                            // Ignore parse errors
                        }
                    }
                }
            }
        };

        // Extract values (with safe defaults)
        extract_double("fps", config.fps);
        extract_int("rows_visible", config.rows_visible);
        extract_int("fm_latch_frames", config.fm_latch_frames);

        // Calibration config
        extract_double("confidence_threshold", config.calib_config.confidence_threshold);
        extract_double("prominence_threshold", config.calib_config.prominence_threshold);
        extract_int("max_dx_px", config.calib_config.max_dx_px);
        extract_double("consensus_survival_min", config.calib_config.consensus_survival_min);
        extract_int("consensus_vote_window_px", config.calib_config.consensus_vote_window_px);
        extract_int("search_x_tolerance_px", config.calib_config.search_x_tolerance_px);

        // Round detection config
        extract_int("round_timer_gap_frames", config.round_timer_gap_frames);
        extract_int("round_duration_frames", config.round_duration_frames);

        // Round flow config
        extract_int("min_round_frames", config.min_round_frames);
        extract_int("min_post_round_frames", config.min_post_round_frames);
        extract_int("min_fight_frames", config.min_fight_frames);
        extract_int("ko_to_round_logo_delay_frames", config.ko_to_round_logo_delay_frames);
        extract_int("ko_to_wins_delay_frames", config.ko_to_wins_delay_frames);
        extract_int("round_logo_timeout_frames", config.round_logo_timeout_frames);
        extract_int("fight_intro_frames", config.fight_intro_frames);
        extract_int("logo_confirm_frames", config.logo_confirm_frames);
        extract_int("wins_needed", config.wins_needed);
        extract_int("match_end_fallback_frames", config.match_end_fallback_frames);

        // Max frames for scanning
        extract_int("max_frames", config.max_frames);

        // Quality Gates (Independent Settings)
        extract_double("anchor_confidence_threshold", config.anchor_confidence_threshold);
        extract_double("anchor_prominence_threshold", config.anchor_prominence_threshold);
        extract_int("anchor_max_dx_px", config.anchor_max_dx_px);
        extract_double("char_name_confidence_threshold", config.char_name_confidence_threshold);
        extract_double("control_type_confidence_threshold", config.control_type_confidence_threshold);

        cout << "[Scanner] Config parsed: " << config.canonical_width << "x" << config.canonical_height
             << " fps=" << config.fps << endl;
    }

    // Load round-related logo templates from templates/round_logos/ directory
    // into the fixed RoundLogo array. Files are addressed by fixed names (no directory scan).
    void load_round_logos()
    {
        if (round_logos_loaded)
        {
            cout << "[Scanner] load_round_logos: already loaded, returning" << endl;
            return;
        }

        namespace fs = std::filesystem;
        fs::path logos_dir = fs::path(template_pack_path) / "round_logos";
        if (!fs::exists(logos_dir))
        {
            cout << "[Scanner] load_round_logos: Round logos directory not found: " << logos_dir << endl;
            round_logos_loaded = true;
            return;
        }

        size_t loaded_count = 0;
        for (size_t i = 0; i < kRoundLogoCount; ++i)
        {
            fs::path template_path = logos_dir / kRoundLogoFiles[i];
            if (!fs::exists(template_path))
            {
                cout << "[Scanner] round logo template missing: " << template_path.string() << endl;
                continue;
            }

            Mat tmpl = imread(template_path.string(), IMREAD_GRAYSCALE);
            if (tmpl.empty())
            {
                cout << "[Scanner] Failed to load image: " << template_path.string() << endl;
                continue;
            }
            if (tmpl.type() != CV_8UC1)
            {
                std::cerr << "[Scanner] Template is not grayscale: " << template_path.string()
                          << " type=" << tmpl.type() << std::endl;
                continue;
            }

            TemplateEntry &entry = round_logos[i];
            entry.name = kRoundLogoNames[i];
            entry.gray_image = tmpl;
            if (i == round_logo_index(RoundLogo::Win))
                resize(tmpl, match_end_half_template, Size(), 0.5, 0.5, INTER_AREA);
            loaded_count++;
            cout << "[Scanner] round logo loaded: " << kRoundLogoNames[i]
                 << " (" << tmpl.cols << "x" << tmpl.rows << ")" << endl;
        }

        round_logos_loaded = true;
        cout << "[Scanner] load_round_logos: Loaded " << loaded_count
             << "/" << kRoundLogoCount << " round logo templates" << endl;
    }

    // 指定ロゴテンプレートのサイズを取得（未ロードなら false）
    bool get_template_size(RoundLogo logo, int &w, int &h) const
    {
        const TemplateEntry &entry = round_logos[round_logo_index(logo)];
        if (entry.gray_image.empty())
            return false;

        w = static_cast<int>(entry.gray_image.cols);
        h = static_cast<int>(entry.gray_image.rows);
        return true;
    }

    // 指定ロゴテンプレートが ROI 内で検出されるか（スコアを返す、見つからなければ -1）
    double match_round_log_template(const Mat &gray_roi, RoundLogo logo) const
    {
        const TemplateEntry &entry = round_logos[round_logo_index(logo)];
        const Mat &gray_tmpl = entry.gray_image;
        if (gray_tmpl.empty())
            return -1.0;

        if (gray_tmpl.cols > gray_roi.cols || gray_tmpl.rows > gray_roi.rows)
            return -1.0;

        Mat result_mat;
        matchTemplate(gray_roi, gray_tmpl, result_mat, TM_CCOEFF_NORMED);
        double min_val, max_val;
        Point min_loc, max_loc;
        minMaxLoc(result_mat, &min_val, &max_val, &min_loc, &max_loc);
        return max_val;
    }

    bool skip_black_frame(const Mat &frame) const
    {
        // A frame is black when every grayscale value is below 10. Scan
        // horizontal bands and stop as soon as a bright band is found; the
        // threshold and grayscale conversion are identical to a full-frame
        // check, but normal gameplay frames exit in the first (HUD) band.
        constexpr int kBandRows = 128;
        constexpr double kBlackMaxThreshold = 10.0;
        for (int y = 0; y < frame.rows; y += kBandRows)
        {
            const int rows = std::min(kBandRows, frame.rows - y);
            const Mat band = frame.rowRange(y, y + rows);
            cvtColor(band, black_check_band, COLOR_BGR2GRAY);

            double min_val, max_val;
            minMaxLoc(black_check_band, &min_val, &max_val);
            if (max_val >= kBlackMaxThreshold)
            {
                return false;
            }
        }

        return true;
    }

    // ラウンド開始ロゴ（fight.png）を検出（スコアを返す、テンプレ無し/ROI外は -1）
    // ROI サイズはテンプレートファイルから動的に取得する（固定値は使わない）
    double detect_fight_logo(const Mat &frame) const
    {
        int w = 0, h = 0;
        if (!get_template_size(RoundLogo::Fight, w, h) || w <= 0 || h <= 0)
        {
            cout << "[Scanner] detect_fight_logo: fight template not found or invalid size" << endl;
            return -1.0;
        }

        constexpr int margin = hud_offset::ROUND_FIGHT_MARGIN;
        int x_start = std::max(0, hud_offset::ROUND_FIGHT_X - margin);
        int y_start = std::max(0, hud_offset::ROUND_FIGHT_Y - margin);
        int x_end = std::min(frame.cols, hud_offset::ROUND_FIGHT_X + w + margin);
        int y_end = std::min(frame.rows, hud_offset::ROUND_FIGHT_Y + h + margin);
        if (x_start >= x_end || y_start >= y_end)
            return -1.0;

        Mat roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
        if (roi.empty())
            return -1.0;

        Mat gray_roi;
        cvtColor(roi, gray_roi, COLOR_BGR2GRAY);

        return match_round_log_template(gray_roi, RoundLogo::Fight);
    }

    // Fast fight-logo check for round transitions (half-resolution ROI).
    bool detect_fight_logo_fast(const Mat &frame) const
    {
        int w = 0, h = 0;
        if (!get_template_size(RoundLogo::Fight, w, h) || w <= 0 || h <= 0)
            return false;

        constexpr int roi_x = hud_offset::ROUND_FIGHT_X;
        constexpr int roi_y = hud_offset::ROUND_FIGHT_Y;
        constexpr int margin = hud_offset::ROUND_FIGHT_MARGIN;
        int x_start = std::max(0, roi_x - margin);
        int y_start = std::max(0, roi_y - margin);
        int x_end = std::min(frame.cols, roi_x + w + margin);
        int y_end = std::min(frame.rows, roi_y + h + margin);
        if (x_start >= x_end || y_start >= y_end)
            return false;

        Mat roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
        if (roi.empty())
            return false;

        Mat gray_roi, half_roi;
        cvtColor(roi, gray_roi, COLOR_BGR2GRAY);
        resize(gray_roi, half_roi, Size(), 0.5, 0.5, INTER_AREA);

        const Mat &fight_tmpl = round_logos[round_logo_index(RoundLogo::Fight)].gray_image;
        if (fight_tmpl.empty())
            return false;

        Mat half_tmpl;
        resize(fight_tmpl, half_tmpl, Size(), 0.5, 0.5, INTER_AREA);
        if (half_tmpl.cols > half_roi.cols || half_tmpl.rows > half_roi.rows)
            return false;

        Mat result;
        matchTemplate(half_roi, half_tmpl, result, TM_CCOEFF_NORMED);
        double min_val, max_val;
        Point min_loc, max_loc;
        minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);
        return max_val > 0.60;
    }

    // ラウンド開始ロゴ（round.png / final_round.png）を検出
    // 中央 HUD の固定 ROI を半解像度でマッチングする。未検出時は RoundLogo::Count を返す。
    RoundLogo detect_round_start_logo(const Mat &frame) const
    {
        int x_start = std::max(0, 480);
        int y_start = std::max(0, 300);
        int x_end = std::min(frame.cols, 1380);
        int y_end = std::min(frame.rows, 920);
        if (x_start >= x_end || y_start >= y_end)
            return RoundLogo::Count;

        Mat roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
        if (roi.empty())
            return RoundLogo::Count;

        Mat gray_roi, half_roi;
        cvtColor(roi, gray_roi, COLOR_BGR2GRAY);
        resize(gray_roi, half_roi, Size(), 0.5, 0.5, INTER_AREA);

        constexpr double kRoundStartLogoThreshold = 0.60;
        RoundLogo best_logo = RoundLogo::Count;
        double best_conf = 0.0;

        const RoundLogo targets[] = {RoundLogo::Round, RoundLogo::FinalRound};
        for (RoundLogo logo : targets)
        {
            const Mat &gray_tmpl = round_logos[round_logo_index(logo)].gray_image;
            if (gray_tmpl.empty())
                continue;

            Mat half_tmpl;
            resize(gray_tmpl, half_tmpl, Size(), 0.5, 0.5, INTER_AREA);
            if (half_tmpl.cols > half_roi.cols || half_tmpl.rows > half_roi.rows)
                continue;

            Mat result;
            matchTemplate(half_roi, half_tmpl, result, TM_CCOEFF_NORMED);
            double min_val, max_val;
            Point min_loc, max_loc;
            minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);

            if (max_val > best_conf && max_val > kRoundStartLogoThreshold)
            {
                best_conf = max_val;
                best_logo = logo;
            }
        }

        return best_logo;
    }

    // ラウンド終了ロゴ（ko.png / time_over.png）を検出
    // 検出したロゴを返す。未検出時は RoundLogo::Count を返す。
    RoundLogo detect_round_end_logo(const Mat &frame) const
    {
        struct EndLogoTarget
        {
            RoundLogo logo;
            int x;
            int y;
        };
        const EndLogoTarget targets[] = {
            {RoundLogo::Ko, hud_offset::ROUND_KNOCK_OUT_X, hud_offset::ROUND_KNOCK_OUT_Y},
            {RoundLogo::TimeOver, hud_offset::ROUND_TIME_OVER_X, hud_offset::ROUND_TIME_OVER_Y},
        };

        for (const EndLogoTarget &target : targets)
        {
            const Mat &gray_tmpl = round_logos[round_logo_index(target.logo)].gray_image;
            if (gray_tmpl.empty())
                continue;

            int x_start = target.x;
            int y_start = target.y;
            int x_end = x_start + gray_tmpl.cols;
            int y_end = y_start + gray_tmpl.rows;
            if (x_start < 0 || y_start < 0 || x_end > frame.cols || y_end > frame.rows)
                continue;

            cv::Mat roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
            cv::Mat gray_roi;
            cv::cvtColor(roi, gray_roi, cv::COLOR_BGR2GRAY);

            Mat gray_tmpl_half;
            resize(gray_tmpl, gray_tmpl_half, Size(), 0.5, 0.5, INTER_AREA);

            Mat gray_roi_half;
            resize(gray_roi, gray_roi_half, Size(), 0.5, 0.5, INTER_AREA);

            Mat result;
            matchTemplate(gray_roi_half, gray_tmpl_half, result, TM_CCOEFF_NORMED);
            double min_val, max_val;
            Point min_loc, max_loc;
            minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);

            // The KO logo animates in ("K" -> "O"), so early frames only score
            // around 0.45-0.60 against the full template. Two consecutive
            // detections are required by RoundFlowController, which keeps
            // gameplay false positives out (measured < 0.40 outside KO).
            constexpr double kRoundEndLogoThreshold = 0.45;
            if (max_val > kRoundEndLogoThreshold)
                return target.logo;
        }

        return RoundLogo::Count;
    }

    // 対戦終了ロゴ（win.png）を検出（0.5 倍解像度、スコアを返す、見つからなければ -1）
    // win.png は WIN 部分のテンプレートなので、WIN / WINS のどちらにも一致する。
    double detect_match_end_logo(const Mat &frame) const
    {
        int w = 0, h = 0;
        if (!get_template_size(RoundLogo::Win, w, h) || w <= 0 || h <= 0)
        {
            cout << "[Scanner] detect_match_end_logo: win template not found or invalid size" << endl;
            return -1.0;
        }
        if (match_end_half_template.empty())
            return -1.0;

        const int margin = 50;
        int x_start = std::max(0, hud_offset::ROUND_MATCH_END_X - margin);
        int y_start = std::max(0, hud_offset::ROUND_MATCH_END_Y - margin);
        int x_end = std::min(frame.cols, hud_offset::ROUND_MATCH_END_X + w + margin);
        int y_end = std::min(frame.rows, hud_offset::ROUND_MATCH_END_Y + h + margin);
        if (x_start >= x_end || y_start >= y_end)
            return -1.0;

        Mat roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
        if (roi.empty())
            return -1.0;

        Mat gray_roi, half_roi;
        cvtColor(roi, gray_roi, COLOR_BGR2GRAY);
        resize(gray_roi, half_roi, Size(), 0.5, 0.5, INTER_AREA);

        if (match_end_half_template.cols > half_roi.cols ||
            match_end_half_template.rows > half_roi.rows)
            return -1.0;

        Mat result;
        matchTemplate(half_roi, match_end_half_template, result, TM_CCOEFF_NORMED);
        double min_val, max_val;
        Point min_loc, max_loc;
        minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);
        return max_val;
    }

    // Detect Y offsets from real gauge positions (Phase 5)
    // Scans the first valid frame to find the actual Y positions of HP and SA gauges
    // Perform calibration on first frame
    bool perform_calibration()
    {
        if (calibration_done)
        {
            return true;
        }

        if (!has_first_frame)
        {
            // ラウンド開始フレームを動的に検出（fight.png でテンプレートマッチング）
            // 位置は hud_offset::ROUND_FIGHT_X / Y / MARGIN を使用
            // 1000フレーム以内に検出できなければエラー
            Mat frame;
            int max_attempts = 1000;

            cap.set(CAP_PROP_POS_FRAMES, 0);

            // ラウンドロゴテンプレートを読み込み
            load_round_logos();

            // fight.png のサイズをテンプレートから動的に取得（固定値は使わない）
            int fight_w = 0, fight_h = 0;
            if (!get_template_size(RoundLogo::Fight, fight_w, fight_h) || fight_w <= 0 || fight_h <= 0)
            {
                g_last_error = "fight.png template not found or invalid size";
                cout << "[Scanner] Error: " << g_last_error << endl;
                return false;
            }
            const int fight_x = hud_offset::ROUND_FIGHT_X;
            const int fight_y = hud_offset::ROUND_FIGHT_Y;
            const int fight_margin = hud_offset::ROUND_FIGHT_MARGIN;
            cout << "[Scanner] fight.png template size=" << fight_w << "x" << fight_h
                 << " roi origin=(" << fight_x << "," << fight_y << ")" << endl;

            bool found_round_start = false;
            int detected_round_start_frame = -1;

            for (int i = 0; i < max_attempts; i++)
            {
                if (!cap.read(frame) || frame.empty())
                {
                    break;
                }

                int x_start = std::max(0, fight_x - fight_margin);
                int y_start = std::max(0, fight_y - fight_margin);
                int x_end = std::min(frame.cols, fight_x + fight_w + fight_margin);
                int y_end = std::min(frame.rows, fight_y + fight_h + fight_margin);
                if (x_start >= x_end || y_start >= y_end)
                    continue;

                Mat roi = frame.rowRange(y_start, y_end).colRange(x_start, x_end);
                if (roi.empty())
                    continue;

                Mat gray_roi;
                cvtColor(roi, gray_roi, COLOR_BGR2GRAY);

                double conf = match_round_log_template(gray_roi, RoundLogo::Fight);
                if (conf > 0.60)
                {
                    detected_round_start_frame = i;
                    found_round_start = true;
                    cout << "[Scanner] Round start detected at frame " << i
                         << " (logo=fight, conf=" << conf << ")" << endl;
                    break;
                }
            }

            if (!found_round_start)
            {
                g_last_error = "Could not detect round start frame after " + to_string(max_attempts) + " attempts";
                cout << "[Scanner] Error: " << g_last_error << endl;
                return false;
            }

            // ラウンド開始フレームを first_frame として保存
            cap.set(CAP_PROP_POS_FRAMES, detected_round_start_frame);
            if (!cap.read(frame) || frame.empty())
            {
                g_last_error = "Failed to read round start frame";
                return false;
            }

            first_frame = frame.clone();
            has_first_frame = true;

            // 実際のスキャンはラウンド開始フレーム（fight.png検出フレーム）から継続
            current_frame = detected_round_start_frame;
            round_start_frame = detected_round_start_frame; // Store the fight.png detection frame

            // ラウンド1開始として状態マシンを初期化（fight.pngは既に検出済み）
            round_index = 1;
            cout << "[Scanner] Round state initialized at frame " << detected_round_start_frame
                 << " (round_index=" << round_index << ")" << endl;
        }

        cout << "[Scanner] Starting anchor-based calibration..." << endl;

        // Initialize Calibration class with template pack path and config
        if (!calibration)
        {
            calibration = make_unique<Calibration>(template_pack_path, config.calib_config);
        }

        // Load anchor templates
        if (!calibration->load_templates())
        {
            g_last_error = "Failed to load calibration anchor templates";
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        // Calibrate upper HUD (HP/Drive/Timer/Names)
        CalibrationAnchorResult upper_result = calibration->calibrate_upper(first_frame);
        if (!upper_result.upper_success)
        {
            g_last_error = "E_CALIB_UPPER_FAILED: " + upper_result.error_message;
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        // Calibrate lower HUD (SA/FrameMeter)
        CalibrationAnchorResult lower_result = calibration->calibrate_lower(first_frame);
        if (!lower_result.lower_success)
        {
            g_last_error = "E_CALIB_LOWER_FAILED: " + lower_result.error_message;
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        // キャリブレーション中のログを完了後にまとめて出力
        for (const auto &note : upper_result.notes)
            calib_notes.push_back(note);
        for (const auto &note : lower_result.notes)
            calib_notes.push_back(note);

        // Store calibration results
        top_y = upper_result.top_y;
        bottom_y = lower_result.bottom_y;
        upper_confidence = upper_result.upper_confidence;
        lower_confidence = lower_result.lower_confidence;

        // Phase 5: Load character name templates
        char_names->load_templates(template_pack_path);

        // Phase 5: Load round logo templates
        load_round_logos();

        calibration_done = true;

        // キャリブレーション中のログを完了後にまとめて出力
        for (const auto &note : calib_notes)
            cout << note << endl;
        calib_notes.clear();

        cout << "[Scanner] Anchor-based calibration complete: top_y=" << top_y
             << " bottom_y=" << bottom_y
             << " (upper_conf=" << upper_confidence << ", lower_conf=" << lower_confidence << ")" << endl;

        return true;
    }

    string last_error;
};

// ===== C API Implementation =====

extern "C"
{
    string out_dir;

    SCANNER_API ScannerVersion scanner_api_version()
    {
        return {0, 5, 0}; // Phase 5
    }

    SCANNER_API const char *scanner_get_last_error()
    {
        return g_last_error.c_str();
    }

    // ===== New Callback-based Streaming API Implementation =====
    static void set_out_dir(string &out_dir)
    {
        const char *temp_env = getenv("TEMP");
        string temp_dir = temp_env ? temp_env : "C:\\Temp";
        out_dir = temp_dir + "\\st6-trainer";
        namespace fs = std::filesystem;
        fs::create_directories(out_dir);
        cout << "[Scanner] Saved ROI images to " << out_dir << endl;
    }

    // Helper: save a single ROI image with bounds check
    static void save_roi_image(const Mat &normalized, const string &out_dir,
                               const string &type, const string &player, int frame_number,
                               int x, int y, int w, int h)
    {
        Rect roi(x, y, w, h);
        if (roi.x >= 0 && roi.y >= 0 &&
            roi.x + roi.width <= normalized.cols &&
            roi.y + roi.height <= normalized.rows)
        {
            string path;
            if (frame_number > 0)
            {
                path = out_dir + "\\" + type + "_" + player + "_f" + to_string(frame_number) + ".png";
            }
            else
            {
                path = out_dir + "\\" + type + "_" + player + ".png";
            }

            imwrite(path, normalized(roi));
        }
    }

    // Helper: Find the opening round logo (round / final_round), then FIGHT,
    // and seek to the round start frame (FIGHT + fight_intro_frames).
    static bool find_fight_frame(ScannerImpl *impl)
    {
        Mat frame;
        int max_attempts = 1800;

        // The capture is already positioned at frame 0 by open_video().
        impl->load_round_logos();

        int fight_w = 0, fight_h = 0;
        if (!impl->get_template_size(RoundLogo::Fight, fight_w, fight_h) || fight_w <= 0 || fight_h <= 0)
        {
            g_last_error = "fight.png template not found or invalid size";
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }
        cout << "[Scanner] fight.png template size=" << fight_w << "x" << fight_h
             << " roi origin=(" << hud_offset::ROUND_FIGHT_X << "," << hud_offset::ROUND_FIGHT_Y << ")" << endl;

        bool round_logo_seen = false;
        RoundLogo round_logo = RoundLogo::Count;
        int round_logo_frame = -1;
        bool found_fight = false;
        int detected_fight_frame = -1;
        double best_conf = -1.0;
        int best_conf_frame = -1;

        for (int i = 0; i < max_attempts; i++)
        {
            if (!impl->cap.read(frame) || frame.empty())
            {
                break;
            }

            // Match start order: round / final_round logo first, then FIGHT.
            if (!round_logo_seen)
            {
                RoundLogo logo = impl->detect_round_start_logo(frame);
                if (logo != RoundLogo::Count)
                {
                    round_logo_seen = true;
                    round_logo = logo;
                    round_logo_frame = i;
                    cout << "[Scanner] Round start logo detected at frame " << i
                         << " (logo=" << kRoundLogoNames[round_logo_index(logo)] << ")" << endl;
                }
                continue;
            }

            double conf = impl->detect_fight_logo(frame);
            if (conf > best_conf)
            {
                best_conf = conf;
                best_conf_frame = i;
            }
            if (conf > 0.60)
            {
                found_fight = true;
                detected_fight_frame = i;
                cout << "[Scanner] FIGHT logo detected at frame " << i
                     << " (conf=" << conf
                     << ", diff_from_round_logo=" << (i - round_logo_frame) << ")" << endl;
                break;
            }
        }

        if (!round_logo_seen)
        {
            g_last_error = "Could not detect round/final_round logo before FIGHT after " + to_string(max_attempts) + " attempts";
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        if (!found_fight)
        {
            cout << "[Scanner] find_fight_frame: round logo=" << kRoundLogoNames[round_logo_index(round_logo)]
                 << " at frame " << round_logo_frame
                 << ", best fight conf=" << best_conf
                 << " at frame " << best_conf_frame << endl;
            g_last_error = "Could not detect FIGHT logo after " + to_string(max_attempts) + " attempts";
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        // fight.png 検出後、演出があり実際の開始ではない。
        // 84フレーム進んで実際の開始フレームとする
        int actual_start_frame = detected_fight_frame +
                                 std::max(0, impl->config.fight_intro_frames);
        cout << "[Scanner] Round 1 start frame=" << actual_start_frame
             << " (fight=" << detected_fight_frame
             << " + " << impl->config.fight_intro_frames << ")" << endl;

        // The capture is positioned at detected_fight_frame + 1 here, so
        // reading sequentially through actual_start_frame reaches the round
        // start without an expensive forward seek.
        for (int next_frame = detected_fight_frame + 1; next_frame <= actual_start_frame; next_frame++)
        {
            if (!impl->cap.read(frame) || frame.empty())
            {
                g_last_error = "Failed to read round start frame";
                return false;
            }
        }

        impl->first_frame = frame.clone();
        impl->has_first_frame = true;
        impl->current_frame = actual_start_frame;
        impl->round_start_frame = actual_start_frame; // 実際の開始フレームを記録

        // Initialize round state
        impl->round_index = 1;
        cout << "[Scanner] Round state initialized at frame " << impl->round_start_frame
             << " (round_index=" << impl->round_index << ")" << endl;

        return true;
    }

    // Helper: Detect all anchors in a frame
    static bool detect_all_anchors(ScannerImpl *impl, const Mat &frame, int &top_y, int &bottom_y, int &timer_x, double &upper_conf, double &lower_conf)
    {
        if (!impl->calibration)
        {
            impl->calibration = make_unique<Calibration>(impl->template_pack_path, impl->config.calib_config);
        }

        if (!impl->calibration->load_templates())
        {
            g_last_error = "Failed to load calibration anchor templates";
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        CalibrationAnchorResult upper_result = impl->calibration->calibrate_upper(frame);
        if (!upper_result.upper_success)
        {
            g_last_error = "E_CALIB_UPPER_FAILED: " + upper_result.error_message;
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        CalibrationAnchorResult lower_result = impl->calibration->calibrate_lower(frame);
        if (!lower_result.lower_success)
        {
            g_last_error = "E_CALIB_LOWER_FAILED: " + lower_result.error_message;
            cout << "[Scanner] Error: " << g_last_error << endl;
            return false;
        }

        top_y = upper_result.top_y;
        bottom_y = lower_result.bottom_y;
        upper_conf = upper_result.upper_confidence;
        lower_conf = lower_result.lower_confidence;

        return true;
    }

    // Helper: Detect control types
    static bool detect_control_types(ScannerImpl *impl, const Mat &frame, int top_y, string &ctrl_p1, string &ctrl_p2, double &conf_p1, double &conf_p2)
    {
        if (!impl->input_tracker_initialized || !impl->input_tracker)
        {
            return false;
        }

        // Ensure control icon locations are set
        int anchor_x = hud_offset::TIMER_TOP_X;
        int anchor_y = top_y;
        impl->ctrl_icon_loc_p1 = cv::Point(anchor_x + hud_offset::CTRL_ICON_P1_X, anchor_y + hud_offset::CTRL_ICON_Y);
        impl->ctrl_icon_loc_p2 = cv::Point(anchor_x + hud_offset::CTRL_ICON_P2_X, anchor_y + hud_offset::CTRL_ICON_Y);
        impl->input_tracker->set_anchor_position(cv::Point(anchor_x, anchor_y));
        impl->input_tracker->set_control_icon_offset("P1", hud_offset::CTRL_ICON_P1_X, hud_offset::CTRL_ICON_Y);
        impl->input_tracker->set_control_icon_offset("P2", hud_offset::CTRL_ICON_P2_X, hud_offset::CTRL_ICON_Y);

#ifdef SCANNER_DEBUG
        if (impl->debug_save_roi)
        {
            save_roi_image(frame, out_dir, "ctrl", "p1", 0,
                           impl->ctrl_icon_loc_p1.x, impl->ctrl_icon_loc_p1.y, 36, 39);
            save_roi_image(frame, out_dir, "ctrl", "p2", 0,
                           impl->ctrl_icon_loc_p2.x, impl->ctrl_icon_loc_p2.y, 36, 39);
        }
#endif

        auto ctrl1 = impl->input_tracker->resolve_control_type(frame, impl->config.control_type_confidence_threshold, "P1", impl->ctrl_icon_loc_p1);
        auto ctrl2 = impl->input_tracker->resolve_control_type(frame, impl->config.control_type_confidence_threshold, "P2", impl->ctrl_icon_loc_p2);

        if (!ctrl1.control_type.empty() && ctrl1.confidence > conf_p1)
        {
            conf_p1 = ctrl1.confidence;
            ctrl_p1 = ctrl1.control_type;
        }
        if (!ctrl2.control_type.empty() && ctrl2.confidence > conf_p2)
        {
            conf_p2 = ctrl2.confidence;
            ctrl_p2 = ctrl2.control_type;
        }

        return !ctrl_p1.empty() && !ctrl_p2.empty();
    }

    // Helper: Check quality gates
    static bool check_quality_gates(ScannerImpl *impl, double upper_conf, double lower_conf, double char_conf_p1, double char_conf_p2, double ctrl_conf_p1, double ctrl_conf_p2)
    {
        bool ok = true;
        if (upper_conf < impl->config.anchor_confidence_threshold)
        {
            impl->calib_notes.push_back("[Scanner] Quality gate failed: upper_conf=" + to_string(upper_conf) + " < " + to_string(impl->config.anchor_confidence_threshold));
            ok = false;
        }
        if (lower_conf < impl->config.anchor_confidence_threshold)
        {
            // impl->calib_notes.push_back("[Scanner] Quality gate failed: lower_conf=" + to_string(lower_conf) + " < " + to_string(impl->config.anchor_confidence_threshold));
            // ok = false;
        }
        // Character names and control types are best-effort - not required for calibration
        if (char_conf_p1 < impl->config.char_name_confidence_threshold)
        {
            impl->calib_notes.push_back("[Scanner] Info: char_conf_p1=" + to_string(char_conf_p1) + " below threshold, using best available");
        }
        if (char_conf_p2 < impl->config.char_name_confidence_threshold)
        {
            impl->calib_notes.push_back("[Scanner] Info: char_conf_p2=" + to_string(char_conf_p2) + " below threshold, using best available");
        }
        if (ctrl_conf_p1 < impl->config.control_type_confidence_threshold)
        {
            impl->calib_notes.push_back("[Scanner] Info: ctrl_conf_p1=" + to_string(ctrl_conf_p1) + " below threshold, using best available");
        }
        if (ctrl_conf_p2 < impl->config.control_type_confidence_threshold)
        {
            impl->calib_notes.push_back("[Scanner] Info: ctrl_conf_p2=" + to_string(ctrl_conf_p2) + " below threshold, using best available");
        }
        return ok;
    }

    // Helper: Run calibration loop
    static bool run_calibration_loop(ScannerImpl *impl)
    {
        cout << "[Scanner] Starting calibration ..." << endl;

        // Initialize input tracker before calibration (needed for control type detection)
        if (!impl->input_tracker_initialized)
        {
            impl->input_tracker = make_unique<InputTracker>();
            impl->input_tracker->set_template_pack_path(impl->template_pack_path);
            impl->input_tracker->rows_visible = impl->config.rows_visible;
            impl->input_tracker->input_glyph_threshold = impl->config.threshold_input_glyph;
            impl->input_tracker->init_templates();
            impl->input_tracker_initialized = true;
            cout << "[Scanner] Input tracker initialized for calibration" << endl;
        }

        // Load character name templates before detection loop
        impl->char_names->load_templates(impl->template_pack_path);

        Mat frame = impl->first_frame.clone();
        int stable_frame = -1;

        for (int i = 0; i < 81; i++)
        {
            if (i > 0)
            {
                if (!impl->cap.read(frame) || frame.empty())
                {
                    break;
                }
                impl->current_frame++;
            }

            // Detect all items in parallel
            int top_y = 0, bottom_y = 0;
            double upper_conf = 0.0, lower_conf = 0.0;
            string char_p1, char_p2;
            string ctrl_p1, ctrl_p2;
            double char_conf_p1 = 0.0, char_conf_p2 = 0.0;
            double ctrl_conf_p1 = 0.0, ctrl_conf_p2 = 0.0;

            set_out_dir(out_dir);

            int timer_x = 0;
            bool anchors_ok = detect_all_anchors(impl, frame, top_y, bottom_y, timer_x, upper_conf, lower_conf);
            bool chars_ok = impl->char_names->detect(frame, top_y, char_p1, char_p2, char_conf_p1, char_conf_p2,
                                                     impl->config.char_name_confidence_threshold);
            bool ctrls_ok = detect_control_types(impl, frame, top_y, ctrl_p1, ctrl_p2, ctrl_conf_p1, ctrl_conf_p2);

#ifdef SCANNER_DEBUG
            // Debug: Save character name ROI images during calibration
            if (impl->debug_save_roi)
            {
                int frame_number = impl->current_frame;

                // P1 character name ROI - use exact match position and template's actual size
                int char_x_start = impl->char_names->match_x_p1();
                int char_y_start = top_y + hud_offset::CHAR_NAME_Y;
                int char_w = 192;
                int char_h = 20;
                for (const auto &ctmpl : impl->char_names->templates())
                {
                    if (ctmpl.name == char_p1)
                    {
                        char_w = ctmpl.gray_image.cols;
                        char_h = ctmpl.gray_image.rows;
                        break;
                    }
                }

                save_roi_image(frame, out_dir, "char_name", "p1", frame_number,
                               char_x_start, char_y_start, char_w, char_h);

                // P2 character name ROI (right-aligned) - use exact match position and template's actual size
                char_x_start = impl->char_names->match_x_p2();
                char_w = 192;
                char_h = 20;
                for (const auto &ctmpl : impl->char_names->templates())
                {
                    if (ctmpl.name == char_p2)
                    {
                        char_w = ctmpl.gray_image.cols;
                        char_h = ctmpl.gray_image.rows;
                        break;
                    }
                }

                save_roi_image(frame, out_dir, "char_name", "p2", frame_number,
                               char_x_start, char_y_start, char_w, char_h);
            }
#endif

            if (anchors_ok)
            {
                if (check_quality_gates(impl, upper_conf, lower_conf, char_conf_p1, char_conf_p2, ctrl_conf_p1, ctrl_conf_p2))
                {
                    // All quality gates passed - stable frame found
                    stable_frame = impl->current_frame;
                    impl->top_y = top_y;
                    impl->bottom_y = bottom_y;
                    impl->upper_confidence = upper_conf;
                    impl->lower_confidence = lower_conf;
                    impl->detected_char_p1 = char_p1;
                    impl->detected_char_p2 = char_p2;
                    impl->pending_control_type_p1 = ctrl_p1;
                    impl->pending_control_type_p2 = ctrl_p2;
                    impl->character_names_detected = true;

                    cout << "[Scanner] Calibration stable at frame " << stable_frame << endl;
                    cout << "[Scanner]   top_y=" << top_y << " (conf=" << upper_conf << ") bottom_y=" << bottom_y << " (conf=" << lower_conf << ")" << endl;
                    cout << "[Scanner]   char_p1=" << char_p1 << " (conf=" << char_conf_p1 << ") char_p2=" << char_p2 << " (conf=" << char_conf_p2 << ")" << endl;
                    cout << "[Scanner]   ctrl_p1=" << ctrl_p1 << " (conf=" << ctrl_conf_p1 << ") ctrl_p2=" << ctrl_p2 << " (conf=" << ctrl_conf_p2 << ")" << endl;
                    break;
                }
            }

            // Track best values
            if (char_conf_p1 > impl->best_char_conf_p1)
            {
                impl->best_char_conf_p1 = char_conf_p1;
                impl->pending_char_p1 = char_p1;
            }
            if (char_conf_p2 > impl->best_char_conf_p2)
            {
                impl->best_char_conf_p2 = char_conf_p2;
                impl->pending_char_p2 = char_p2;
            }
            if (ctrl_conf_p1 > impl->best_ctrl_conf_p1)
            {
                impl->best_ctrl_conf_p1 = ctrl_conf_p1;
                impl->pending_control_type_p1 = ctrl_p1;
            }
            if (ctrl_conf_p2 > impl->best_ctrl_conf_p2)
            {
                impl->best_ctrl_conf_p2 = ctrl_conf_p2;
                impl->pending_control_type_p2 = ctrl_p2;
            }
        }

        if (stable_frame < 0)
        {
            // Use best values if available
            if (!impl->pending_char_p1.empty() && !impl->pending_char_p2.empty() &&
                !impl->pending_control_type_p1.empty() && !impl->pending_control_type_p2.empty())
            {
                cout << "[Scanner] Calibration: using best values after 100 frames" << endl;
                impl->detected_char_p1 = impl->pending_char_p1;
                impl->detected_char_p2 = impl->pending_char_p2;
                impl->character_names_detected = true;
            }
            else if (!impl->pending_char_p1.empty() || !impl->pending_char_p2.empty())
            {
                // Partial char detection - still proceed
                cout << "[Scanner] Calibration: partial char detection after 100 frames" << endl;
                if (!impl->pending_char_p1.empty())
                    impl->detected_char_p1 = impl->pending_char_p1;
                if (!impl->pending_char_p2.empty())
                    impl->detected_char_p2 = impl->pending_char_p2;
                impl->character_names_detected = true;
            }
            else
            {
                g_last_error = "Calibration failed: could not meet quality gates within 100 frames";
                cout << "[Scanner] Error: " << g_last_error << endl;
                return false;
            }
        }

        // Set control types in input tracker
        if (!impl->pending_control_type_p1.empty())
        {
            impl->input_tracker->set_control_type("P1", impl->pending_control_type_p1);
        }
        if (!impl->pending_control_type_p2.empty())
        {
            impl->input_tracker->set_control_type("P2", impl->pending_control_type_p2);
        }

        // Populate calibration result
        // top_y / bottom_y are already offsets relative to the
        // canonical HUD anchors (TIMER_TOP_Y / SA_GAUGE_Y), so the adjustment
        // is the offset itself (down for the timer, up for the SA gauge).
        impl->current_calibration_result.timer_y = std::max(hud_offset::TIMER_TOP_Y, impl->top_y);
        impl->current_calibration_result.sa_number_y = std::min(hud_offset::SA_NUMBER_Y, impl->bottom_y);
        snprintf(impl->current_calibration_result.detected_char_p1, sizeof(impl->current_calibration_result.detected_char_p1), "%s", impl->detected_char_p1.c_str());
        snprintf(impl->current_calibration_result.detected_char_p2, sizeof(impl->current_calibration_result.detected_char_p2), "%s", impl->detected_char_p2.c_str());
        snprintf(impl->current_calibration_result.detected_control_type_p1, sizeof(impl->current_calibration_result.detected_control_type_p1), "%s", impl->pending_control_type_p1.c_str());
        snprintf(impl->current_calibration_result.detected_control_type_p2, sizeof(impl->current_calibration_result.detected_control_type_p2), "%s", impl->pending_control_type_p2.c_str());
        impl->current_calibration_result.calibration_done = 1;
        impl->current_calibration_result.round_start_frame = impl->round_start_frame;

        impl->calibration_done = true;

        // Load templates needed for detection
        impl->char_names->load_templates(impl->template_pack_path);
        impl->load_round_logos();

        // Initialize input tracker with calibrated anchor
        if (!impl->input_tracker_initialized)
        {
            impl->input_tracker = make_unique<InputTracker>();
            impl->input_tracker->set_template_pack_path(impl->template_pack_path);
            impl->input_tracker->rows_visible = impl->config.rows_visible;
            impl->input_tracker->input_glyph_threshold = impl->config.threshold_input_glyph;
            impl->input_tracker->init_templates();
            impl->input_tracker_initialized = true;
        }

        // Initialize gauge detectors (SA, HP, Drive)
        if (!impl->gauge_detectors_initialized)
        {
            // SA Gauge Detector
            impl->sa_gauge_detector = make_unique<SaGaugeDetector>();
            SaGaugeConfig sa_cfg;
            sa_cfg.occluded_threshold = impl->config.gauge_occluded_threshold;
            sa_cfg.min_confidence = 0.3;
            impl->sa_gauge_detector->set_config(sa_cfg);
            bool sa_ok = impl->sa_gauge_detector->initialize(impl->template_pack_path);

            // HP Gauge Detector
            impl->hp_gauge_detector = make_unique<HpGaugeDetector>();
            HpGaugeConfig hp_cfg;
            hp_cfg.bar_threshold = 100;
            hp_cfg.min_confidence = 0.3;
            impl->hp_gauge_detector->set_config(hp_cfg);
            bool hp_ok = impl->hp_gauge_detector->initialize(impl->template_pack_path);

            // Drive Gauge Detector
            impl->drive_gauge_detector = make_unique<DriveGaugeDetector>();
            DriveGaugeConfig dg_cfg;
            dg_cfg.gauge_hsv_min = Scalar(30, 60, 60);
            dg_cfg.gauge_hsv_max = Scalar(75, 255, 255);
            dg_cfg.drive_hsv_min_orange = Scalar(10, 100, 100);
            dg_cfg.drive_hsv_max_orange = Scalar(25, 255, 255);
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
            impl->drive_gauge_detector->set_config(dg_cfg);
            impl->drive_gauge_detector->set_save_debug_roi(impl->debug_save_roi);
            bool drive_ok = impl->drive_gauge_detector->initialize(impl->template_pack_path);

            if (sa_ok && hp_ok && drive_ok)
            {
                impl->gauge_detectors_initialized = true;
                // キャリブレーション完了時（ラウンド開始フレーム）にHP/ドライブゲージ検出器をリセット
                // これにより最初のフレームから正しく全回復(1.0/6.0)を検出できる
                impl->hp_gauge_detector->reset();
                impl->drive_gauge_detector->reset();
                cout << "[Scanner] Gauge detectors (SA/HP/Drive) initialized" << endl;
            }
            else
            {
                cout << "[Scanner] Gauge detector initialization failed: "
                     << "SA=" << sa_ok << ", "
                     << "HP=" << hp_ok << ", "
                     << "Drive=" << drive_ok << endl;
            }
        }

        // Initialize frame meter detector
        if (!impl->frame_meter_detector_initialized)
        {
            impl->frame_meter_detector = make_unique<FrameMeterDetector>();
            FrameMeterConfig fmc;
            fmc.latch_frames = impl->config.fm_latch_frames;
            fmc.threshold = impl->config.threshold_frame_meter;
            fmc.roi_y_start = hud_offset::FRAME_METER_Y;
            fmc.roi_y_end = hud_offset::FRAME_METER_Y + 32;
            impl->frame_meter_detector->set_config(fmc);
            impl->frame_meter_detector->set_template_pack_path(impl->template_pack_path);
            impl->frame_meter_detector->init_templates();
            impl->frame_meter_detector_initialized = true;
        }

        cout << "[Scanner] Calibration complete: timer_y=" << impl->current_calibration_result.timer_y
             << " sa_number_y=" << impl->current_calibration_result.sa_number_y
             << ", top_y=" << impl->top_y
             << ", bottom_y=" << impl->bottom_y << ")" << endl;

        return true;
    }

    // Helper: Reset per-round detector state at round start
    static void reset_round_detectors(ScannerImpl *impl)
    {
        if (impl->sa_gauge_detector)
            impl->sa_gauge_detector->reset();
        if (impl->hp_gauge_detector)
            impl->hp_gauge_detector->reset();
        if (impl->drive_gauge_detector)
            impl->drive_gauge_detector->reset();
        if (impl->frame_meter_detector)
            impl->frame_meter_detector->reset();
    }

    static RoundFlowConfig make_round_flow_config(const ScannerConfig &c)
    {
        RoundFlowConfig cfg;
        cfg.ko_to_round_logo_delay_frames = c.ko_to_round_logo_delay_frames;
        cfg.ko_to_wins_delay_frames = c.ko_to_wins_delay_frames;
        cfg.round_logo_timeout_frames = c.round_logo_timeout_frames;
        cfg.fight_intro_frames = c.fight_intro_frames;
        cfg.logo_confirm_frames = c.logo_confirm_frames;
        cfg.wins_needed = c.wins_needed;
        cfg.match_end_fallback_frames = c.match_end_fallback_frames;
        return cfg;
    }

    // Helper: Full analysis for battle frames
    static bool analyze_battle_frame(ScannerImpl *impl, const Mat &frame, FrameTelemetryNew *tel, InputEventNew *inp, MoveEventNew *mov,
                                     bool *hp_gauge_p1_visible = nullptr, bool *hp_gauge_p2_visible = nullptr)
    {
        // Normalize (the scan loop already verified !black via skip_black_frame)
        SCANNER_PROF_BEGIN(t_normalize);
        NormalizationResult norm_result = impl->normalizer->normalize(frame, true);
        SCANNER_PROF_END(scanner_profile::Stage::AnalyzeNormalize, t_normalize);
        if (!norm_result.success)
        {
            return false;
        }

        if (norm_result.normalized_frame.empty())
        {
            return false;
        }

        memset(inp, 0, sizeof(InputEventNew));
        inp->frame_number = impl->current_frame;
        inp->player = 1;
        memset(mov, 0, sizeof(MoveEventNew));
        mov->frame_number = impl->current_frame;
        mov->player = 1;

#ifdef SCANNER_DEBUG
        // Debug: Save gauge ROI images using actual detection values (same as detectors use)
        // Every 60 frames only (to avoid saving every frame)
        if (impl->debug_save_roi && impl->current_frame % 60 == 0)
        {
            int top_y = impl->top_y;
            int bottom_y = impl->bottom_y;
            int frame_number = impl->current_frame;

            int gauge_y = top_y + hud_offset::HP_GAUGE_Y;
            int p1_x = hud_offset::TIMER_TOP_X + hud_offset::HP_GAUGE_P1;
            int p2_x = hud_offset::TIMER_TOP_X + hud_offset::HP_GAUGE_P2;
            cv::Size p1_hp_size = impl->hp_gauge_detector->get_p1_gauge_size();
            cv::Size p2_hp_size = impl->hp_gauge_detector->get_p2_gauge_size();
            save_roi_image(norm_result.normalized_frame, out_dir, "hp", "p1", frame_number,
                           p1_x, gauge_y, p1_hp_size.width, p1_hp_size.height);
            save_roi_image(norm_result.normalized_frame, out_dir, "hp", "p2", frame_number,
                           p2_x, gauge_y, p2_hp_size.width, p2_hp_size.height);

            // Drive gauge ROI (same as DriveGaugeDetector::detect)
            gauge_y = top_y + hud_offset::DRIVE_GAUGE_Y;
            int p1_drive_x = hud_offset::TIMER_TOP_X + hud_offset::DRIVE_GAUGE_P1;
            int p2_drive_x = hud_offset::TIMER_TOP_X + hud_offset::DRIVE_GAUGE_P2;
            int drive_w = impl->gauge_detectors_initialized ? impl->drive_gauge_detector->get_gauge_width() : 337;
            int drive_h = impl->gauge_detectors_initialized ? impl->drive_gauge_detector->get_gauge_height() : 22;
            save_roi_image(norm_result.normalized_frame, out_dir, "dg", "p1", frame_number, p1_drive_x, gauge_y, drive_w, drive_h);
            save_roi_image(norm_result.normalized_frame, out_dir, "dg", "p2", frame_number, p2_drive_x, gauge_y, drive_w, drive_h);

            // SA gauge ROI (same coordinates and size as GaugeDetector::detect)
            gauge_y = bottom_y + hud_offset::SA_GAUGE_Y;
            save_roi_image(norm_result.normalized_frame, out_dir, "sa", "p1", frame_number,
                           SA_GAUGE_P1_X, gauge_y, SA_GAUGE_WIDTH, SA_GAUGE_HEIGHT);
            save_roi_image(norm_result.normalized_frame, out_dir, "sa", "p2", frame_number,
                           SA_GAUGE_P2_X, gauge_y, SA_GAUGE_WIDTH, SA_GAUGE_HEIGHT);

            // SA number ROI (same coordinates as SaGaugeDetector::detect)
            gauge_y = bottom_y;
            save_roi_image(norm_result.normalized_frame, out_dir, "sa_num", "p1", frame_number,
                           SA_NUMBER_P1_X, gauge_y, SA_NUMBER_WIDTH, SA_NUMBER_HEIGHT);
            save_roi_image(norm_result.normalized_frame, out_dir, "sa_num", "p2", frame_number,
                           SA_NUMBER_P2_X, gauge_y, SA_NUMBER_WIDTH, SA_NUMBER_HEIGHT);

            cout << "[Debug] Saved gauge ROI images to " << out_dir << " for frame " << frame_number << endl;
        }
#endif
        // Fill telemetry
        memset(tel, 0, sizeof(FrameTelemetryNew));
        tel->frame_number = impl->current_frame;
        tel->round_index = impl->round_index;
        if (impl->round_index != impl->last_telemetry_round)
        {
            tel->hp_reset = 1;
            impl->last_telemetry_round = impl->round_index;
        }

        // Use individual gauge detectors (SA, HP, Drive)
        if (impl->gauge_detectors_initialized && impl->sa_gauge_detector && impl->hp_gauge_detector && impl->drive_gauge_detector)
        {
            // Detect HP gauge
            HpGaugeReading hp_p1, hp_p2;
            SCANNER_PROF_BEGIN(t_hp_detect);
            impl->hp_gauge_detector->detect(norm_result.normalized_frame,
                                            impl->top_y,
                                            hp_p1, hp_p2);
            SCANNER_PROF_END(scanner_profile::Stage::AnalyzeHpDetect, t_hp_detect);
            if (hp_gauge_p1_visible)
                *hp_gauge_p1_visible = hp_p1.gauge_present;
            if (hp_gauge_p2_visible)
                *hp_gauge_p2_visible = hp_p2.gauge_present;
            tel->hp_p1 = hp_p1.value;
            tel->hp_p2 = hp_p2.value;

            // Detect Drive gauge
            DriveGaugeReading dg_p1, dg_p2;
            SCANNER_PROF_BEGIN(t_drive_detect);
            impl->drive_gauge_detector->detect(norm_result.normalized_frame,
                                               impl->current_frame,
                                               impl->top_y,
                                               dg_p1, dg_p2);
            SCANNER_PROF_END(scanner_profile::Stage::AnalyzeDriveDetect, t_drive_detect);
            tel->drive_p1 = dg_p1.total_value;
            tel->drive_p2 = dg_p2.total_value;
            tel->burnout_p1 = dg_p1.burnout ? 1 : 0;
            tel->burnout_p2 = dg_p2.burnout ? 1 : 0;
            tel->drive_low_p1 = dg_p1.drive_low ? 1 : 0;
            tel->drive_low_p2 = dg_p2.drive_low ? 1 : 0;

            // Detect SA gauge
            SaGaugeReading sa_p1, sa_p2;
            SCANNER_PROF_BEGIN(t_sa_detect);
            impl->sa_gauge_detector->detect(norm_result.normalized_frame,
                                            impl->bottom_y,
                                            sa_p1, sa_p2);
            SCANNER_PROF_END(scanner_profile::Stage::AnalyzeSaDetect, t_sa_detect);

            // SA gauge values (0-4, 4=CA)
            tel->sa_p1 = sa_p1.level;
            if (tel->sa_p1 < 0)
                tel->sa_p1 = 0;
            if (tel->sa_p1 > 4)
                tel->sa_p1 = 4;
            tel->sa_p2 = sa_p2.level;
            if (tel->sa_p2 < 0)
                tel->sa_p2 = 0;
            if (tel->sa_p2 > 4)
                tel->sa_p2 = 4;

            // SA gauge bar fill ratio (0.0-1.0)
            tel->sa_bar_p1 = sa_p1.value;
            tel->sa_bar_p2 = sa_p2.value;

            // Remaining time (seconds): timer starts at 99 at the round start frame
            int elapsed_frames = impl->current_frame - impl->round_start_frame;
            if (elapsed_frames < 0)
                elapsed_frames = 0;
            int elapsed_seconds = elapsed_frames / 60;
            int remaining_time = 99 - elapsed_seconds;
            if (remaining_time < 0)
                remaining_time = 0;
            if (remaining_time > 99)
                remaining_time = 99;
            tel->remaining_time_sec = remaining_time;
        }
        else
        {
            tel->drive_p1 = 6.0;
            tel->sa_p1 = 0;
            tel->burnout_p1 = 0;
            tel->drive_low_p1 = 0;
            tel->drive_p2 = 6.0;
            tel->sa_p2 = 0;
            tel->burnout_p2 = 0;
            tel->drive_low_p2 = 0;
            tel->hp_p1 = 1.0;
            tel->hp_p2 = 1.0;
        }

#if 0
        // Input detection
        memset(inp, 0, sizeof(InputEventNew));
        inp->frame_number = impl->current_frame;
        inp->player = 1; // Default to P1
        inp->direction = 0;
        inp->direction_held_frames = 0;
        inp->buttons_pressed = 0;
        inp->input_quality = 0.0f;
        inp->is_modern = 0;

        if (impl->input_tracker_initialized && impl->input_tracker)
        {
            InputSegment seg;
            bool got_segment = false;

            // P1
            for (int row = 0; row < impl->config.rows_visible && !got_segment; row++)
            {
                InputRow row_p1 = impl->input_tracker->read_input_row(frame, row, "P1");
                if (row_p1.valid && impl->input_tracker->build_segment(row_p1, seg))
                {
                    inp->player = 1;
                    inp->frame_number = seg.frame_start;
                    inp->direction = 0; // Would need to parse from seg.directions
                    inp->direction_held_frames = seg.hold_frames;
                    inp->buttons_pressed = 0; // Would need to parse from seg.buttons
                    inp->input_quality = 1.0f;
                    inp->is_modern = (impl->pending_control_type_p1 == "modern") ? 1 : 0;
                    got_segment = true;
                }
            }

            // P2
            if (!got_segment)
            {
                for (int row = 0; row < impl->config.rows_visible && !got_segment; row++)
                {
                    InputRow row_p2 = impl->input_tracker->read_input_row(frame, row, "P2");
                    if (row_p2.valid && impl->input_tracker->build_segment(row_p2, seg))
                    {
                        inp->player = 2;
                        inp->frame_number = seg.frame_start;
                        inp->direction = 0;
                        inp->direction_held_frames = seg.hold_frames;
                        inp->buttons_pressed = 0;
                        inp->input_quality = 1.0f;
                        inp->is_modern = (impl->pending_control_type_p2 == "modern") ? 1 : 0;
                        got_segment = true;
                    }
                }
            }
        }

        // Frame meter detection
        memset(mov, 0, sizeof(MoveEventNew));
        mov->frame_number = impl->current_frame;
        mov->player = 1;
        mov->startup_frames = 0;
        mov->active_frames = 0;
        mov->recovery_frames = 0;
        mov->advantage_on_block = 0;
        mov->advantage_on_hit = 0;
        mov->move_type = 0;
        mov->confidence = 0.0f;

        if (impl->frame_meter_detector_initialized && impl->frame_meter_detector)
        {
            FrameMeterReading fm = impl->frame_meter_detector->detect(norm_result.normalized_frame, impl->current_frame);
            if (fm.detected)
            {
                mov->startup_frames = fm.startup_frames;
                mov->active_frames = fm.active_frames;
                mov->recovery_frames = fm.recovery_frames;
                mov->advantage_on_block = fm.advantage;
                mov->advantage_on_hit = fm.advantage;
                mov->move_type = 1; // Special
                mov->confidence = fm.confidence;
                tel->frame_meter_detected = 1;
            }
        }
#endif
        return true;
    }

    // Read the round-win pip area beside the timer. Each player has a dark
    // unlit pip that is replaced by a colored emblem once a round is won.
    // Used on FIGHT logo frames to resolve a deferred KO winner when the HP
    // gauges were hidden by a KO cinematic.
    static bool read_round_win_pip_lit(const Mat &frame, int x0, int x1, int top_y)
    {
        if (frame.empty() || frame.type() != CV_8UC3)
            return false;
        int y0 = std::max(0, top_y - 16);
        int y1 = std::min(frame.rows, top_y + 12);
        int xa = std::max(0, x0);
        int xb = std::min(frame.cols, x1);
        if (xb <= xa || y1 <= y0)
            return false;

        int colorful = 0;
        int total = 0;
        for (int y = y0; y < y1; ++y)
        {
            const Vec3b *row = frame.ptr<Vec3b>(y);
            for (int x = xa; x < xb; ++x)
            {
                int b = row[x][0], g = row[x][1], r = row[x][2];
                int mx = std::max(r, std::max(g, b));
                int mn = std::min(r, std::min(g, b));
                if (mx - mn > 60)
                    ++colorful;
                ++total;
            }
        }
        return total > 0 && static_cast<double>(colorful) / total > 0.12;
    }

    static void read_round_win_pips(const Mat &frame, int top_y, int &p1_wins, int &p2_wins)
    {
        p1_wins = read_round_win_pip_lit(frame, 786, 850, top_y) ? 1 : 0;
        p2_wins = read_round_win_pip_lit(frame, 1068, 1130, top_y) ? 1 : 0;
    }

    // ===== New API Functions =====

    SCANNER_API ScannerHandle scanner_open(const char *video_path, const ScanConfig *config)
    {
        try
        {
            if (!video_path)
            {
                g_last_error = "video_path is null";
                return nullptr;
            }

            auto *impl = new ScannerImpl();

            // Parse config JSON if provided
            if (config && config->config_json)
            {
                impl->parse_config_json(config->config_json);
            }

            // Copy max_frames from config
            if (config)
            {
                impl->config.max_frames = config->max_frames;
            }

            if (!impl->open_video(video_path, config))
            {
                g_last_error = impl->last_error;
                delete impl;
                return nullptr;
            }

            // Find fight.png and seek to it
            SCANNER_PROF_RESET();
            SCANNER_PROF_BEGIN(t_find_fight);
            const bool find_fight_ok = find_fight_frame(impl);
            SCANNER_PROF_END(scanner_profile::Stage::OpenFindFight, t_find_fight);
            if (!find_fight_ok)
            {
                g_last_error = impl->last_error;
                delete impl;
                return nullptr;
            }

            return impl;
        }
        catch (const std::exception &e)
        {
            g_last_error = std::string("Exception in scanner_open: ") + e.what();
            return nullptr;
        }
        catch (...)
        {
            g_last_error = "Unknown exception in scanner_open";
            return nullptr;
        }
    }

    SCANNER_API int scanner_get_total_frames(ScannerHandle h)
    {
        if (!h)
        {
            g_last_error = "Invalid handle";
            return -1;
        }
        auto *impl = static_cast<ScannerImpl *>(h);
        return impl->total_frames;
    }

    SCANNER_API void scanner_close(ScannerHandle h)
    {
        if (h)
        {
            auto *impl = static_cast<ScannerImpl *>(h);
            delete impl;
        }
    }

    SCANNER_API int scanner_scan(ScannerHandle h, const ScanHandlers *handlers)
    {
        try
        {
            if (!h || !handlers)
            {
                g_last_error = "Invalid handle or handlers";
                return -1;
            }

            auto *impl = static_cast<ScannerImpl *>(h);
            impl->scan_handlers = const_cast<ScanHandlers *>(handlers);
            impl->scan_ctx = handlers->ctx;
            SCANNER_PROF_GUARD();

            if (!impl->round_flow)
            {
                impl->round_flow = make_unique<RoundFlowController>(make_round_flow_config(impl->config));
            }

            // Calibration runs once, before the main scan loop. The capture is
            // positioned on the next unread frame after calibration finishes.
            if (!impl->calibration_done)
            {
                if (!run_calibration_loop(impl))
                {
                    if (handlers->on_error)
                    {
                        handlers->on_error(g_last_error.c_str(), impl->scan_ctx);
                    }
                    return -1;
                }

                impl->round_start_frame = impl->current_calibration_result.round_start_frame;
                impl->round_flow->start_first_round(impl->round_start_frame);
                impl->round_index = 1;

                if (handlers->on_round_start)
                {
                    handlers->on_round_start(impl->round_index, &impl->current_calibration_result, impl->scan_ctx);
                }
            }
            else if (impl->round_flow->round_index() == 0)
            {
                impl->round_flow->start_first_round(impl->round_start_frame);
                impl->round_index = 1;
                if (handlers->on_round_start)
                {
                    handlers->on_round_start(impl->round_index, &impl->current_calibration_result, impl->scan_ctx);
                }
            }

            // The last read frame is already consumed, so the next frame index
            // matches the decode position.
            int start_frame = impl->current_frame + 1;
            Mat frame;
            FrameTelemetryNew tel;
            InputEventNew inp;
            MoveEventNew mov;

            // Per-round diagnostics (logged once) and last detected round-end logo frame.
            int hp_gate_first_frame = -1;
            int time_gate_first_frame = -1;
            int last_round_end_logo_frame = -1;

            auto handle_event = [&](const RoundFlowEvent &ev) -> bool
            {
                if (ev.type == RoundFlowEventType::RoundStarted)
                {
                    impl->round_index = ev.round_index;
                    impl->round_start_frame = ev.round_start_frame;
                    hp_gate_first_frame = -1;
                    time_gate_first_frame = -1;
                    last_round_end_logo_frame = -1;
                    reset_round_detectors(impl);
                    impl->current_calibration_result.round_start_frame = ev.round_start_frame;
                    cout << "[Scanner] Round " << ev.round_index
                         << " started at frame " << ev.round_start_frame << endl;
                    if (handlers->on_round_start)
                    {
                        handlers->on_round_start(ev.round_index, &impl->current_calibration_result, impl->scan_ctx);
                    }
                }
                else if (ev.type == RoundFlowEventType::RoundEnded)
                {
                    impl->current_round_result = ev.round;
                    cout << "[Scanner] Round " << ev.round_index
                         << " ended at frame " << ev.round.round_end_frame
                         << " winner=P" << ev.round.winner
                         << " reason=" << ev.round.end_reason
                         << " HP=(" << ev.round.final_hp_p1 << "," << ev.round.final_hp_p2 << ")" << endl;
                    if (handlers->on_round_end)
                    {
                        handlers->on_round_end(ev.round_index, &impl->current_round_result, impl->scan_ctx);
                    }
                }
                else if (ev.type == RoundFlowEventType::MatchEnded)
                {
                    impl->current_match_result = ev.match;
                    cout << "[Scanner] Match ended at frame " << impl->current_frame
                         << ": rounds=" << ev.match.total_rounds
                         << " score=" << ev.match.p1_wins << "-" << ev.match.p2_wins
                         << " winner=P" << ev.match.match_winner << endl;
                    if (handlers->on_match_end)
                    {
                        handlers->on_match_end(&impl->current_match_result, impl->scan_ctx);
                    }
                    return true;
                }
                return false;
            };

            // Main loop: finite guarantee via total_frames
            int max_frame = impl->total_frames;
            if (impl->config.max_frames > 0)
            {
                max_frame = std::min(impl->config.max_frames, impl->total_frames);
            }
            cout << "[Scanner] scanner_scan starting from frame " << start_frame << " to " << max_frame << " of " << impl->total_frames << endl;

            bool match_finished = false;
            int discard_until = -1;
            {
                struct PrefetchScope
                {
                    VideoReader &reader;
                    explicit PrefetchScope(VideoReader &r) : reader(r) { reader.start_prefetch(); }
                    ~PrefetchScope() { reader.stop_prefetch(); }
                } prefetch_scope(impl->cap);
                for (int frame_idx = start_frame; frame_idx < max_frame; frame_idx++)
                {
                if (discard_until >= 0)
                {
                    if (frame_idx < discard_until)
                    {
                        SCANNER_PROF_BEGIN(t_discard);
                        const bool discard_ok = impl->cap.read(frame);
                        SCANNER_PROF_END(scanner_profile::Stage::ScanDiscard, t_discard);
                        if (!discard_ok || frame.empty())
                        {
                            cout << "[Scanner] End of video at frame " << frame_idx << endl;
                            break;
                        }
                        continue;
                    }
                    discard_until = -1;
                }

                SCANNER_PROF_BEGIN(t_read);
                const bool read_ok = impl->cap.read(frame);
                SCANNER_PROF_END(scanner_profile::Stage::ScanRead, t_read);
                if (!read_ok || frame.empty())
                {
                    cout << "[Scanner] End of video at frame " << frame_idx << endl;
                    break;
                }

                impl->current_frame = frame_idx;

                SCANNER_PROF_BEGIN(t_skip_black);
                bool black = impl->skip_black_frame(frame);
                SCANNER_PROF_END(scanner_profile::Stage::ScanSkipBlack, t_skip_black);
                RoundSignals signals;
                signals.black_frame = black;

                bool analyzed = false;
                bool hp_p1_visible = false;
                bool hp_p2_visible = false;
                if (!black && impl->round_flow->wants_frame_analysis(frame_idx))
                {
                    SCANNER_PROF_BEGIN(t_analyze);
                    const bool analyze_ok = analyze_battle_frame(impl, frame, &tel, &inp, &mov, &hp_p1_visible, &hp_p2_visible);
                    SCANNER_PROF_END(scanner_profile::Stage::ScanAnalyzeFrame, t_analyze);
                    if (analyze_ok)
                    {
                        analyzed = true;
                        signals.analyzed = true;
                        signals.hp_p1 = tel.hp_p1;
                        signals.hp_p2 = tel.hp_p2;
                        signals.drive_p1 = tel.drive_p1;
                        signals.drive_p2 = tel.drive_p2;
                        signals.sa_p1 = tel.sa_p1;
                        signals.sa_p2 = tel.sa_p2;
                        signals.remaining_time_sec = tel.remaining_time_sec;
                        signals.hp_gauge_p1_visible = hp_p1_visible;
                        signals.hp_gauge_p2_visible = hp_p2_visible;
                    }
                }

                if (!black)
                {
                    RoundFlowController::State state = impl->round_flow->state();
                    if (state == RoundFlowController::State::RoundActive)
                    {
                        if (analyzed)
                        {
                            // Only search KO / TIME OVER once a player's raw HP
                            // drops to 0.3 or below, or elapsed time reaches 95 seconds.
                            constexpr double kKoGateHpThreshold = 0.3;
                            const bool hp_gate = (tel.hp_p1 <= kKoGateHpThreshold || tel.hp_p2 <= kKoGateHpThreshold);
                            const bool time_gate = (tel.remaining_time_sec <= 4);
                            if (hp_gate && hp_gate_first_frame < 0)
                            {
                                hp_gate_first_frame = frame_idx;
                                cout << "[Scanner] Round " << impl->round_index
                                     << " HP gate first satisfied at frame " << frame_idx
                                     << " (HP=" << tel.hp_p1 << "," << tel.hp_p2 << ")" << endl;
                            }
                            if (time_gate && time_gate_first_frame < 0)
                            {
                                time_gate_first_frame = frame_idx;
                                int elapsed_sec = std::max(0, frame_idx - impl->round_start_frame) / 60;
                                cout << "[Scanner] Round " << impl->round_index
                                     << " time gate first satisfied at frame " << frame_idx
                                     << " (elapsed=" << elapsed_sec << "s, remaining=" << tel.remaining_time_sec << "s)" << endl;
                            }
                            if (hp_gate || time_gate)
                            {
                                SCANNER_PROF_BEGIN(t_end_logo);
                                RoundLogo end_logo = impl->detect_round_end_logo(frame);
                                SCANNER_PROF_END(scanner_profile::Stage::ScanDetectRoundEndLogo, t_end_logo);
                                signals.ko_logo = (end_logo == RoundLogo::Ko);
                                signals.time_over_logo = (end_logo == RoundLogo::TimeOver);
                                if (signals.ko_logo || signals.time_over_logo)
                                {
                                    if (last_round_end_logo_frame < 0)
                                        last_round_end_logo_frame = frame_idx;
                                    cout << "[Scanner] round end logo detected at frame " << frame_idx
                                         << " (logo=" << kRoundLogoNames[round_logo_index(end_logo)]
                                         << ", round=" << impl->round_index << ")" << endl;
                                }
                            }
                        }
                    }
                    else if (state == RoundFlowController::State::WaitFight)
                    {
                        SCANNER_PROF_BEGIN(t_fight_logo);
                        signals.fight_logo = impl->detect_fight_logo_fast(frame);
                        SCANNER_PROF_END(scanner_profile::Stage::ScanDetectFightLogoFast, t_fight_logo);
                        if (signals.fight_logo)
                        {
                            cout << "[Scanner] FIGHT logo detected at frame " << frame_idx
                                 << " (diff_from_round_end="
                                 << (last_round_end_logo_frame >= 0 ? frame_idx - last_round_end_logo_frame : -1)
                                 << ")" << endl;
                            read_round_win_pips(frame, impl->top_y, signals.p1_round_wins, signals.p2_round_wins);
                        }
                    }
                    else if (state == RoundFlowController::State::PostRound)
                    {
                        const int diff_from_round_end =
                            (last_round_end_logo_frame >= 0) ? (frame_idx - last_round_end_logo_frame) : -1;

                        if (impl->round_flow->wants_wins_search(frame_idx))
                        {
                            constexpr double kMatchEndLogoThreshold = 0.60;
                            SCANNER_PROF_BEGIN(t_match_end_logo);
                            double score = impl->detect_match_end_logo(frame);
                            SCANNER_PROF_END(scanner_profile::Stage::ScanDetectMatchEndLogo, t_match_end_logo);
                            signals.wins_logo = score > kMatchEndLogoThreshold;
                        }

                        if (impl->round_flow->wants_round_logo_search(frame_idx))
                        {
                            SCANNER_PROF_BEGIN(t_round_start_logo);
                            RoundLogo round_logo = impl->detect_round_start_logo(frame);
                            SCANNER_PROF_END(scanner_profile::Stage::ScanDetectRoundStartLogo, t_round_start_logo);
                            signals.round_logo = (round_logo == RoundLogo::Round);
                            signals.final_round_logo = (round_logo == RoundLogo::FinalRound);
                            if (signals.round_logo || signals.final_round_logo)
                            {
                                cout << "[Scanner] Round logo detected at frame " << frame_idx
                                     << " (logo=" << kRoundLogoNames[round_logo_index(round_logo)]
                                     << ", diff_from_round_end=" << diff_from_round_end << ")" << endl;
                            }
                        }
                    }
                }

                if (analyzed && handlers->on_frame)
                {
                    SCANNER_PROF_BEGIN(t_on_frame);
                    handlers->on_frame(&tel, &inp, &mov, impl->scan_ctx);
                    SCANNER_PROF_END(scanner_profile::Stage::ScanOnFrameCallback, t_on_frame);
                }

                const RoundFlowController::State state_before_update = impl->round_flow->state();
                SCANNER_PROF_BEGIN(t_flow_update);
                RoundFlowEvent ev = impl->round_flow->update(frame_idx, signals);
                SCANNER_PROF_END(scanner_profile::Stage::ScanRoundFlowUpdate, t_flow_update);
                while (ev.type != RoundFlowEventType::None)
                {
                    if (handle_event(ev))
                    {
                        match_finished = true;
                        break;
                    }
                    if (!impl->round_flow->has_pending_event())
                    {
                        break;
                    }
                    ev = impl->round_flow->pop_event();
                }

                if (match_finished)
                {
                    break;
                }

                // Round ended: skip the fixed delay before searching wins /
                // next-round logos. Search starts at the earlier of the two
                // measured offsets (wins offset by default).
                if (state_before_update == RoundFlowController::State::RoundActive &&
                    impl->round_flow->state() == RoundFlowController::State::PostRound)
                {
                    int skip = std::max(0, std::min(impl->config.ko_to_wins_delay_frames,
                                                     impl->config.ko_to_round_logo_delay_frames));
                    int target = frame_idx + skip;
                    if (skip > 0 && target < max_frame)
                    {
                        discard_until = target;
                        cout << "[Scanner] PostRound: skip to frame " << target
                             << " (round_end=" << frame_idx << " + " << skip << ")" << endl;
                    }
                }
            }
            }

            if (!match_finished && !impl->round_flow->match_ended() && impl->round_flow->round_index() > 0)
            {
                RoundFlowEvent ev = impl->round_flow->finalize_match(impl->current_frame);
                while (ev.type != RoundFlowEventType::None)
                {
                    if (handle_event(ev))
                    {
                        match_finished = true;
                        break;
                    }
                    if (!impl->round_flow->has_pending_event())
                        break;
                    ev = impl->round_flow->pop_event();
                }
            }

            cout << "[Scanner] scanner_scan completed normally" << endl;
            return 0;
        }
        catch (const std::exception &e)
        {
            g_last_error = std::string("Exception in scanner_scan: ") + e.what();
            cout << "[Scanner] Exception: " << g_last_error << endl;
            return -1;
        }
        catch (...)
        {
            g_last_error = "Unknown exception in scanner_scan";
            cout << "[Scanner] Unknown exception in scanner_scan" << endl;
            return -1;
        }
    }

} // extern "C"