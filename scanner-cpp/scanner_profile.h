#ifndef SCANNER_PROFILE_H
#define SCANNER_PROFILE_H

// Stage-level profiling, enabled only when the build defines SCANNER_PROFILE
// (e.g. -DSCANNER_PROFILE). Without it, the instrumentation macros below
// expand to no-ops and scanner behavior is unchanged.
#ifdef SCANNER_PROFILE
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>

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
    AnalyzeFrameMeterBars,
    AnalyzeFrameMeterLegacyDetect,
    AnalyzeAttackPanel,
    AnalyzeInputTracker,
    ScanOnFrameCallback,
    ScanRoundFlowUpdate,
    ScanDetectRoundEndLogo,
    ScanDetectFightLogoFast,
    ScanDetectMatchEndLogo,
    ScanDetectRoundStartLogo,
    // Detailed input tracker breakdown.
    InputReadRowP1,
    InputReadRowP2,
    InputCounter,
    InputDirections,
    InputButtons,
    InputCounterPrep,
    InputCounterTemplates,
    InputCounterMatch,
    InputDirPrep,
    InputDirMatch,
    InputButtonMatchLoop,
    // Detailed attack panel breakdown.
    AttackPanelGray,
    AttackPanelP1Damage,
    AttackPanelP2Damage,
    AttackPanelP1Combo,
    AttackPanelP2Combo,
    AttackPanelDigitLoop,
    AttackPanelCluster,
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
            "  analyze.frame_meter.read_bars",
            "  analyze.frame_meter.legacy_detect",
            "  analyze.attack_panel.read",
            "  analyze.input_tracker.update (incl. below)",
            "scan.on_frame_callback",
            "scan.round_flow.update",
            "scan.detect_round_end_logo",
            "scan.detect_fight_logo_fast",
            "scan.detect_match_end_logo",
            "scan.detect_round_start_logo",
            "    input.read_row (P1)",
            "    input.read_row (P2)",
            "    input.counter (incl. below)",
            "    input.directions (incl. below)",
            "    input.buttons (incl. below)",
            "      input.counter.prep",
            "      input.counter.template_prep",
            "      input.counter.digit_match",
            "      input.directions.prep",
            "      input.directions.match",
            "      input.buttons.match_loop",
            "  attack_panel.gray_roi",
            "  attack_panel.p1_damage",
            "  attack_panel.p2_damage",
            "  attack_panel.p1_combo",
            "  attack_panel.p2_combo",
            "    attack_panel.digit_match_loop (all ROIs)",
            "    attack_panel.cluster (all ROIs)",
        };

        const double total_ms = static_cast<double>(stages_[Total].ns) / 1e6;
        std::cout << "[Profile] Stage timing summary (SCANNER_PROFILE build)" << std::endl;
        std::cout << "[Profile] " << std::left << std::setw(48) << "stage" << std::right
                  << std::setw(14) << "total ms" << std::setw(10) << "calls"
                  << std::setw(14) << "avg us/call" << std::setw(10) << "of total" << std::endl;
        for (size_t i = 0; i < StageCount; ++i)
        {
            const StageStats &s = stages_[i];
            const double ms = static_cast<double>(s.ns) / 1e6;
            const double avg_us = s.calls > 0 ? (static_cast<double>(s.ns) / 1000.0 / static_cast<double>(s.calls)) : 0.0;
            const double pct = total_ms > 0.0 ? (ms / total_ms * 100.0) : 0.0;
            std::cout << "[Profile] " << std::left << std::setw(48) << kNames[i] << std::right << std::fixed << std::setprecision(2)
                      << std::setw(14) << ms << std::setw(10) << s.calls << std::setw(14) << avg_us
                      << std::setw(9) << pct << "%" << std::endl;
        }
        std::cout << std::defaultfloat << std::setprecision(6);
        std::cout << "[Profile] Note: analyze.* stages are nested inside analyze_battle_frame; other stages are disjoint." << std::endl;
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

#endif // SCANNER_PROFILE_H
