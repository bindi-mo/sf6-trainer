#ifndef FRAME_METER_H
#define FRAME_METER_H

#include "scanner_api.h"
#include <opencv2/core.hpp>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace st6
{

    // Frame meter geometry measured from 1920x1080 footage.
    // 80 cells, 15 px pitch, first cell starts at x=360.
    constexpr int FM_CELL_COUNT = 80;
    constexpr int FM_CELL_X0 = 366;    // centre of cell 0
    constexpr int FM_CELL_PITCH = 15;
    constexpr int FM_CELL_W = 13;
    constexpr int FM_BAR_H = 22;
    constexpr int FM_P1_BAR_Y = 804;   // top row of P1 bar fill
    constexpr int FM_P2_BAR_Y = 844;   // top row of P2 bar fill

    // Cell state (low nibble of encoded cell byte).
    enum class FmState : uint8_t
    {
        Empty = 0,
        Startup = 1,       // bright/dim green
        Active = 2,        // bright/dim magenta
        Recovery = 3,      // bright/dim blue
        PostDamageBlockRecovery = 4, // bright/dim yellow = post-damage/block recovery (cannot act)
        OtherRecovery = 5, // cyan/teal non-counter recovery (jump etc.)
        Parry = 6,
        Invincible = 7,
        Other = 8,
        Unknown = 9
    };

    // Encoded cell: bits 0-3 = FmState, bit 4 = bright (current timeline).
    inline FmState fm_cell_state(uint8_t code) { return static_cast<FmState>(code & 0x0F); }
    inline bool fm_cell_bright(uint8_t code) { return (code & 0x10) != 0; }
    inline uint8_t fm_make_cell(FmState s, bool bright)
    {
        return static_cast<uint8_t>(static_cast<uint8_t>(s) | (bright ? 0x10 : 0x00));
    }
    const char *fm_state_name(FmState s);
    const char *fm_state_letter(FmState s);

    struct FrameMeterBar
    {
        std::array<uint8_t, FM_CELL_COUNT> cells{};
        bool visible = false;
    };

    struct FrameMeterBars
    {
        FrameMeterBar p1;
        FrameMeterBar p2;
        bool visible = false;
    };

    // Center attack-data panel ("Damage" / "Combo Damage" rows).
    // -1 means unreadable / not present.
    struct PanelData
    {
        bool available = false;
        int p1_damage = -1;
        int p2_damage = -1;
        int p1_combo = -1;
        int p2_combo = -1;
    };

    struct MeterRun
    {
        FmState state = FmState::Empty;
        int start = 0;   // cell index (0..79)
        int length = 0;  // cells
        bool bright = true;
    };

    // Extract consecutive runs. By default only bright (current timeline) cells.
    std::vector<MeterRun> fm_extract_runs(const FrameMeterBar &bar, bool bright_only = true);

    // Compact text form, e.g. "G3M3R7" (letters: G/A/R/S/C/P/I/O).
    std::string fm_runs_to_string(const std::vector<MeterRun> &runs);

    // Legacy structures kept so existing includes keep compiling.
    struct FrameMeterReading
    {
        int startup_frames = 0;
        int active_frames = 0;
        int recovery_frames = 0;
        int advantage = 0;
        double confidence = 0.0;
        bool detected = false;
    };

    struct FrameMeterConfig
    {
        int latch_frames = 3;
        double threshold = 0.90;
        int roi_y_start = 804;
        int roi_y_end = 866;
    };

    // Frame meter bar reader (no digit templates needed).
    class FrameMeterDetector
    {
    public:
        FrameMeterDetector();
        ~FrameMeterDetector();

        void set_config(const FrameMeterConfig &cfg);
        void set_template_pack_path(const std::string &path);
        void init_templates();
        void reset() {}

        // Read both player bars from a normalized 1920x1080 BGR frame.
        bool read_bars(const cv::Mat &normalized_frame, FrameMeterBars &out) const;

        // Read the center attack-data panel (damage / combo damage numbers).
        bool read_panel(const cv::Mat &normalized_frame, PanelData &out) const;

        // Compatibility wrapper: returns a reading derived from the rightmost
        // bright block of P1's bar (no latch / no digit OCR).
        FrameMeterReading detect(const cv::Mat &frame, int frame_index);

    private:
        FrameMeterConfig config_;
        std::string template_pack_path_;
        std::array<cv::Mat, 10> digit_templates_;
        bool templates_loaded_ = false;

        bool read_number(const cv::Mat &gray, int x0, int x1, int y0, int y1, int &value) const;
    };

} // namespace st6

#endif // FRAME_METER_H
