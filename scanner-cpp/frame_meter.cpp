#include "frame_meter.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

namespace sf6
{

    namespace
    {
        struct PaletteEntry
        {
            int r, g, b;
            FmState state;
            bool bright;
        };

        // Measured pixel colours (1920x1080 normalized frames).
        // Bright = current timeline, dim = older sequence left as background.
        const PaletteEntry kPalette[] = {
            {0, 175, 140, FmState::Startup, true},
            {0, 123, 98, FmState::Startup, false},
            {197, 35, 88, FmState::Active, true},
            {139, 21, 64, FmState::Active, false},
            {0, 102, 184, FmState::Recovery, true},
            {0, 71, 131, FmState::Recovery, false},
            {253, 247, 39, FmState::PostDamageBlockRecovery, true},
            {180, 175, 25, FmState::PostDamageBlockRecovery, false},
            {56, 246, 250, FmState::OtherRecovery, true},
            {37, 176, 176, FmState::OtherRecovery, true},
            {194, 117, 0, FmState::Other, false},
            {129, 121, 36, FmState::Other, false},
        };

        inline int color_dist2(int r1, int g1, int b1, int r2, int g2, int b2)
        {
            const int dr = r1 - r2, dg = g1 - g2, db = b1 - b2;
            return dr * dr + dg * dg + db * db;
        }

        constexpr uint8_t kLutWhite = 12;
        constexpr uint8_t kLutIgnore = 13;
        constexpr uint8_t kLutUnset = 255;

        uint8_t classify_rgb_palette(int r, int g, int b)
        {
            const int mx = std::max(r, std::max(g, b));
            const int mn = std::min(r, std::min(g, b));
            if (mx > 150 && mn > 140)
                return kLutWhite;
            if (mx < 45)
                return kLutIgnore;
            int bestIdx = -1;
            int bestD = 6000;
            const int n = static_cast<int>(sizeof(kPalette) / sizeof(kPalette[0]));
            for (int i = 0; i < n; ++i)
            {
                const PaletteEntry &p = kPalette[i];
                const int d = color_dist2(r, g, b, p.r, p.g, p.b);
                if (d < bestD)
                {
                    bestD = d;
                    bestIdx = i;
                }
            }
            return bestIdx >= 0 ? static_cast<uint8_t>(bestIdx) : kLutIgnore;
        }

        std::vector<uint8_t> &palette_lut()
        {
            static std::vector<uint8_t> lut(1u << 24, kLutUnset);
            return lut;
        }

        struct CellVote
        {
            int votes = 0;
            FmState state = FmState::Empty;
            bool bright = false;
            int white = 0;
            int colored = 0;
        };

        CellVote classify_cell(const Mat &frame, int x0, int y0)
        {
            // Majority over the whole cell rect; glyph pixels (white / black
            // outline) do not match any palette entry and are ignored.
            int counts[32] = {0};
            CellVote best;
            std::vector<uint8_t> &lut = palette_lut();

            for (int y = y0; y < y0 + FM_BAR_H; ++y)
            {
                const Vec3b *row = frame.ptr<Vec3b>(y);
                for (int x = x0; x < x0 + FM_CELL_W; ++x)
                {
                    const int b = row[x][0], g = row[x][1], r = row[x][2];
                    const uint32_t key = (static_cast<uint32_t>(r) << 16) |
                                         (static_cast<uint32_t>(g) << 8) |
                                         static_cast<uint32_t>(b);
                    uint8_t code = lut[key];
                    if (code == kLutUnset)
                    {
                        code = classify_rgb_palette(r, g, b);
                        lut[key] = code;
                    }
                    if (code == kLutWhite)
                    {
                        best.white++;
                    }
                    else if (code < kLutWhite)
                    {
                        counts[code]++;
                        best.colored++;
                    }
                }
            }

            const int n = static_cast<int>(sizeof(kPalette) / sizeof(kPalette[0]));
            int bestVotes = 0;
            int bestIdx = -1;
            for (int i = 0; i < n; ++i)
            {
                if (counts[i] > bestVotes)
                {
                    bestVotes = counts[i];
                    bestIdx = i;
                }
            }

            // Require a reasonable majority; noise from the bar background
            // should not turn an empty cell into a state.
            if (bestIdx >= 0 && bestVotes >= 10)
            {
                best.votes = bestVotes;
                best.state = kPalette[bestIdx].state;
                best.bright = kPalette[bestIdx].bright;
            }
            return best;
        }

        FrameMeterBar read_bar(const Mat &frame, int y0)
        {
            FrameMeterBar bar;
            CellVote votes[FM_CELL_COUNT];

            for (int k = 0; k < FM_CELL_COUNT; ++k)
            {
                const int x0 = (FM_CELL_X0 - FM_CELL_W / 2) + FM_CELL_PITCH * k;
                votes[k] = classify_cell(frame, x0, y0);
            }

            // Fill digit cells: digits are drawn at the end of a block over a
            // dimmed background with white glyph pixels. If the left neighbour
            // is a bright block and this cell contains glyph pixels (and is
            // either empty or the same state), it belongs to that block.
            for (int k = 1; k < FM_CELL_COUNT; ++k)
            {
                const CellVote &left = votes[k - 1];
                if (votes[k].white >= 2 && left.state != FmState::Empty && left.bright &&
                    (votes[k].state == FmState::Empty || votes[k].state == left.state))
                {
                    votes[k].state = left.state;
                    votes[k].bright = true;
                }
            }
            // Also bridge a one-cell empty hole between two identical bright blocks.
            for (int k = 1; k + 1 < FM_CELL_COUNT; ++k)
            {
                if (votes[k].state == FmState::Empty)
                {
                    const CellVote &l = votes[k - 1];
                    const CellVote &r = votes[k + 1];
                    if (l.state != FmState::Empty && l.state == r.state && l.bright == r.bright)
                    {
                        votes[k].state = l.state;
                        votes[k].bright = l.bright;
                    }
                }
            }

            int colored = 0;
            for (int k = 0; k < FM_CELL_COUNT; ++k)
            {
                if (votes[k].state != FmState::Empty)
                {
                    bar.cells[k] = fm_make_cell(votes[k].state, votes[k].bright);
                    colored++;
                }
                else
                {
                    bar.cells[k] = 0;
                }
            }

            // A visible bar has more than a couple of painted cells. Guards
            // against stray coloured HUD pixels on menus / finishers.
            bar.visible = colored >= 3;
            return bar;
        }
    } // namespace

    const char *fm_state_name(FmState s)
    {
        switch (s)
        {
        case FmState::Startup:
            return "startup";
        case FmState::Active:
            return "active";
        case FmState::Recovery:
            return "recovery";
        case FmState::PostDamageBlockRecovery:
            return "post_damage_block_recovery";
        case FmState::OtherRecovery:
            return "other_recovery";
        case FmState::Parry:
            return "parry";
        case FmState::Invincible:
            return "invincible";
        case FmState::Other:
            return "other";
        case FmState::Unknown:
            return "unknown";
        case FmState::Empty:
        default:
            return "none";
        }
    }

    const char *fm_state_letter(FmState s)
    {
        switch (s)
        {
        case FmState::Startup:
            return "G";
        case FmState::Active:
            return "A";
        case FmState::Recovery:
            return "R";
        case FmState::PostDamageBlockRecovery:
            return "Y";
        case FmState::OtherRecovery:
            return "C";
        case FmState::Parry:
            return "P";
        case FmState::Invincible:
            return "I";
        case FmState::Other:
            return "O";
        default:
            return "?";
        }
    }

    vector<MeterRun> fm_extract_runs(const FrameMeterBar &bar, bool bright_only)
    {
        vector<MeterRun> runs;
        int k = 0;
        while (k < FM_CELL_COUNT)
        {
            const uint8_t code = bar.cells[k];
            const FmState st = fm_cell_state(code);
            const bool br = fm_cell_bright(code);
            if (st == FmState::Empty || st == FmState::Unknown || (bright_only && !br))
            {
                ++k;
                continue;
            }
            const int start = k;
            while (k < FM_CELL_COUNT)
            {
                const uint8_t c2 = bar.cells[k];
                if (fm_cell_state(c2) != st || fm_cell_bright(c2) != br)
                    break;
                ++k;
            }
            runs.push_back(MeterRun{st, start, k - start, br});
        }
        return runs;
    }

    string fm_runs_to_string(const vector<MeterRun> &runs)
    {
        string out;
        for (size_t i = 0; i < runs.size(); ++i)
        {
            if (i > 0)
                out += " ";
            out += fm_state_letter(runs[i].state);
            out += to_string(runs[i].length);
        }
        return out;
    }

    FrameMeterDetector::FrameMeterDetector() {}
    FrameMeterDetector::~FrameMeterDetector() {}

    void FrameMeterDetector::set_config(const FrameMeterConfig &cfg)
    {
        config_ = cfg;
    }

    bool FrameMeterDetector::read_bars(const Mat &normalized_frame, FrameMeterBars &out) const
    {
        out = FrameMeterBars{};
        if (normalized_frame.empty() || normalized_frame.type() != CV_8UC3)
            return false;
        const int neededRows = FM_P2_BAR_Y + FM_BAR_H;
        const int neededCols = FM_CELL_X0 - FM_CELL_W / 2 + FM_CELL_PITCH * (FM_CELL_COUNT - 1) + FM_CELL_W;
        if (normalized_frame.rows < neededRows || normalized_frame.cols < neededCols)
            return false;

        out.p1 = read_bar(normalized_frame, FM_P1_BAR_Y);
        out.p2 = read_bar(normalized_frame, FM_P2_BAR_Y);
        out.visible = out.p1.visible || out.p2.visible;
        return out.visible;
    }

    FrameMeterReading FrameMeterDetector::detect(const Mat &frame, int /*frame_index*/)
    {
        FrameMeterBars bars;
        if (!read_bars(frame, bars))
            return FrameMeterReading{};
        return detect(bars);
    }

    FrameMeterReading FrameMeterDetector::detect(const FrameMeterBars &bars) const
    {
        FrameMeterReading r;
        if (!bars.visible)
            return r;

        const auto runs = fm_extract_runs(bars.p1, true);
        if (runs.empty())
            return r;

        // Derive the currently displayed move phases from the visible bright
        // runs (compatibility only; new code uses FrameMeterTracker).
        int startup = 0, active = 0, recovery = 0;
        for (const auto &run : runs)
        {
            if (run.state == FmState::Startup)
                startup = run.length + 1;
            else if (run.state == FmState::Active)
                active += run.length;
            else if (run.state == FmState::Recovery)
                recovery += run.length;
        }
        r.detected = startup > 0 || active > 0 || recovery > 0;
        r.startup_frames = startup;
        r.active_frames = active;
        r.recovery_frames = recovery;
        r.confidence = r.detected ? 1.0 : 0.0;
        return r;
    }

} // namespace sf6
