#include "frame_meter.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

namespace st6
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

            for (int y = y0; y < y0 + FM_BAR_H; ++y)
            {
                const Vec3b *row = frame.ptr<Vec3b>(y);
                for (int x = x0; x < x0 + FM_CELL_W; ++x)
                {
                    const int b = row[x][0], g = row[x][1], r = row[x][2];
                    const int mx = std::max(r, std::max(g, b));
                    const int mn = std::min(r, std::min(g, b));
                    if (mx > 150 && mn > 140)
                    {
                        best.white++;
                        continue; // white digit glyph
                    }
                    if (mx < 45)
                        continue; // dark border / empty background

                    int bestIdx = -1;
                    int bestD = 6000; // squared distance threshold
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
                    if (bestIdx >= 0)
                    {
                        counts[bestIdx]++;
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

    void FrameMeterDetector::set_template_pack_path(const string &path)
    {
        if (template_pack_path_ != path)
        {
            template_pack_path_ = path;
            templates_loaded_ = false;
        }
    }

    void FrameMeterDetector::init_templates()
    {
        if (templates_loaded_)
            return;
        templates_loaded_ = true;
        digit_templates_ = {};
        if (template_pack_path_.empty())
            return;

        namespace fs = std::filesystem;
        const fs::path num_dir = fs::path(template_pack_path_) / "num";
        for (int d = 0; d <= 9; ++d)
        {
            const fs::path p = num_dir / (to_string(d) + ".png");
            if (!fs::exists(p))
                continue;
            Mat tmpl = imread(p.string(), IMREAD_GRAYSCALE);
            if (!tmpl.empty() && tmpl.type() == CV_8UC1)
                digit_templates_[d] = tmpl;
        }
    }

    // Read an unsigned integer from a ROI by digit template matching.
    // Digits are matched left-to-right; a gap larger than ~18 px ends the
    // number (this skips the following "(xx%)" scaling text).
    bool FrameMeterDetector::read_number(const Mat &gray, int x0, int x1, int y0, int y1, int &value) const
    {
        value = -1;
        if (!templates_loaded_)
            return false;
        if (x0 < 0 || y0 < 0 || x1 > gray.cols || y1 > gray.rows || x1 <= x0 || y1 <= y0)
            return false;
        const Mat roi = gray(Rect(x0, y0, x1 - x0, y1 - y0));

        struct Cand
        {
            double cx;
            double score;
            int digit;
        };
        vector<Cand> cands;

        for (int d = 0; d <= 9; ++d)
        {
            const Mat &tmpl = digit_templates_[d];
            if (tmpl.empty() || tmpl.cols > roi.cols || tmpl.rows > roi.rows)
                continue;
            Mat res;
            matchTemplate(roi, tmpl, res, TM_CCOEFF_NORMED);
            for (int y = 0; y < res.rows; ++y)
            {
                for (int x = 0; x < res.cols; ++x)
                {
                    const float s = res.at<float>(y, x);
                    if (s < 0.72f)
                        continue;
                    // local maximum in a 3x3 neighbourhood
                    bool isMax = true;
                    for (int dy = -1; dy <= 1 && isMax; ++dy)
                    {
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            const int yy = y + dy, xx = x + dx;
                            if (yy < 0 || xx < 0 || yy >= res.rows || xx >= res.cols)
                                continue;
                            if (res.at<float>(yy, xx) > s)
                            {
                                isMax = false;
                                break;
                            }
                        }
                    }
                    if (!isMax)
                        continue;
                    // Use the template centre; wider templates include margin.
                    cands.push_back({static_cast<double>(x0 + x) + tmpl.cols * 0.5, s, d});
                }
            }
        }
        if (cands.empty())
            return false;

        // Cluster candidates at (nearly) the same horizontal position.
        sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b)
             {
                 if (a.cx != b.cx) return a.cx < b.cx;
                 return a.score > b.score; });
        struct Cluster
        {
            double cx;
            double score;
            int digit;
        };
        vector<Cluster> clusters;
        for (const Cand &c : cands)
        {
            if (!clusters.empty() && fabs(c.cx - clusters.back().cx) <= 6.0)
            {
                if (c.score > clusters.back().score)
                {
                    clusters.back().score = c.score;
                    clusters.back().digit = c.digit;
                    clusters.back().cx = (clusters.back().cx + c.cx) * 0.5;
                }
            }
            else
            {
                clusters.push_back({c.cx, c.score, c.digit});
            }
        }

        // The number starts at the leftmost cluster. Stop at a big gap or a
        // low-confidence cluster (punctuation / background noise).
        sort(clusters.begin(), clusters.end(), [](const Cluster &a, const Cluster &b) { return a.cx < b.cx; });
        string digits;
        double prev_cx = 0.0;
        for (size_t i = 0; i < clusters.size(); ++i)
        {
            const Cluster &cl = clusters[i];
            if (cl.score < 0.75)
            {
                if (!digits.empty())
                    break;
                continue;
            }
            if (!digits.empty() && (cl.cx - prev_cx) > 14.5)
                break;
            digits.push_back(static_cast<char>('0' + cl.digit));
            prev_cx = cl.cx;
            if (digits.size() >= 6)
                break;
        }
        if (digits.empty())
            return false;
        try
        {
            value = stoi(digits);
        }
        catch (...)
        {
            value = -1;
            return false;
        }
        return true;
    }

    bool FrameMeterDetector::read_panel(const Mat &normalized_frame, PanelData &out) const
    {
        out = PanelData{};
        if (normalized_frame.empty() || normalized_frame.type() != CV_8UC3)
            return false;
        if (normalized_frame.cols < 1300 || normalized_frame.rows < 240)
            return false;

        Mat gray;
        cvtColor(normalized_frame, gray, COLOR_BGR2GRAY);

        // Measured panel number rows (1920x1080):
        //   Damage row:       y = 174..197
        //   Combo Damage row: y = 204..227
        // Left column (P1) is right-aligned around x=723; right column (P2)
        // starts around x=1141.
        int v = -1;
        if (read_number(gray, 660, 730, 174, 198, v))
            out.p1_damage = v;
        if (read_number(gray, 1138, 1260, 174, 198, v))
            out.p2_damage = v;
        if (read_number(gray, 660, 730, 204, 228, v))
            out.p1_combo = v;
        if (read_number(gray, 1138, 1260, 204, 228, v))
            out.p2_combo = v;

        out.available = out.p1_damage >= 0 || out.p2_damage >= 0 || out.p1_combo >= 0 || out.p2_combo >= 0;
        return out.available;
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
        FrameMeterReading r;
        FrameMeterBars bars;
        if (!read_bars(frame, bars))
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

} // namespace st6
