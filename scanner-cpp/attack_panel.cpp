#include "attack_panel.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

namespace st6
{
    AttackPanelReader::AttackPanelReader() {}
    AttackPanelReader::~AttackPanelReader() {}

    void AttackPanelReader::set_template_pack_path(const string &path)
    {
        if (template_pack_path_ != path)
        {
            template_pack_path_ = path;
            templates_loaded_ = false;
        }
    }

    void AttackPanelReader::init_templates()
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
    // Digits are matched left-to-right; a gap larger than ~14.5 px ends the
    // number (this skips the following "(xx%)" scaling text).
    bool AttackPanelReader::read_number(const Mat &gray, int x0, int x1, int y0, int y1, int &value) const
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

    bool AttackPanelReader::read(const Mat &normalized_frame, PanelData &out) const
    {
        out = PanelData{};
        if (normalized_frame.empty() || normalized_frame.type() != CV_8UC3)
            return false;
        // The ROI coordinates below are measured on the canonical 1920x1080
        // raster produced by RasterNormalizer.
        if (normalized_frame.cols != 1920 || normalized_frame.rows != 1080)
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

} // namespace st6
